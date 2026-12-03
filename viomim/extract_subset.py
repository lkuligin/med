#!/usr/bin/env python3
"""Extract an indexed, GCS-streamable subset of MIMIC-IV-Note clinical cases by domain.

Produces a directory structure optimized for O(1) HTTP byte-range streaming from GCS:
  <out-dir>/
    manifest.json                  # Domain list, counts, file paths
    domains/<slug>.jsonl           # Uncompressed JSONL (1 case per line for byte-range reads)
    domains/<slug>.idx             # Packed binary index: (offset: uint64, length: uint32) per line

Usage:
  python3 extract_subset.py \
    --note-dir ~/Downloads/physionet.org/files/ \
    --out-dir ./gcs_dataset \
    --max-per-domain 500
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from count_domains import (
    FUNNEL_STAGES,
    CohortTables,
    add_common_cli_args,
    classify_domain,
    compute_skipped_stages,
    extract_note_service,
    extract_sections,
    find_table,
    format_funnel_json,
    is_full_submission,
    iter_csv_columns,
    load_cohort_tables,
    passes_funnel,
    print_funnel,
)

INDEX_STRUCT = struct.Struct("<QI")  # 8-byte offset + 4-byte length = 12 bytes/record
DISCHARGE_EXAM_RE = re.compile(r"(?im)^[ \t]*discharge\s+(?:physical\s+)?exam\s*:")

TREATMENT_SECTION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("brief_hospital_course", "brief hospital course", "Inpatient Treatment & Hospital Course"),
    ("discharge_medications", "discharge medications", "Discharge Medications"),
    ("discharge_instructions", "discharge instructions", "Discharge Instructions"),
    ("followup_instructions", "followup instructions", "Follow-Up Instructions"),
)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "other"


def strip_discharge_exam(physical_exam: str) -> str:
    """Keep only the admission exam portion to prevent post-treatment leakage."""
    if not physical_exam:
        return ""
    match = DISCHARGE_EXAM_RE.search(physical_exam)
    return physical_exam[: match.start()].strip() if match else physical_exam.strip()


def clean_text(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def build_record(
    *,
    note_id: str,
    subject_id: str,
    hadm_id: str,
    note_service: str,
    sections: dict[str, str],
    domain: str,
    tables: CohortTables,
) -> dict[str, Any]:
    pat = tables.patient_meta.get(subject_id, {})
    adm = tables.admission_meta.get(hadm_id, {})
    dx = tables.primary_dx.get(hadm_id)
    dx_str = ""
    if dx:
        title = tables.icd_titles.get(dx, "")
        dx_str = f"{dx[0]} (ICD-{dx[1]})" + (f" — {title}" if title else "")

    raw_case_fields = (
        ("discharge.note_id", note_id, "Identifiers"),
        ("discharge.subject_id", subject_id, "Identifiers"),
        ("discharge.hadm_id", hadm_id, "Identifiers"),
        ("patients.anchor_age", pat.get("anchor_age", ""), "Demographics"),
        ("patients.gender", pat.get("gender", ""), "Demographics"),
        ("admissions.race", adm.get("race", ""), "Demographics"),
        ("admissions.language", adm.get("language", ""), "Demographics"),
        ("admissions.insurance", adm.get("insurance", ""), "Demographics"),
        ("admissions.marital_status", adm.get("marital_status", ""), "Demographics"),
        ("admissions.admission_type", adm.get("admission_type", ""), "Admission"),
        ("admissions.admission_location", adm.get("admission_location", ""), "Admission"),
        ("services.curr_service", tables.hosp_services.get(hadm_id, ""), "Admission"),
        ("discharge.service", note_service, "Admission"),
        ("diagnoses_icd.primary_icd", dx_str, "Admission"),
        ("discharge.chief_complaint", sections.get("chief complaint", ""), "Clinical Presentation"),
        ("discharge.history_of_present_illness", sections.get("history of present illness", ""), "Clinical Presentation"),
        ("discharge.past_medical_history", sections.get("past medical history", ""), "Clinical Presentation"),
        ("discharge.social_history", sections.get("social history", ""), "Clinical Presentation"),
        ("discharge.family_history", sections.get("family history", ""), "Clinical Presentation"),
        ("discharge.medications_on_admission", sections.get("medications on admission", ""), "Clinical Presentation"),
        ("discharge.physical_exam_admission", strip_discharge_exam(sections.get("physical exam", "")), "Objective Findings"),
        ("discharge.pertinent_results", sections.get("pertinent results", ""), "Objective Findings"),
    )
    clinical_case_fields = [
        {"field": name, "value": v, "group": group}
        for name, raw_val, group in raw_case_fields
        if (v := clean_text(raw_val))
    ]

    treatment_sections = {
        key: clean_text(sections.get(sec_name, ""))
        for key, sec_name, _ in TREATMENT_SECTION_SPECS
    }
    treatment_recommendation = "\n\n".join(
        f"{heading}:\n{treatment_sections[key]}"
        for key, _, heading in TREATMENT_SECTION_SPECS
        if treatment_sections[key]
    )

    raw_discharge_fields = (
        ("discharge.discharge_diagnosis", sections.get("discharge diagnosis", "")),
        ("discharge.discharge_condition", sections.get("discharge condition", "")),
        ("discharge.discharge_disposition", sections.get("discharge disposition", "")),
        ("admissions.discharge_location", adm.get("discharge_location", "")),
        ("discharge.discharge_medications", treatment_sections["discharge_medications"]),
        ("discharge.discharge_instructions", treatment_sections["discharge_instructions"]),
        ("discharge.followup_instructions", treatment_sections["followup_instructions"]),
    )
    discharge_fields = [
        {"field": name, "value": v}
        for name, raw_val in raw_discharge_fields
        if (v := clean_text(raw_val))
    ]

    return {
        "case_id": note_id or f"hadm_{hadm_id}",
        "hadm_id": hadm_id,
        "subject_id": subject_id,
        "clinical_domain": domain,
        "clinical_case_fields": clinical_case_fields,
        "treatment_recommendation": treatment_recommendation,
        "treatment_sections": treatment_sections,
        "discharge_fields": discharge_fields,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract an indexed, GCS-streamable MIMIC-IV-Note subset grouped by clinical domain."
    )
    add_common_cli_args(parser)
    parser.add_argument("--out-dir", type=Path, default=Path("gcs_dataset"), help="Output directory (default: ./gcs_dataset).")
    parser.add_argument("--max-per-domain", type=int, default=500, help="Max cases per domain (0 = unlimited, default: 500).")
    args = parser.parse_args()

    search_dirs = [d for d in (args.note_dir, args.mimic_dir) if d is not None]
    discharge_path = find_table(search_dirs, "discharge")
    if not discharge_path:
        print(f"ERROR: Could not find discharge.csv[.gz] under {args.note_dir}", file=sys.stderr)
        return 1

    print(f"Discharge notes  : {discharge_path}")
    try:
        tables = load_cohort_tables(search_dirs, include_metadata=True)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    domains_dir = args.out_dir / "domains"
    domains_dir.mkdir(parents=True, exist_ok=True)

    writers: dict[str, tuple[Any, Any]] = {}
    counts: dict[str, int] = defaultdict(int)
    slug_to_name: dict[str, str] = {}
    funnel: dict[str, int] = {k: 0 for k, _ in FUNNEL_STAGES}
    skipped_stages = compute_skipped_stages(tables)

    scanned = 0
    written = 0

    try:
        for raw_hadm_id, text, raw_note_id, raw_subject_id in iter_csv_columns(
            discharge_path, ("hadm_id", "text"), optional=("note_id", "subject_id")
        ):
            scanned += 1
            hadm_id = raw_hadm_id.strip()
            if not hadm_id:
                continue

            sections = extract_sections(text)
            if not is_full_submission(sections, args.min_case_chars, args.min_plan_chars):
                continue
            if not passes_funnel(hadm_id, sections, tables, funnel):
                continue

            note_service = extract_note_service(sections)
            domain = classify_domain(hadm_id, note_service or None, tables.primary_dx, tables.hosp_services)
            slug = slugify(domain)

            if args.max_per_domain and counts[slug] >= args.max_per_domain:
                continue

            if slug not in writers:
                writers[slug] = (
                    open(domains_dir / f"{slug}.jsonl", "wb"),
                    open(domains_dir / f"{slug}.idx", "wb"),
                )
                slug_to_name[slug] = domain

            record = build_record(
                note_id=raw_note_id.strip(),
                subject_id=raw_subject_id.strip(),
                hadm_id=hadm_id,
                note_service=note_service,
                sections=sections,
                domain=domain,
                tables=tables,
            )
            line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
            jsonl_f, idx_f = writers[slug]
            offset = jsonl_f.tell()
            jsonl_f.write(line)
            idx_f.write(INDEX_STRUCT.pack(offset, len(line)))

            counts[slug] += 1
            written += 1

            if scanned % 50_000 == 0:
                print(f"  Scanned {scanned:,} notes -> extracted {written:,} cases across {len(counts)} domains...")
    finally:
        for jsonl_f, idx_f in writers.values():
            jsonl_f.close()
            idx_f.close()

    print_funnel(funnel, skipped_stages)

    manifest = {
        "version": 1,
        "index_format": "<QI",
        "total_cases": written,
        "funnel": format_funnel_json(funnel, skipped_stages),
        "domains": [
            {
                "slug": slug,
                "name": slug_to_name[slug],
                "count": count,
                "data_file": f"domains/{slug}.jsonl",
                "index_file": f"domains/{slug}.idx",
            }
            for slug, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone! Extracted {written:,} cases across {len(counts)} domains into {args.out_dir}")
    print(f"Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
