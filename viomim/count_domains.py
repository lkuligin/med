#!/usr/bin/env python3
"""Count MIMIC-IV-Note full clinical submissions (case + treatment plan) per clinical domain.

Supports both:
  1. Full mode: MIMIC-IV-Note (`discharge.csv[.gz]`) + MIMIC-IV hosp (`diagnoses_icd.csv[.gz]`,
     `services.csv[.gz]`) for high-precision ICD + service domain classification.
  2. Note-only mode: MIMIC-IV-Note (`discharge.csv[.gz]`) alone, classifying clinical domain
     from the `Service:` header inside each discharge summary.

A "full submission" is a discharge summary linked to a `hadm_id` that contains:
  - Clinical case presentation: `History of Present Illness` (>= --min-case-chars)
    plus admission context (`Physical Exam` or `Pertinent Results`).
  - Human-written treatment plan: `Brief Hospital Course` (>= --min-plan-chars)
    plus `Discharge Medications` or `Discharge Instructions`.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import operator
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TextIO

# Discharge notes can exceed Python's default 128 KB CSV field limit.
csv.field_size_limit(sys.maxsize)

SECTION_NAMES = (
    "Service",
    "Chief Complaint",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Medications",
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
)
SECTION_RE = re.compile(rf"(?im)^[ \t]*({'|'.join(SECTION_NAMES)})[ \t]*:")

# Exact hosp.services codes (never substring-matched).
HOSP_SERVICE_TO_DOMAIN: dict[str, str] = {
    "OMED": "Oncology",
    "GYN": "Gynecology & Obstetrics",
    "OBS": "Gynecology & Obstetrics",
    "CMED": "Cardiology & Vascular",
    "CSURG": "Cardiology & Vascular",
    "VSURG": "Cardiology & Vascular",
    "NMED": "Neurology & Neurosurgery",
    "NSURG": "Neurology & Neurosurgery",
    "ORTHO": "Orthopedics & Rheumatology",
    "PSYCH": "Psychiatry",
    "GU": "Nephrology & Urology",
    "ENT": "Otolaryngology (ENT)",
    "EYE": "Ophthalmology",
    "TRAUM": "Trauma, Injury & Toxicology",
    "SURG": "General & Other Surgery",
    "TSURG": "Pulmonology & Thoracic",
    "PSURG": "Plastic & Reconstructive Surgery",
    "MED": "Internal Medicine (General)",
    "DENT": "Dental / Oral",
}

# Free-text note `Service:` header keywords, matched on word boundaries.
NOTE_SERVICE_KEYWORDS: dict[str, str] = {
    "OBSTETRICS/GYNECOLOGY": "Gynecology & Obstetrics",
    "HEMATOLOGY/ONCOLOGY": "Oncology",
    "GYNECOLOGY": "Gynecology & Obstetrics",
    "OBSTETRICS": "Gynecology & Obstetrics",
    "CARDIOTHORACIC": "Cardiology & Vascular",
    "CARDIOLOGY": "Cardiology & Vascular",
    "CARDIAC": "Cardiology & Vascular",
    "VASCULAR": "Cardiology & Vascular",
    "NEUROLOGY": "Neurology & Neurosurgery",
    "NEUROSURGERY": "Neurology & Neurosurgery",
    "ORTHOPAEDICS": "Orthopedics & Rheumatology",
    "ORTHOPEDICS": "Orthopedics & Rheumatology",
    "UROLOGY": "Nephrology & Urology",
    "PSYCHIATRY": "Psychiatry",
    "ONCOLOGY": "Oncology",
    "OPHTHALMOLOGY": "Ophthalmology",
    "OTOLARYNGOLOGY": "Otolaryngology (ENT)",
    "PLASTIC": "Plastic & Reconstructive Surgery",
    "TRAUMA": "Trauma, Injury & Toxicology",
    "THORACIC": "Pulmonology & Thoracic",
    "DERMATOLOGY": "Dermatology",
    "DENTISTRY": "Dental / Oral",
    "DENTAL": "Dental / Oral",
    "MEDICINE": "Internal Medicine (General)",
    "SURGERY": "General & Other Surgery",
}

_GENERIC_NOTE_SERVICES = frozenset({"MEDICINE", "SURGERY"})

_NOTE_SERVICE_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(k) for k in sorted(NOTE_SERVICE_KEYWORDS, key=len, reverse=True))
    + r")\b"
)

# Chapters intentionally left unmapped (return None -> fall back to service):
#   ICD-10: P (perinatal), Q (congenital), R (symptoms/signs), V-Y (external causes),
#           Z (health status factors), N60-N65 (breast disorders).
ICD10_LETTER_DOMAIN: dict[str, str] = {
    "A": "Infectious Disease",
    "B": "Infectious Disease",
    "C": "Oncology",
    "E": "Endocrinology & Metabolism",
    "F": "Psychiatry",
    "G": "Neurology & Neurosurgery",
    "I": "Cardiology & Vascular",
    "J": "Pulmonology & Thoracic",
    "K": "Gastroenterology & Hepatology",
    "L": "Dermatology",
    "M": "Orthopedics & Rheumatology",
    "O": "Gynecology & Obstetrics",
    "S": "Trauma, Injury & Toxicology",
    "T": "Trauma, Injury & Toxicology",
}

ICD10_PREFIX_OVERRIDES: dict[str, str] = {
    "D3A": "Oncology",  # Benign neuroendocrine tumors
    "U07": "Infectious Disease",  # COVID-19 (U07.1 / U07.2)
}

ICD10_RANGE_OVERRIDES: dict[str, tuple[tuple[int, int, str], ...]] = {
    "D": ((0, 49, "Oncology"), (50, 89, "Hematology")),
    "H": ((0, 59, "Ophthalmology"), (60, 95, "Otolaryngology (ENT)")),
    "I": ((60, 69, "Neurology & Neurosurgery"),),
    "J": ((30, 39, "Otolaryngology (ENT)"),),
    "N": (
        (0, 53, "Nephrology & Urology"),
        (70, 98, "Gynecology & Obstetrics"),
        (99, 99, "Nephrology & Urology"),
    ),
}

# ICD-9-CM ranges intentionally left unmapped (-> fall back to service):
#   740-779 (congenital/perinatal), 780-799 (symptoms/ill-defined), E/V supplementary codes.
ICD9_RANGES: tuple[tuple[int, int, str], ...] = (
    (1, 139, "Infectious Disease"),
    (140, 239, "Oncology"),
    (240, 279, "Endocrinology & Metabolism"),
    (280, 289, "Hematology"),
    (290, 319, "Psychiatry"),
    (320, 359, "Neurology & Neurosurgery"),
    (360, 379, "Ophthalmology"),
    (380, 389, "Otolaryngology (ENT)"),
    (390, 429, "Cardiology & Vascular"),
    (430, 438, "Neurology & Neurosurgery"),
    (440, 459, "Cardiology & Vascular"),
    (460, 466, "Pulmonology & Thoracic"),
    (470, 478, "Otolaryngology (ENT)"),
    (480, 519, "Pulmonology & Thoracic"),
    (520, 579, "Gastroenterology & Hepatology"),
    (580, 611, "Nephrology & Urology"),
    (614, 679, "Gynecology & Obstetrics"),
    (680, 709, "Dermatology"),
    (710, 739, "Orthopedics & Rheumatology"),
    (800, 999, "Trauma, Injury & Toxicology"),
)


def _build_icd9_table() -> tuple[str | None, ...]:
    table: list[str | None] = [None] * 1000
    for lo, hi, domain in ICD9_RANGES:
        table[lo : hi + 1] = [domain] * (hi - lo + 1)
    return tuple(table)


_ICD9_TABLE: tuple[str | None, ...] = _build_icd9_table()

FUNNEL_STAGES: tuple[tuple[str, str], ...] = (
    ("total_submissions", "Total submissions with notes"),
    ("ed_admission", "Only admitted through ED"),
    ("stay_2_14d", "Stay 2-14d"),
    ("adult_18_89", "Adult patients (age 18-89 at admission)"),
    ("icu_within_24h", "Transferred to ICU within first 24h"),
    ("clean_primary_dx", "Exclude vague/status/chronic/umbrella primary dx"),
    ("drg_lexical_match", "Remove admin/unrelated DRG mismatches (lexical)"),
)

_EXCLUDED_ICD10_PREFIXES = frozenset({"I10", "E78", "J96", "R65"})
_EXCLUDED_ICD9_5DIGIT = frozenset({"51881", "51882", "51883", "51884", "99591", "99592"})

_ADMIN_DRG_RE = re.compile(
    r"\b(?:UNRELATED|UNGROUPABLE|INVALID|PRE-MDC|ADMINISTRATIVE|REHABILITATION|AFTERCARE|"
    r"OTHER\s+FACTORS\s+INFLUENCING\s+HEALTH\s+STATUS)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z]{4,}")
_LEXICAL_STOPWORDS = frozenset({
    "with", "without", "major", "minor", "other", "unspecified", "except",
    "procedure", "procedures", "complication", "complications", "comorbidity",
    "from", "that", "this", "status", "type", "initial", "subsequent",
    "acute", "chronic", "disease", "diseases", "disorder", "disorders",
    "syndrome", "condition", "conditions", "history", "system", "severe",
    "moderate", "mild", "left", "right", "bilateral", "primary", "secondary",
    "site", "part", "level", "stage", "grade", "cause", "causes", "related",
    "associated", "following", "after", "during", "prior", "post", "more",
    "less", "than", "days", "hours", "only", "none", "care", "medical",
})


@dataclass(frozen=True, slots=True)
class AdmissionInfo:
    subject_id: str
    admittime: datetime
    los_days: float
    is_ed: bool


@dataclass
class CohortTables:
    primary_dx: dict[str, tuple[str, str]] = field(default_factory=dict)
    hosp_services: dict[str, str] = field(default_factory=dict)
    admissions: dict[str, AdmissionInfo] | None = None
    patients: dict[str, tuple[int, int | None]] | None = None
    icu_first_intime: dict[str, datetime] | None = None
    drg_descriptions: dict[str, list[str]] | None = None
    icd_titles: dict[tuple[str, str], str] = field(default_factory=dict)
    has_diagnoses_icd: bool = False
    patient_meta: dict[str, dict[str, str]] = field(default_factory=dict)
    admission_meta: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class ScanStats:
    total_notes: int = 0
    total_with_hadm: int = 0
    total_full: int = 0
    total_filtered: int = 0
    domain_counts: Counter[str] = field(default_factory=Counter)
    funnel: dict[str, int] = field(default_factory=lambda: {k: 0 for k, _ in FUNNEL_STAGES})
    skipped_stages: dict[str, str] = field(default_factory=dict)


def _open_text(path: Path) -> TextIO:
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8", errors="replace", newline="")


def find_table(search_dirs: Sequence[Path], table_name: str) -> Path | None:
    """Locate `<table_name>.csv.gz` or `<table_name>.csv` under candidate directories."""
    rel_candidates = [
        f"{sub}{table_name}{ext}"
        for sub in ("", "note/", "hosp/", "icu/")
        for ext in (".csv.gz", ".csv")
    ]
    for base in search_dirs:
        if not base or not base.exists():
            continue
        for rel in rel_candidates:
            path = base / rel
            if path.is_file():
                return path
        # Recursive fallback (e.g. PhysioNet layouts like mimic-iv-note/2.2/note/discharge.csv.gz)
        for ext in (".csv.gz", ".csv"):
            matches = sorted(base.rglob(f"{table_name}{ext}"))
            if matches:
                return matches[-1]
    return None


@lru_cache(maxsize=8192)
def map_icd_to_domain(icd_code: str, icd_version: str) -> str | None:
    """Map a primary ICD-9 or ICD-10 diagnosis code to a clinical domain."""
    code = icd_code.strip().upper()
    if not code:
        return None

    if icd_version == "10":
        if domain := ICD10_PREFIX_OVERRIDES.get(code[:3]):
            return domain
        letter = code[0]
        if overrides := ICD10_RANGE_OVERRIDES.get(letter):
            digits = code[1:3]
            if len(digits) == 2 and digits.isascii() and digits.isdigit():
                num = int(digits)
                for lo, hi, domain in overrides:
                    if lo <= num <= hi:
                        return domain
        return ICD10_LETTER_DOMAIN.get(letter)

    if icd_version == "9":
        prefix = code[:3]
        if len(prefix) == 3 and prefix.isascii() and prefix.isdigit():
            return _ICD9_TABLE[int(prefix)]

    return None


@lru_cache(maxsize=512)
def map_service_to_domain(service_str: str | None) -> str | None:
    if not service_str:
        return None
    cleaned = service_str.strip().upper()
    if domain := HOSP_SERVICE_TO_DOMAIN.get(cleaned) or NOTE_SERVICE_KEYWORDS.get(cleaned):
        return domain
    fallback: str | None = None
    for match in _NOTE_SERVICE_RE.finditer(cleaned):
        key = match.group(0)
        if key not in _GENERIC_NOTE_SERVICES:
            return NOTE_SERVICE_KEYWORDS[key]
        fallback = NOTE_SERVICE_KEYWORDS[key]
    return fallback


def _require_columns(path: Path, header: list[str] | None, *columns: str) -> tuple[int, ...]:
    """Return column indices for `columns`, raising ValueError if the header is missing any."""
    if not header:
        raise ValueError(f"{path}: missing CSV header (expected columns: {', '.join(columns)})")
    col_idx = {name: i for i, name in enumerate(header)}
    missing = [col for col in columns if col not in col_idx]
    if missing:
        raise ValueError(f"{path}: missing required column(s): {', '.join(missing)}")
    return tuple(col_idx[col] for col in columns)


def iter_csv_columns(
    path: Path,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> Iterator[tuple[str, ...]]:
    """Yield tuples of values for `required` + `optional` columns from a CSV/CSV.GZ."""
    with _open_text(path) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        req_indices = _require_columns(path, header, *required)
        col_idx = {name: i for i, name in enumerate(header or ())}
        opt_indices = tuple(col_idx.get(col) for col in optional)
        all_indices = req_indices + opt_indices

        if all(i is not None for i in all_indices):
            present: tuple[int, ...] = all_indices  # type: ignore[assignment]
            min_len = max(present) + 1
            extract = operator.itemgetter(*present)
            for row in reader:
                if len(row) >= min_len:
                    yield extract(row)
                elif row:
                    n = len(row)
                    yield tuple(row[i] if i < n else "" for i in present)
        else:
            for row in reader:
                if row:
                    n = len(row)
                    yield tuple(row[i] if i is not None and i < n else "" for i in all_indices)


def load_primary_diagnoses(path: Path) -> dict[str, tuple[str, str]]:
    """Return {hadm_id: (icd_code, icd_version)} for primary diagnosis (seq_num == 1)."""
    primary: dict[str, tuple[str, str]] = {}
    for seq_num, hadm_id, icd_code, icd_version in iter_csv_columns(
        path, ("seq_num", "hadm_id", "icd_code", "icd_version")
    ):
        if seq_num.strip() == "1":
            hid = hadm_id.strip()
            if hid and hid not in primary:
                primary[hid] = (icd_code.strip(), icd_version.strip())
    return primary


def load_services(path: Path) -> dict[str, str]:
    """Return {hadm_id: curr_service} using the latest transfertime (discharge service)."""
    latest: dict[str, tuple[str, str]] = {}
    for hadm_id, curr_service, transfertime in iter_csv_columns(
        path, ("hadm_id", "curr_service"), optional=("transfertime",)
    ):
        hid = hadm_id.strip()
        svc = curr_service.strip()
        ts = transfertime.strip()
        if hid and svc:
            prev = latest.get(hid)
            if prev is None or ts >= prev[0]:
                latest[hid] = (ts, svc)
    return {hid: svc for hid, (_, svc) in latest.items()}


def _parse_iso_dt(value: str) -> datetime | None:
    s = value.strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


_ADMISSION_META_COLS = (
    "admission_type",
    "admission_location",
    "discharge_location",
    "insurance",
    "language",
    "marital_status",
    "race",
)


def load_admissions(
    path: Path,
    meta_out: dict[str, dict[str, str]] | None = None,
) -> dict[str, AdmissionInfo]:
    """Return {hadm_id: AdmissionInfo} from hosp/admissions.csv[.gz]."""
    out: dict[str, AdmissionInfo] = {}
    extra_cols = ("edregtime", *_ADMISSION_META_COLS) if meta_out is not None else ("edregtime", "admission_location")
    for row in iter_csv_columns(path, ("hadm_id", "subject_id", "admittime", "dischtime"), optional=extra_cols):
        hid = row[0].strip()
        if not hid:
            continue
        if meta_out is not None:
            meta_out[hid] = {col: val.strip() for col, val in zip(_ADMISSION_META_COLS, row[5:])}
            admit_loc = row[6]
        else:
            admit_loc = row[5]
        admit_dt = _parse_iso_dt(row[2])
        disch_dt = _parse_iso_dt(row[3])
        if admit_dt is None or disch_dt is None:
            continue
        out[hid] = AdmissionInfo(
            subject_id=row[1].strip(),
            admittime=admit_dt,
            los_days=(disch_dt - admit_dt).total_seconds() / 86400.0,
            is_ed=bool(row[4].strip()) or "EMERGENCY" in admit_loc.upper(),
        )
    return out


def load_patients(
    path: Path,
    meta_out: dict[str, dict[str, str]] | None = None,
) -> dict[str, tuple[int, int | None]]:
    """Return {subject_id: (anchor_age, anchor_year)} from hosp/patients.csv[.gz]."""
    out: dict[str, tuple[int, int | None]] = {}
    opt_cols = ("anchor_year", "gender") if meta_out is not None else ("anchor_year",)
    for row in iter_csv_columns(path, ("subject_id", "anchor_age"), optional=opt_cols):
        sid = row[0].strip()
        if not sid:
            continue
        age_s = row[1].strip()
        if meta_out is not None:
            meta_out[sid] = {"gender": row[3].strip(), "anchor_age": age_s}
        if not (age_s.isascii() and age_s.isdigit()):
            continue
        yr_s = row[2].strip()
        yr = int(yr_s) if yr_s.isascii() and yr_s.isdigit() else None
        out[sid] = (int(age_s), yr)
    return out


def load_icu_first_intimes(path: Path) -> dict[str, datetime]:
    """Return {hadm_id: earliest ICU intime} from icu/icustays.csv[.gz]."""
    out: dict[str, datetime] = {}
    for hadm_id, intime in iter_csv_columns(path, ("hadm_id", "intime")):
        hid = hadm_id.strip()
        dt = _parse_iso_dt(intime)
        if hid and dt is not None and (hid not in out or dt < out[hid]):
            out[hid] = dt
    return out


def load_drg_descriptions(path: Path) -> dict[str, list[str]]:
    """Return {hadm_id: [drg description, ...]} from hosp/drgcodes.csv[.gz]."""
    out: dict[str, list[str]] = defaultdict(list)
    for hadm_id, description in iter_csv_columns(path, ("hadm_id", "description")):
        hid = hadm_id.strip()
        desc = description.strip()
        if hid and desc:
            out[hid].append(desc)
    return dict(out)


def load_icd_titles(path: Path) -> dict[tuple[str, str], str]:
    """Return {(icd_code, icd_version): long_title} from hosp/d_icd_diagnoses.csv[.gz]."""
    out: dict[tuple[str, str], str] = {}
    for code, ver, title in iter_csv_columns(path, ("icd_code", "icd_version", "long_title")):
        c, v = code.strip(), ver.strip()
        if c and v:
            out[(c, v)] = title.strip()
    return out


def extract_sections(text: str) -> dict[str, str]:
    """Split a MIMIC-IV discharge note into normalized section_name -> text."""
    sections: dict[str, str] = {}
    matches = SECTION_RE.finditer(text)
    first = next(matches, None)
    if first is None:
        return sections

    prev_name, prev_end = first.group(1).lower(), first.end()
    for match in itertools.chain(matches, (None,)):
        end = len(text) if match is None else match.start()
        body = text[prev_end:end].strip()
        if prev_name not in sections or len(body) > len(sections[prev_name]):
            sections[prev_name] = body
        if match is not None:
            prev_name, prev_end = match.group(1).lower(), match.end()
    return sections


def is_full_submission(
    sections: dict[str, str],
    min_case_chars: int,
    min_plan_chars: int,
) -> bool:
    """Check whether a discharge note has both a clinical case and a treatment plan."""
    return (
        len(sections.get("history of present illness", "")) >= min_case_chars
        and len(sections.get("brief hospital course", "")) >= min_plan_chars
        and bool(sections.get("physical exam") or sections.get("pertinent results"))
        and bool(sections.get("discharge medications") or sections.get("discharge instructions"))
    )


def classify_domain(
    hadm_id: str,
    note_service: str | None,
    primary_dx: dict[str, tuple[str, str]],
    hosp_services: dict[str, str],
) -> str:
    """Assign a single primary clinical domain to a hospitalization."""
    if dx := primary_dx.get(hadm_id):
        if domain := map_icd_to_domain(*dx):
            return domain
    return (
        map_service_to_domain(hosp_services.get(hadm_id))
        or map_service_to_domain(note_service)
        or "Other / Unclassified"
    )


@lru_cache(maxsize=8192)
def is_excluded_primary_dx(icd_code: str, icd_version: str) -> bool:
    """Return True for vague symptoms (R00-R99), status (V-Z), chronic (I10, E78), and DRG umbrellas (J96, R65)."""
    code = icd_code.strip().upper()
    if not code:
        return True
    if icd_version == "10":
        return code[0] in ("R", "V", "W", "X", "Y", "Z") or code[:3] in _EXCLUDED_ICD10_PREFIXES
    if icd_version == "9":
        if code[0] in ("V", "E"):
            return True
        compact = code.replace(".", "")
        if compact[:5] in _EXCLUDED_ICD9_5DIGIT:
            return True
        prefix = compact[:3]
        if len(prefix) == 3 and prefix.isascii() and prefix.isdigit():
            n = int(prefix)
            return (780 <= n <= 799) or n in (401, 272)
        return True
    return True


@lru_cache(maxsize=8192)
def _lexical_stems(text: str) -> frozenset[str]:
    return frozenset(
        word[:5] for word in _WORD_RE.findall(text.lower()) if word not in _LEXICAL_STOPWORDS
    )


def is_valid_drg_match(
    drg_descriptions: Sequence[str],
    primary_dx_title: str,
    discharge_dx_text: str,
) -> bool:
    """Reject administrative/unrelated DRGs and check lexical overlap with clinical diagnoses."""
    if not drg_descriptions:
        return False
    if any(_ADMIN_DRG_RE.search(desc) for desc in drg_descriptions):
        return False
    dx_stems = _lexical_stems(f"{primary_dx_title} {discharge_dx_text}")
    if not dx_stems:
        return False
    return any(_lexical_stems(desc) & dx_stems for desc in drg_descriptions)


def extract_note_service(sections: dict[str, str]) -> str:
    """Return the first line of the discharge note's `Service:` section, or ''."""
    raw = sections.get("service", "")
    return raw.partition("\n")[0].strip() if raw else ""


def _iter_discharge_rows(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (hadm_id, text) pairs from discharge.csv[.gz]."""
    for hadm_id, text in iter_csv_columns(path, ("hadm_id", "text")):
        yield hadm_id.strip(), text


def compute_skipped_stages(tables: CohortTables) -> dict[str, str]:
    skipped: dict[str, str] = {}
    if tables.admissions is None:
        skipped["ed_admission"] = "admissions"
        skipped["stay_2_14d"] = "admissions"
        skipped["adult_18_89"] = "admissions"
        skipped["icu_within_24h"] = "admissions"
    else:
        if tables.patients is None:
            skipped["adult_18_89"] = "patients"
        if tables.icu_first_intime is None:
            skipped["icu_within_24h"] = "icustays"
    if not tables.has_diagnoses_icd:
        skipped["clean_primary_dx"] = "diagnoses_icd"
    if tables.drg_descriptions is None:
        skipped["drg_lexical_match"] = "drgcodes"
    return skipped


def passes_funnel(
    hadm_id: str,
    sections: dict[str, str],
    tables: CohortTables,
    funnel: dict[str, int],
) -> bool:
    """Apply sequential cohort filters to a full submission and update funnel counts."""
    funnel["total_submissions"] += 1

    adm = tables.admissions.get(hadm_id) if tables.admissions is not None else None
    if tables.admissions is not None:
        if adm is None or not adm.is_ed:
            return False
        funnel["ed_admission"] += 1

        if not (2.0 <= adm.los_days <= 14.0):
            return False
        funnel["stay_2_14d"] += 1

        if tables.patients is not None:
            pat = tables.patients.get(adm.subject_id)
            if pat is None:
                return False
            anchor_age, anchor_year = pat
            age = anchor_age + (adm.admittime.year - anchor_year) if anchor_year is not None else anchor_age
            if not (18 <= age <= 89):
                return False
            funnel["adult_18_89"] += 1

        if tables.icu_first_intime is not None:
            icu_in = tables.icu_first_intime.get(hadm_id)
            if icu_in is None:
                return False
            delta_s = (icu_in - adm.admittime).total_seconds()
            if not (-6 * 3600 <= delta_s <= 24 * 3600):
                return False
            funnel["icu_within_24h"] += 1

    dx = tables.primary_dx.get(hadm_id)
    if tables.has_diagnoses_icd:
        if dx is None or is_excluded_primary_dx(*dx):
            return False
        funnel["clean_primary_dx"] += 1

    if tables.drg_descriptions is not None:
        descs = tables.drg_descriptions.get(hadm_id)
        dx_title = tables.icd_titles.get(dx, "") if dx else ""
        if not descs or not is_valid_drg_match(descs, dx_title, sections.get("discharge diagnosis", "")):
            return False
        funnel["drg_lexical_match"] += 1

    return True


def scan_discharge_notes(
    discharge_path: Path,
    tables: CohortTables,
    min_case_chars: int,
    min_plan_chars: int,
    limit: int = 0,
) -> ScanStats:
    stats = ScanStats(skipped_stages=compute_skipped_stages(tables))
    rows = _iter_discharge_rows(discharge_path)
    if limit > 0:
        rows = itertools.islice(rows, limit)

    for hadm_id, text in rows:
        stats.total_notes += 1
        if hadm_id:
            stats.total_with_hadm += 1
            sections = extract_sections(text)
            if is_full_submission(sections, min_case_chars, min_plan_chars):
                stats.total_full += 1
                if passes_funnel(hadm_id, sections, tables, stats.funnel):
                    note_service = extract_note_service(sections) or None
                    domain = classify_domain(hadm_id, note_service, tables.primary_dx, tables.hosp_services)
                    stats.total_filtered += 1
                    stats.domain_counts[domain] += 1

        if stats.total_notes % 50_000 == 0:
            print(
                f"  Processed {stats.total_notes:,} notes "
                f"({stats.total_filtered:,} passing all filters so far)..."
            )

    return stats


def print_funnel(funnel: dict[str, int], skipped_stages: dict[str, str]) -> None:
    print()
    funnel_header = f"{'Cohort Filtering Funnel':<52} {'Count':>10} {'% Prev':>8} {'% Subm':>8}"
    print(funnel_header)
    print("-" * len(funnel_header))
    total_subm = funnel["total_submissions"]
    prev_cnt = total_subm
    for key, label in FUNNEL_STAGES:
        if missing_tbl := skipped_stages.get(key):
            print(f"{label:<52} {'(skipped: missing ' + missing_tbl + ')':>28}")
            continue
        cnt = funnel[key]
        pct_prev = (100.0 * cnt / prev_cnt) if prev_cnt else 0.0
        pct_subm = (100.0 * cnt / total_subm) if total_subm else 0.0
        print(f"{label:<52} {cnt:>10,} {pct_prev:>7.1f}% {pct_subm:>7.1f}%")
        prev_cnt = cnt


def format_funnel_json(
    funnel: dict[str, int], skipped_stages: dict[str, str]
) -> list[dict[str, object]]:
    return [
        {
            "key": key,
            "label": label,
            "count": None if key in skipped_stages else funnel[key],
            **({"skipped_missing_table": skipped_stages[key]} if key in skipped_stages else {}),
        }
        for key, label in FUNNEL_STAGES
    ]


def print_summary(stats: ScanStats) -> None:
    print_funnel(stats.funnel, stats.skipped_stages)

    print()
    header = f"{'Clinical Domain':<34} {'Cases':>10} {'Share':>8}"
    print(header)
    print("-" * len(header))
    for domain, cnt in stats.domain_counts.most_common():
        pct = (100.0 * cnt / stats.total_filtered) if stats.total_filtered else 0.0
        print(f"{domain:<34} {cnt:>10,} {pct:>7.1f}%")
    print("-" * len(header))
    print(f"{'Total':<34} {stats.total_filtered:>10,} {100.0 if stats.total_filtered else 0.0:>7.1f}%")


def write_json_summary(
    out_path: Path,
    stats: ScanStats,
    mode: str,
    min_case_chars: int,
    min_plan_chars: int,
) -> None:
    payload = {
        "classification_mode": mode,
        "min_case_chars": min_case_chars,
        "min_plan_chars": min_plan_chars,
        "total_notes": stats.total_notes,
        "total_with_hadm": stats.total_with_hadm,
        "total_full_submissions": stats.total_full,
        "total_filtered_cases": stats.total_filtered,
        "funnel": format_funnel_json(stats.funnel, stats.skipped_stages),
        "domains": dict(stats.domain_counts.most_common()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON summary to {out_path}")


def add_common_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add shared MIMIC-IV input and submission threshold CLI arguments."""
    parser.add_argument(
        "--note-dir",
        type=Path,
        required=True,
        help="Path to MIMIC-IV-Note directory (containing discharge.csv[.gz] or note/discharge.csv[.gz]).",
    )
    parser.add_argument(
        "--mimic-dir",
        type=Path,
        default=None,
        help="Optional path to MIMIC-IV hosp/icu directory.",
    )
    parser.add_argument(
        "--min-case-chars",
        type=int,
        default=150,
        help="Minimum character length for History of Present Illness (default: 150).",
    )
    parser.add_argument(
        "--min-plan-chars",
        type=int,
        default=150,
        help="Minimum character length for Brief Hospital Course (default: 150).",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count full MIMIC-IV-Note clinical submissions per clinical domain."
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of discharge notes to scan (0 = scan all).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable counts as JSON.",
    )
    return parser.parse_args(argv)


def load_cohort_tables(search_dirs: Sequence[Path], *, include_metadata: bool = False) -> CohortTables:
    tables = CohortTables()
    adm_meta = tables.admission_meta if include_metadata else None
    pat_meta = tables.patient_meta if include_metadata else None

    specs = (
        ("diagnoses_icd", "Primary diagnoses", "primary diagnoses", "primary_dx", load_primary_diagnoses),
        ("services", "Hospital services", "hospitalization services", "hosp_services", load_services),
        ("admissions", "Admissions", "admissions", "admissions", lambda p: load_admissions(p, adm_meta)),
        ("patients", "Patients", "patients", "patients", lambda p: load_patients(p, pat_meta)),
        ("icustays", "ICU stays", "ICU hospitalizations", "icu_first_intime", load_icu_first_intimes),
        ("drgcodes", "DRG codes", "DRG hospitalizations", "drg_descriptions", load_drg_descriptions),
        ("d_icd_diagnoses", "ICD dictionary", "ICD titles", "icd_titles", load_icd_titles),
    )
    for table_name, label, unit, attr, loader in specs:
        if path := find_table(search_dirs, table_name):
            print(f"{label:<17}: {path} (loading...)")
            loaded = loader(path)
            setattr(tables, attr, loaded)
            if table_name == "diagnoses_icd":
                tables.has_diagnoses_icd = True
            print(f"  Loaded {len(loaded):,} {unit}.")
        elif table_name == "diagnoses_icd":
            print("Primary diagnoses: not found (will classify using Service header / services table).")

    return tables


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    search_dirs = [d for d in (args.note_dir, args.mimic_dir) if d is not None]

    discharge_path = find_table(search_dirs, "discharge")
    if not discharge_path:
        print(
            f"ERROR: Could not find discharge.csv or discharge.csv.gz under {args.note_dir}",
            file=sys.stderr,
        )
        return 1

    print(f"Discharge notes  : {discharge_path}")
    try:
        tables = load_cohort_tables(search_dirs)
        mode = (
            "ICD + Service"
            if tables.primary_dx
            else ("hosp.services + Note Service" if tables.hosp_services else "Note Service header only")
        )
        print(f"Classification mode: {mode}")
        print("Scanning discharge notes...")

        stats = scan_discharge_notes(
            discharge_path=discharge_path,
            tables=tables,
            min_case_chars=args.min_case_chars,
            min_plan_chars=args.min_plan_chars,
            limit=args.limit,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print_summary(stats)

    if args.json_out:
        write_json_summary(args.json_out, stats, mode, args.min_case_chars, args.min_plan_chars)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
