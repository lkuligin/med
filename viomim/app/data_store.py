"""Efficient O(1) byte-range streaming data store for GCS and local indexed JSONL datasets."""

from __future__ import annotations

import json
import os
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INDEX_STRUCT = struct.Struct("<QI")  # (offset: uint64, length: uint32) = 12 bytes


@dataclass(frozen=True)
class DomainInfo:
    slug: str
    name: str
    count: int
    data_file: str
    index_file: str


class BaseCaseStore:
    source_name: str = "unknown"

    def list_domains(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_case(self, domain_slug: str, index: int | None = None) -> dict[str, Any]:
        raise NotImplementedError


class LocalCaseStore(BaseCaseStore):
    """Streams single cases from local indexed JSONL files via seek() + read()."""

    source_name = "local"

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        manifest_path = root_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._domains: dict[str, DomainInfo] = {
            d["slug"]: DomainInfo(**d) for d in manifest["domains"]
        }

    def list_domains(self) -> list[dict[str, Any]]:
        return [
            {"slug": d.slug, "name": d.name, "count": d.count}
            for d in self._domains.values()
        ]

    def get_case(self, domain_slug: str, index: int | None = None) -> dict[str, Any]:
        info = self._domains.get(domain_slug)
        if not info or info.count <= 0:
            raise KeyError(f"Unknown or empty domain: {domain_slug}")

        idx = random.randrange(info.count) if index is None else (index % info.count)
        idx_path = self.root_dir / info.index_file
        data_path = self.root_dir / info.data_file

        with open(idx_path, "rb") as f:
            f.seek(idx * INDEX_STRUCT.size)
            raw_entry = f.read(INDEX_STRUCT.size)
        offset, length = INDEX_STRUCT.unpack(raw_entry)

        with open(data_path, "rb") as f:
            f.seek(offset)
            raw_line = f.read(length)

        record = json.loads(raw_line.decode("utf-8"))
        return {
            "record": record,
            "meta": {
                "source": self.source_name,
                "domain_slug": info.slug,
                "domain_name": info.name,
                "index": idx,
                "total": info.count,
                "bytes_streamed": INDEX_STRUCT.size + length,
            },
        }


class GCSCaseStore(BaseCaseStore):
    """Streams single cases directly from GCS using HTTP byte-range reads (O(1) memory)."""

    source_name = "gcs"

    def __init__(self, bucket_name: str, prefix: str = "") -> None:
        from google.cloud import storage  # Lazy import so local dev works without GCP creds

        self.bucket_name = bucket_name
        self.prefix = prefix.strip("/")
        self._client = storage.Client()
        self._bucket = self._client.bucket(bucket_name)

        manifest_bytes = self._blob("manifest.json").download_as_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        self._domains: dict[str, DomainInfo] = {
            d["slug"]: DomainInfo(**d) for d in manifest["domains"]
        }

    def _blob(self, rel_path: str):
        full_path = f"{self.prefix}/{rel_path}" if self.prefix else rel_path
        return self._bucket.blob(full_path)

    def list_domains(self) -> list[dict[str, Any]]:
        return [
            {"slug": d.slug, "name": d.name, "count": d.count}
            for d in self._domains.values()
        ]

    def get_case(self, domain_slug: str, index: int | None = None) -> dict[str, Any]:
        info = self._domains.get(domain_slug)
        if not info or info.count <= 0:
            raise KeyError(f"Unknown or empty domain: {domain_slug}")

        idx = random.randrange(info.count) if index is None else (index % info.count)

        # 1. Byte-range read of just the 12-byte index entry from GCS
        start_idx = idx * INDEX_STRUCT.size
        raw_entry = self._blob(info.index_file).download_as_bytes(
            start=start_idx,
            end=start_idx + INDEX_STRUCT.size - 1,
        )
        offset, length = INDEX_STRUCT.unpack(raw_entry)

        # 2. Byte-range read of ONLY the single JSONL line from GCS
        raw_line = self._blob(info.data_file).download_as_bytes(
            start=offset,
            end=offset + length - 1,
        )
        record = json.loads(raw_line.decode("utf-8"))
        return {
            "record": record,
            "meta": {
                "source": self.source_name,
                "gcs_bucket": self.bucket_name,
                "domain_slug": info.slug,
                "domain_name": info.name,
                "index": idx,
                "total": info.count,
                "bytes_streamed": INDEX_STRUCT.size + length,
            },
        }


class DemoCaseStore(BaseCaseStore):
    """Built-in synthetic demo dataset used only when no GCS bucket or local dataset is configured."""

    source_name = "demo"

    def __init__(self) -> None:
        self._cases: dict[str, list[dict[str, Any]]] = {
            "oncology": [
                {
                    "case_id": "DEMO-ONC-001",
                    "hadm_id": "20000001",
                    "subject_id": "10000001",
                    "clinical_domain": "Oncology",
                    "clinical_case_fields": [
                        {"field": "patients.anchor_age", "value": "64", "group": "Demographics"},
                        {"field": "patients.gender", "value": "F", "group": "Demographics"},
                        {"field": "admissions.race", "value": "BLACK/AFRICAN AMERICAN", "group": "Demographics"},
                        {"field": "admissions.insurance", "value": "Medicare", "group": "Demographics"},
                        {"field": "services.curr_service", "value": "OMED", "group": "Admission"},
                        {"field": "diagnoses_icd.primary_icd", "value": "C50911 (ICD-10) — Malignant neoplasm of unspecified site of right female breast", "group": "Admission"},
                        {"field": "discharge.chief_complaint", "value": "Fever and chills", "group": "Clinical Presentation"},
                        {"field": "discharge.history_of_present_illness", "value": "64yo F with Stage IIIB breast cancer s/p cycle 3 doxorubicin/cyclophosphamide 9 days ago presenting with Tmax 101.8F, rigors, and fatigue. No cough, dysuria, or diarrhea.", "group": "Clinical Presentation"},
                        {"field": "discharge.physical_exam_admission", "value": "T 101.4, HR 112, BP 104/66, RR 20, SpO2 97% RA. Port site clean without erythema or tenderness. Lungs clear bilaterally.", "group": "Objective Findings"},
                        {"field": "discharge.pertinent_results", "value": "WBC 0.4 (ANC 120), Hgb 9.8, Plt 94, Cr 1.0, Lactate 2.1. CXR: no acute cardiopulmonary process.", "group": "Objective Findings"},
                    ],
                    "treatment_recommendation": (
                        "Inpatient Treatment & Hospital Course:\n"
                        "# Febrile neutropenia: Blood and urine cultures obtained; initiated empiric IV cefepime 2g q8h and IV crystalloids. "
                        "Started filgrastim (G-CSF) daily until ANC > 500. Cultures remained negative at 48h; defervesced on hospital day 2 and transitioned to oral levofloxacin + amoxicillin-clavulanate.\n\n"
                        "Discharge Medications:\n"
                        "1. Amoxicillin-Clavulanate 875-125 mg PO q12h x 5 days\n"
                        "2. Levofloxacin 500 mg PO daily x 5 days\n"
                        "3. Ondansetron 8 mg PO q8h PRN nausea"
                    ),
                    "discharge_fields": [
                        {"field": "discharge.discharge_diagnosis", "value": "Febrile neutropenia, chemotherapy-induced; Stage IIIB breast cancer"},
                        {"field": "discharge.discharge_condition", "value": "Mental Status: Clear and coherent. Level of Consciousness: Alert and interactive. Activity Status: Ambulatory - Independent."},
                        {"field": "discharge.discharge_disposition", "value": "Home"},
                        {"field": "discharge.followup_instructions", "value": "Follow up with Medical Oncology in 3 days for repeat CBC with differential; return to ED for fever > 100.4F."},
                    ],
                }
            ],
            "gynecology_obstetrics": [
                {
                    "case_id": "DEMO-GYN-001",
                    "hadm_id": "20000002",
                    "subject_id": "10000002",
                    "clinical_domain": "Gynecology & Obstetrics",
                    "clinical_case_fields": [
                        {"field": "patients.anchor_age", "value": "34", "group": "Demographics"},
                        {"field": "patients.gender", "value": "F", "group": "Demographics"},
                        {"field": "admissions.insurance", "value": "Private", "group": "Demographics"},
                        {"field": "services.curr_service", "value": "GYN", "group": "Admission"},
                        {"field": "discharge.chief_complaint", "value": "Right lower quadrant abdominal pain", "group": "Clinical Presentation"},
                        {"field": "discharge.history_of_present_illness", "value": "34yo F presenting with sudden-onset severe RLQ pain and nausea for 6 hours. Urine hCG negative. Pelvic ultrasound shows 6.5 cm right adnexal cyst with absent Doppler flow.", "group": "Clinical Presentation"},
                        {"field": "discharge.physical_exam_admission", "value": "T 98.7, HR 104, BP 118/74. Abdomen tender in RLQ with guarding.", "group": "Objective Findings"},
                    ],
                    "treatment_recommendation": (
                        "Inpatient Treatment & Hospital Course:\n"
                        "Taken emergently to the OR for diagnostic laparoscopy. Right ovary torsed 3x with viable tissue after detorsion; right ovarian cystectomy performed without complication. Post-op pain well controlled.\n\n"
                        "Discharge Medications:\n"
                        "1. Ibuprofen 600 mg PO q6h PRN pain\n"
                        "2. Acetaminophen 650 mg PO q6h PRN pain"
                    ),
                    "discharge_fields": [
                        {"field": "discharge.discharge_diagnosis", "value": "Right ovarian torsion s/p laparoscopic detorsion and cystectomy"},
                        {"field": "discharge.discharge_condition", "value": "Stable, ambulating independently, tolerating regular diet"},
                        {"field": "discharge.discharge_disposition", "value": "Home"},
                        {"field": "discharge.followup_instructions", "value": "Gynecology post-op check in 2 weeks; pelvic rest for 2 weeks."},
                    ],
                }
            ],
            "ophthalmology": [
                {
                    "case_id": "DEMO-OPH-001",
                    "hadm_id": "20000003",
                    "subject_id": "10000003",
                    "clinical_domain": "Ophthalmology",
                    "clinical_case_fields": [
                        {"field": "patients.anchor_age", "value": "52", "group": "Demographics"},
                        {"field": "patients.gender", "value": "M", "group": "Demographics"},
                        {"field": "admissions.insurance", "value": "Medicaid", "group": "Demographics"},
                        {"field": "diagnoses_icd.primary_icd", "value": "H05011 (ICD-10) — Cellulitis of right orbit", "group": "Admission"},
                        {"field": "discharge.chief_complaint", "value": "Right eye swelling and pain with eye movement", "group": "Clinical Presentation"},
                        {"field": "discharge.history_of_present_illness", "value": "52yo M with recent ethmoid sinusitis presenting with 2 days of progressive right periorbital erythema, proptosis, and painful extraocular movements.", "group": "Clinical Presentation"},
                        {"field": "discharge.pertinent_results", "value": "WBC 15.2. CT orbits: right post-septal fat stranding with small medial subperiosteal fluid collection, ethmoid sinus opacification.", "group": "Objective Findings"},
                    ],
                    "treatment_recommendation": (
                        "Inpatient Treatment & Hospital Course:\n"
                        "Ophthalmology and ENT consulted. Initiated IV vancomycin + ampicillin-sulbactam with close visual acuity and pupil checks q4h. Marked improvement in proptosis and EOM pain by day 3 without surgical drainage.\n\n"
                        "Discharge Medications:\n"
                        "1. Amoxicillin-Clavulanate 875-125 mg PO q12h x 14 days\n"
                        "2. Saline nasal spray BID"
                    ),
                    "discharge_fields": [
                        {"field": "discharge.discharge_diagnosis", "value": "Right orbital cellulitis secondary to ethmoid sinusitis"},
                        {"field": "discharge.discharge_condition", "value": "Stable, vision intact 20/25 OU, full EOM without pain"},
                        {"field": "discharge.discharge_disposition", "value": "Home"},
                        {"field": "discharge.followup_instructions", "value": "Ophthalmology clinic in 3 days; return immediately for vision changes or worsening swelling."},
                    ],
                }
            ],
        }
        self._names = {
            "oncology": "Oncology",
            "gynecology_obstetrics": "Gynecology & Obstetrics",
            "ophthalmology": "Ophthalmology",
        }

    def list_domains(self) -> list[dict[str, Any]]:
        return [
            {"slug": slug, "name": self._names[slug], "count": len(items)}
            for slug, items in self._cases.items()
        ]

    def get_case(self, domain_slug: str, index: int | None = None) -> dict[str, Any]:
        items = self._cases.get(domain_slug)
        if not items:
            raise KeyError(f"Unknown domain: {domain_slug}")
        idx = random.randrange(len(items)) if index is None else (index % len(items))
        record = items[idx]
        return {
            "record": record,
            "meta": {
                "source": self.source_name,
                "domain_slug": domain_slug,
                "domain_name": self._names[domain_slug],
                "index": idx,
                "total": len(items),
                "bytes_streamed": len(json.dumps(record).encode("utf-8")),
            },
        }


def create_store() -> BaseCaseStore:
    """Instantiate GCSCaseStore if GCS_BUCKET is set, else LocalCaseStore, else DemoCaseStore."""
    gcs_bucket = os.getenv("GCS_BUCKET", "").strip()
    if gcs_bucket:
        return GCSCaseStore(bucket_name=gcs_bucket, prefix=os.getenv("GCS_PREFIX", ""))

    local_dir = Path(os.getenv("LOCAL_DATA_DIR", "gcs_dataset"))
    if (local_dir / "manifest.json").is_file():
        return LocalCaseStore(local_dir)

    return DemoCaseStore()
