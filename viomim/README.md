# MIMIC-IV Clinical Case & Treatment Explorer

A lightweight FastAPI + vanilla HTML/JS app for browsing MIMIC-IV-Note clinical cases and human-written treatment recommendations by clinical domain, streamed efficiently from Google Cloud Storage (GCS) on Cloud Run.

## How Efficient GCS Streaming Works

Instead of downloading gigabytes of notes into Cloud Run memory, `extract_subset.py` generates per-domain **byte-offset indexed JSONL** files:

```text
gcs_dataset/
  manifest.json            # ~2 KB domain index
  domains/<slug>.jsonl     # Uncompressed JSONL (1 case per line)
  domains/<slug>.idx       # Packed 12-byte (offset: uint64, length: uint32) entries
```

When a user selects a domain and clicks **Random Case**, the backend performs:
1. A **12-byte HTTP Range read** on `domains/<slug>.idx` in GCS.
2. A **single HTTP Range read** (~5–15 KB) on `domains/<slug>.jsonl` for just that one case.

Memory usage on Cloud Run stays constant O(1) regardless of dataset size.

---

## 1. Extract the Indexed Subset Locally

```bash
python3 extract_subset.py \
  --note-dir ~/Downloads/physionet.org/files/ \
  --out-dir ./gcs_dataset \
  --max-per-domain 500
```
*(Set `--max-per-domain 0` to export all eligible cases.)*

## 2. Upload to GCS

```bash
gcloud storage cp -r ./gcs_dataset gs://<YOUR_BUCKET>/mimic-subset
```

## 3. Run Locally

```bash
pip install -r requirements.txt

# Against local extracted subset (./gcs_dataset)
uvicorn app.main:app --reload --port 8080

# Or streaming directly from GCS (uses Application Default Credentials)
GCS_BUCKET=<YOUR_BUCKET> GCS_PREFIX=mimic-subset uvicorn app.main:app --reload --port 8080
```

## 4. Deploy to Cloud Run (Private — PhysioNet DUA Compliant)

> **Important:** MIMIC-IV is credentialed data. Always deploy with `--no-allow-unauthenticated` and grant `roles/run.invoker` only to authorized users.

```bash
gcloud run deploy mimic-case-explorer \
  --source . \
  --region us-central1 \
  --no-allow-unauthenticated \
  --memory 512Mi \
  --set-env-vars GCS_BUCKET=<YOUR_BUCKET>,GCS_PREFIX=mimic-subset
```

Ensure the Cloud Run service account has `roles/storage.objectViewer` on `gs://<YOUR_BUCKET>`.
