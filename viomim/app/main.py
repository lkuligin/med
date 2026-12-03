"""FastAPI server for the MIMIC-IV Clinical Case & Treatment Explorer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.data_store import BaseCaseStore, create_store

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="MIMIC-IV Clinical Case Explorer")
store: BaseCaseStore = create_store()

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "source": store.source_name}


@app.get("/api/domains")
def list_domains() -> dict[str, Any]:
    return {
        "source": store.source_name,
        "domains": store.list_domains(),
    }


@app.get("/api/cases/random")
def get_random_case(domain: str = Query(..., description="Clinical domain slug")) -> dict[str, Any]:
    try:
        return store.get_case(domain_slug=domain, index=None)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/cases/{domain}/{index}")
def get_case_by_index(domain: str, index: int) -> dict[str, Any]:
    try:
        return store.get_case(domain_slug=domain, index=index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
