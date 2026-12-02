"""FastAPI app: POST a job posting and a profile, get the checklist and fit label.

Run:  uvicorn app:app --reload   then open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from fitcheck import ExtractionError, Profile, fit
from fitcheck import liveness
from fitcheck.skills import backend_name

ROOT = Path(__file__).parent
app = FastAPI(title="Fit check", version="0.1.0",
              description="Explainable job-fit labels: the LLM reads the posting, rules decide the fit.")


class CheckRequest(BaseModel):
    job_text: str = Field(min_length=30, description="The full job description")
    profile: Profile
    job_url: Optional[str] = Field(default=None, description="Optional link to check if the job is still open")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/profile/default")
def default_profile():
    return json.loads((ROOT / "profiles" / "lavnish.json").read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {"ok": True, "skill_matching": backend_name()}


@app.post("/api/check")
def check(req: CheckRequest):
    try:
        result = fit(req.job_text, req.profile)
    except ExtractionError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    out = result.model_dump(mode="json")
    if req.job_url:
        out["liveness"] = liveness.check(req.job_url).model_dump()
        if out["liveness"]["status"] == "closed":
            out["reasons"].insert(0, "This listing looks closed: " + out["liveness"]["detail"])
    return out
