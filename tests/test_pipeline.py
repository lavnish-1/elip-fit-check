"""Unit tests. No LLM or network needed: the model call is replaced by a fake."""
import json
from pathlib import Path

import pytest

from fitcheck import ExtractionError, extract, label
from fitcheck import liveness
from fitcheck.schemas import JobRequirements, Profile, Requirement, Status

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"


def load_profile(name):
    return Profile.model_validate_json((EVAL / "profiles" / f"{name}.json").read_text())


def gold(name):
    return JobRequirements.model_validate_json((EVAL / "gold" / f"{name}.json").read_text())


def posting(name):
    return (EVAL / "postings" / f"{name}.txt").read_text(encoding="utf-8")


# ----------------------------------------------------------------- rules

def test_kla_style_either_or_is_stretch_for_mtech_student():
    result = label(gold("01_ai_engineer_masters_or_bachelors"), load_profile("lavnish"))
    assert result.label == "Stretch"
    master = next(c for c in result.checks if c.requirement.degree_level == "master")
    assert master.status == Status.NOT_MET_YET  # M.Tech still in progress


def test_master_graduate_meets_group_a():
    assert label(gold("01_ai_engineer_masters_or_bachelors"), load_profile("ms_grad")).label == "Strong fit"


def test_internships_count_only_when_posting_says_so():
    # Apple-style posting counts internships: 16 internship months meet "1 year"
    result = label(gold("02_swe_ai_platforms_internships_count"), load_profile("lavnish"))
    exp = next(c for c in result.checks if c.requirement.type == "experience")
    assert exp.status == Status.MET
    # Data-scientist posting does not: same profile, internships ignored
    result = label(gold("08_data_scientist"), load_profile("lavnish"))
    exp = next(c for c in result.checks if c.requirement.type == "experience")
    assert exp.status == Status.NOT_MET and "not counted" in exp.reason


def test_degree_in_progress_accepted_when_posting_allows():
    data = load_profile("lavnish").model_dump()
    data["degrees"] = [{"level": "bachelor", "field": "CSE", "status": "in_progress", "end": "2027-05"}]
    p = Profile.model_validate(data)
    result = label(gold("10_ml_intern_students"), p)
    degree = next(c for c in result.checks if c.requirement.type == "degree")
    assert degree.status == Status.MET


def test_work_authorization_is_unclear_not_guessed():
    assert label(gold("09_us_work_authorization"), load_profile("lavnish")).label == "Unclear"


def test_missing_hard_skill_is_stretch_with_reason():
    result = label(gold("04_ai_startup_swe_intern"), load_profile("experienced"))
    assert result.label == "Stretch"
    assert any("LLMs" in r for r in result.reasons)


def test_every_check_has_a_reason():
    result = label(gold("03_computer_vision_engineer"), load_profile("lavnish"))
    assert all(c.reason for c in result.checks)


# ----------------------------------------------------------------- extraction

def fake_llm(payload):
    calls = {"n": 0}

    def call(_posting, _extra=""):
        calls["n"] += 1
        return payload(calls["n"]) if callable(payload) else payload
    call.calls = calls
    return call


def test_extraction_is_validated_and_grounded(tmp_path, monkeypatch):
    monkeypatch.setattr("fitcheck.extraction.CACHE_DIR", tmp_path)
    job_json = gold("01_ai_engineer_masters_or_bachelors").model_dump()
    job_json["requirements"].append(Requirement(
        type="skill", value="Rust", hard=True, source_text="Expert Rust developer").model_dump())
    job, dropped = extract(posting("01_ai_engineer_masters_or_bachelors"), call=fake_llm(json.dumps(job_json)))
    assert [r.value for r in dropped] == ["Rust"]  # invented requirement removed
    assert all(r.value != "Rust" for r in job.requirements)


def test_invalid_answer_is_retried_once(tmp_path, monkeypatch):
    monkeypatch.setattr("fitcheck.extraction.CACHE_DIR", tmp_path)
    good = gold("05_senior_backend").model_dump_json()
    call = fake_llm(lambda n: "not json" if n == 1 else good)
    job, _ = extract(posting("05_senior_backend"), call=call)
    assert call.calls["n"] == 2 and len(job.requirements) == 5


def test_two_invalid_answers_raise(tmp_path, monkeypatch):
    monkeypatch.setattr("fitcheck.extraction.CACHE_DIR", tmp_path)
    with pytest.raises(ExtractionError):
        extract(posting("05_senior_backend"), call=fake_llm('{"requirements": [{"type": "salary"}]}'))


def test_cache_means_one_llm_call_per_posting(tmp_path, monkeypatch):
    monkeypatch.setattr("fitcheck.extraction.CACHE_DIR", tmp_path)
    call = fake_llm(gold("07_frontend_intern").model_dump_json())
    extract(posting("07_frontend_intern"), call=call)
    extract(posting("07_frontend_intern"), call=call)
    assert call.calls["n"] == 1


# ----------------------------------------------------------------- liveness

@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://127.0.0.1:8000/", "http://localhost/admin",
                                 "http://169.254.169.254/latest/meta-data"])
def test_liveness_refuses_unsafe_urls(url):
    assert liveness.check(url).status == "unknown"


def test_linkedin_is_reported_unknown_not_guessed():
    out = liveness.check("https://www.linkedin.com/jobs/view/123")
    assert out.status == "unknown" and out.method == "linkedin"


def test_greenhouse_404_means_closed(monkeypatch):
    class R:
        status_code = 404
        text = ""
    monkeypatch.setattr(liveness, "_safe", lambda url: None)
    monkeypatch.setattr(liveness, "_get", lambda url: R())
    out = liveness.check("https://job-boards.greenhouse.io/acme/jobs/7723230003")
    assert out.status == "closed" and out.method == "greenhouse_api"


# ----------------------------------------------------------------- API

def test_api_end_to_end(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module
    from fitcheck import extraction

    good = gold("01_ai_engineer_masters_or_bachelors").model_dump_json()
    real_extract = extraction.extract
    monkeypatch.setattr(extraction, "extract", lambda text, call=None: real_extract(
        text, call=lambda p, e="": good, use_cache=False))
    client = TestClient(app_module.app)
    r = client.post("/api/check", json={
        "job_text": posting("01_ai_engineer_masters_or_bachelors"),
        "profile": json.loads((EVAL / "profiles" / "lavnish.json").read_text())})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == "Stretch" and len(body["checks"]) == 7
    assert client.post("/api/check", json={"job_text": "short", "profile": body["job"]}).status_code == 422
