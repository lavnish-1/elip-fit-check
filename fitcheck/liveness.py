"""Step 4: is the job still open?

Order of preference:
1. Hiring platforms with public job APIs (Greenhouse, Lever). A job that is no
   longer listed there has closed. This is the most reliable signal.
2. Any other page: closed if it returns 404/410 or says the job is closed.
3. LinkedIn blocks automated access and its terms forbid scraping, so it is
   reported as "unknown" instead of guessed.

Because this fetches URLs supplied by users, it only allows http(s) and refuses
private or local addresses (basic protection against SSRF).
"""
from __future__ import annotations

import ipaddress
import re
import socket
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

CLOSED_PHRASES = [
    "no longer accepting applications", "this job is no longer available", "position has been filled",
    "job has expired", "this job has been closed", "no longer open", "posting has closed",
    "job is closed", "this position is closed",
]


class Liveness(BaseModel):
    status: str  # "open", "closed" or "unknown"
    method: str
    detail: str
    checked_at: str


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _safe(url: str) -> str | None:
    """Return an error message if the URL must not be fetched."""
    parts = urlparse(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return "Only http(s) links are allowed"
    try:
        for info in socket.getaddrinfo(parts.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return "Private or local addresses are not allowed"
    except socket.gaierror:
        return "Host not found"
    return None


def _get(url: str) -> httpx.Response:
    return httpx.get(url, timeout=10, follow_redirects=True,
                     headers={"User-Agent": "fitcheck-prototype/0.1"})


def check(url: str) -> Liveness:
    url = url.strip()
    host = urlparse(url).hostname or ""
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        return Liveness(status="unknown", method="linkedin",
                        detail="LinkedIn blocks automated checks; use the company's own careers link",
                        checked_at=_now())
    problem = _safe(url)
    if problem:
        return Liveness(status="unknown", method="refused", detail=problem, checked_at=_now())

    try:

        m = re.search(r"greenhouse\.io/([^/]+)/jobs/(\d+)", url)
        if m:
            board, job_id = m.groups()
            r = _get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}")
            status = "open" if r.status_code == 200 else "closed" if r.status_code == 404 else "unknown"
            return Liveness(status=status, method="greenhouse_api",
                            detail=f"Greenhouse API returned {r.status_code}", checked_at=_now())

        m = re.search(r"jobs\.lever\.co/([^/]+)/([0-9a-f-]{36})", url)
        if m:
            company, job_id = m.groups()
            r = _get(f"https://api.lever.co/v0/postings/{company}/{job_id}")
            status = "open" if r.status_code == 200 else "closed" if r.status_code == 404 else "unknown"
            return Liveness(status=status, method="lever_api",
                            detail=f"Lever API returned {r.status_code}", checked_at=_now())

        r = _get(url)
        if r.status_code in (404, 410):
            return Liveness(status="closed", method="page", detail=f"Page returned {r.status_code}", checked_at=_now())
        text = r.text.lower()[:500_000]
        for phrase in CLOSED_PHRASES:
            if phrase in text:
                return Liveness(status="closed", method="page", detail=f"Page says '{phrase}'", checked_at=_now())
        if r.status_code == 200:
            return Liveness(status="open", method="page",
                            detail="Page loads and shows no 'closed' message (not fully verified)", checked_at=_now())
        return Liveness(status="unknown", method="page", detail=f"Page returned {r.status_code}", checked_at=_now())
    except httpx.HTTPError as err:
        return Liveness(status="unknown", method="error", detail=f"Could not fetch: {err.__class__.__name__}",
                        checked_at=_now())
