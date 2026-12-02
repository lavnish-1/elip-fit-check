"""Skill matching: does the profile have a skill the posting asks for?

Two backends:
- Embeddings (sentence-transformers, all-MiniLM-L6-v2): matches by meaning, so
  "PyTorch" can count towards "deep learning frameworks". Used when installed.
- Lexical fallback: cleaned text, a small alias list and word overlap. No model
  download needed, fully predictable, used in tests and when embeddings are off.

Both return a score in [0, 1]; the thresholds turn it into Met / Unclear / Not met.
The thresholds are starting points and should be tuned on labelled examples.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

MET_THRESHOLD = float(os.getenv("SKILL_MET", "0.80"))
UNCLEAR_THRESHOLD = float(os.getenv("SKILL_UNCLEAR", "0.60"))

ALIASES = {
    "js": "javascript", "ts": "typescript", "py": "python",
    "reactjs": "react", "react.js": "react", "react js": "react",
    "nodejs": "node", "node.js": "node",
    "ml": "machine learning", "dl": "deep learning", "ai": "artificial intelligence",
    "llm": "llms", "large language models": "llms", "large language model": "llms",
    "k8s": "kubernetes", "postgres": "postgresql", "gcp": "google cloud",
    "rest apis": "rest api", "restful apis": "rest api", "restful api": "rest api",
    "ci/cd": "cicd", "ci cd": "cicd", "ci/cd pipelines": "cicd",
}
STOPWORDS = {"and", "or", "with", "of", "in", "the", "a", "an", "skills", "skill",
             "experience", "strong", "knowledge", "proficiency", "hands", "on", "using"}


def clean(skill: str) -> str:
    s = skill.lower().strip()
    s = ALIASES.get(s, s)
    s = re.sub(r"[^a-z0-9+#/ .]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return ALIASES.get(s, s)


def _tokens(s: str) -> set[str]:
    return {t for t in re.split(r"[ /.]+", s) if t and t not in STOPWORDS}


def lexical_score(a: str, b: str) -> float:
    a, b = clean(a), clean(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    # every word of the shorter skill appears in the longer one ("python" vs "python programming")
    small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if small <= big:
        return 0.85
    return 0.7 * len(ta & tb) / len(ta | tb)


@lru_cache(maxsize=1)
def _model():
    if os.getenv("FITCHECK_EMBEDDINGS", "on").lower() in {"off", "0", "false"}:
        return None
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
    except Exception:  # not installed or model can't be downloaded
        return None


def backend_name() -> str:
    return "embeddings" if _model() is not None else "lexical"


def best_match(required: str, profile_skills: list[str]) -> tuple[float, str | None]:
    """Highest score between the required skill and any profile skill."""
    if not profile_skills:
        return 0.0, None
    best = max(((lexical_score(required, s), s) for s in profile_skills), key=lambda x: x[0])
    model = _model()
    if model is not None and best[0] < 1.0:
        from sentence_transformers import util
        emb = model.encode([required] + profile_skills, normalize_embeddings=True)
        sims = util.cos_sim(emb[0], emb[1:])[0].tolist()
        i = max(range(len(sims)), key=lambda k: sims[k])
        if sims[i] > best[0]:
            best = (float(sims[i]), profile_skills[i])
    return best
