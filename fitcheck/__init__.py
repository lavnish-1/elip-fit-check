"""Fit check: explainable job-fit labels for a job posting and a candidate profile."""
from . import extraction
from .extraction import ExtractionError, extract
from .rules import label
from .schemas import FitResult, JobRequirements, Profile

__all__ = ["extract", "label", "ExtractionError", "FitResult", "JobRequirements", "Profile", "fit"]


def fit(posting: str, profile: Profile, call=None) -> FitResult:
    """Full pipeline: extract requirements (LLM), then compare and label (rules)."""
    job, dropped = extraction.extract(posting, call=call)
    result = label(job, profile)
    return result.model_copy(update={"dropped": dropped})
