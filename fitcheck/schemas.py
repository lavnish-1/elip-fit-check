"""Data shapes used everywhere in the pipeline.

Pydantic models do two jobs:
1. They describe the JSON the LLM must return (we send the schema to the model).
2. They validate that JSON, so a broken or incomplete answer is rejected
   before it can reach the rules.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

DegreeLevel = Literal["bachelor", "master", "phd"]


class Requirement(BaseModel):
    """One requirement found in a job posting."""

    type: Literal["degree", "experience", "skill", "location", "other"] = Field(
        description="What kind of requirement this is."
    )
    value: str = Field(
        description="Short name, e.g. \"Master's degree\", \"2 years\", \"Python\", \"Bengaluru\"."
    )
    hard: bool = Field(
        description="True for a minimum / must-have. False for preferred, nice to have, bonus."
    )
    group: Optional[str] = Field(
        default=None,
        description=(
            "Only for either/or minimums. Requirements that belong to the same option share a "
            "letter (\"A\", \"B\"). The candidate must satisfy every requirement of at least one "
            "group. Null when the requirement applies on its own."
        ),
    )
    degree_level: Optional[DegreeLevel] = Field(
        default=None, description="For degree requirements: bachelor, master or phd."
    )
    accepts_in_progress: bool = Field(
        default=False,
        description="For degree requirements: true if students currently pursuing the degree qualify.",
    )
    min_years: Optional[float] = Field(
        default=None, description="For experience requirements: minimum years (0 if none needed)."
    )
    source_text: str = Field(
        description="The exact sentence or phrase copied from the posting that states this requirement."
    )


class JobRequirements(BaseModel):
    """Everything extracted from one posting."""

    title: Optional[str] = None
    company: Optional[str] = None
    internships_count: bool = Field(
        default=False,
        description="True if the posting says internships, co-ops or projects count as experience.",
    )
    requirements: list[Requirement] = Field(default_factory=list)


class Degree(BaseModel):
    level: DegreeLevel
    field: str = ""
    status: Literal["completed", "in_progress"]
    end: Optional[str] = Field(default=None, description="YYYY-MM, finished or expected.")


class Profile(BaseModel):
    name: str
    degrees: list[Degree] = Field(default_factory=list)
    fulltime_months: int = 0
    internship_months: int = 0
    skills: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)


class Status(str, Enum):
    MET = "met"
    NOT_MET = "not_met"
    NOT_MET_YET = "not_met_yet"  # e.g. degree still in progress
    UNCLEAR = "unclear"


class Check(BaseModel):
    """Result of comparing one requirement with the profile."""

    requirement: Requirement
    status: Status
    reason: str


Label = Literal["Strong fit", "Good fit", "Stretch", "Unclear"]


class FitResult(BaseModel):
    label: Label
    reasons: list[str]
    checks: list[Check]
    job: JobRequirements
    dropped: list[Requirement] = Field(
        default_factory=list,
        description="Requirements the model returned whose source_text is not in the posting.",
    )
