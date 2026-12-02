"""Steps 2 and 3: compare requirements with a profile, then derive the label.

Everything here is plain Python. Same input, same output, a reason for every
decision, and easy to unit test. The LLM is not involved.
"""
from __future__ import annotations

from .schemas import Check, FitResult, JobRequirements, Profile, Requirement, Status
from .skills import MET_THRESHOLD, UNCLEAR_THRESHOLD, best_match

LEVEL = {"bachelor": 1, "master": 2, "phd": 3}
LEVEL_NAME = {"bachelor": "Bachelor's", "master": "Master's", "phd": "PhD"}
STRONG_FIT_SHARE = 0.6  # share of preferred skills needed for "Strong fit"


# --------------------------------------------------------------------------- step 2: checks

def check_degree(req: Requirement, p: Profile) -> Check:
    level = req.degree_level
    if level is None:
        return Check(requirement=req, status=Status.UNCLEAR, reason="Degree level not stated")
    need = LEVEL[level]
    done = [d for d in p.degrees if d.status == "completed" and LEVEL[d.level] >= need]
    if done:
        return Check(requirement=req, status=Status.MET,
                     reason=f"Has a completed {LEVEL_NAME[done[0].level]} degree")
    ongoing = [d for d in p.degrees if d.status == "in_progress" and LEVEL[d.level] >= need]
    if ongoing:
        d = ongoing[0]
        if req.accepts_in_progress:
            return Check(requirement=req, status=Status.MET,
                         reason=f"Currently pursuing a {LEVEL_NAME[d.level]} degree, which this job accepts")
        when = f", expected {d.end}" if d.end else ""
        return Check(requirement=req, status=Status.NOT_MET_YET,
                     reason=f"{LEVEL_NAME[d.level]} degree still in progress{when}")
    return Check(requirement=req, status=Status.NOT_MET, reason=f"Needs a {LEVEL_NAME[level]} degree")


def check_experience(req: Requirement, p: Profile, internships_count: bool) -> Check:
    need_years = req.min_years or 0
    months = p.fulltime_months + (p.internship_months if internships_count else 0)
    have = f"{months / 12:.1f} years" + (" including internships" if internships_count and p.internship_months else "")
    need = f"{need_years:g} year" + ("" if need_years == 1 else "s")
    if need_years == 0:
        return Check(requirement=req, status=Status.MET, reason="No experience needed")
    if months >= need_years * 12:
        return Check(requirement=req, status=Status.MET, reason=f"Needs {need}, has {have}")
    note = "" if internships_count or not p.internship_months else " (internships not counted by this job)"
    return Check(requirement=req, status=Status.NOT_MET,
                 reason=f"Needs {need}, has {have}{note}")


def check_skill(req: Requirement, p: Profile) -> Check:
    score, match = best_match(req.value, p.skills)
    if score >= MET_THRESHOLD:
        return Check(requirement=req, status=Status.MET, reason=f"Matches '{match}' on the profile")
    if score >= UNCLEAR_THRESHOLD:
        return Check(requirement=req, status=Status.UNCLEAR, reason=f"Possibly '{match}' (similarity {score:.2f})")
    return Check(requirement=req, status=Status.NOT_MET, reason="Not on the profile")


def check_location(req: Requirement, p: Profile) -> Check:
    wanted = {loc.lower() for loc in p.locations}
    if req.value.lower() in wanted or "anywhere" in wanted:
        return Check(requirement=req, status=Status.MET, reason="Matches preferred locations")
    return Check(requirement=req, status=Status.UNCLEAR, reason="Not in preferred locations; ask if open to relocating")


def check(req: Requirement, p: Profile, job: JobRequirements) -> Check:
    if req.type == "degree":
        return check_degree(req, p)
    if req.type == "experience":
        return check_experience(req, p, job.internships_count)
    if req.type == "skill":
        return check_skill(req, p)
    if req.type == "location":
        return check_location(req, p)
    return Check(requirement=req, status=Status.UNCLEAR, reason="Can't be checked from a profile; confirm with the candidate")


# --------------------------------------------------------------------------- step 3: label

FAIL = {Status.NOT_MET, Status.NOT_MET_YET}


def label(job: JobRequirements, p: Profile) -> FitResult:
    checks = [check(r, p, job) for r in job.requirements]
    hard = [c for c in checks if c.requirement.hard]
    core = [c for c in hard if not c.requirement.group]
    groups: dict[str, list[Check]] = {}
    for c in hard:
        if c.requirement.group:
            groups.setdefault(c.requirement.group, []).append(c)

    reasons: list[str] = []

    # Hard requirements: every ungrouped one, plus at least one full group.
    core_failed = [c for c in core if c.status in FAIL]
    group_met = any(all(c.status == Status.MET for c in g) for g in groups.values())
    groups_failed = bool(groups) and all(any(c.status in FAIL for c in g) for g in groups.values())

    if core_failed or groups_failed:
        for c in core_failed:
            reasons.append(f"Missing: {c.requirement.value} ({c.reason})")
        if groups_failed:
            options = []
            for name, g in sorted(groups.items()):
                options.append(" + ".join(c.requirement.value for c in g))
            reasons.append("Meets none of the options: " + " OR ".join(options))
        return FitResult(label="Stretch", reasons=reasons, checks=checks, job=job)

    unclear = [c for c in core if c.status == Status.UNCLEAR]
    if groups and not group_met:
        unclear += [c for g in groups.values() for c in g if c.status == Status.UNCLEAR]
    if unclear:
        reasons += [f"Check: {c.requirement.value} ({c.reason})" for c in unclear]
        return FitResult(label="Unclear", reasons=reasons, checks=checks, job=job)

    reasons.append("Meets every minimum requirement")
    preferred = [c for c in checks if not c.requirement.hard and c.requirement.type == "skill"]
    if not preferred:
        return FitResult(label="Strong fit", reasons=reasons, checks=checks, job=job)
    share = sum(c.status == Status.MET for c in preferred) / len(preferred)
    missing = [c.requirement.value for c in preferred if c.status != Status.MET]
    reasons.append(f"Has {sum(c.status == Status.MET for c in preferred)} of {len(preferred)} preferred skills"
                   + (f"; missing {', '.join(missing)}" if missing else ""))
    return FitResult(label="Strong fit" if share >= STRONG_FIT_SHARE else "Good fit",
                     reasons=reasons, checks=checks, job=job)
