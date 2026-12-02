"""Measure the pipeline on hand-labelled cases.

  python eval/run_eval.py --gold   rules only: uses the hand-written extraction in eval/gold
  python eval/run_eval.py          full pipeline: the LLM extracts requirements itself

Reports:
- label accuracy over all (posting, profile) cases
- wrong "Strong fit" labels (the error that costs users' trust the most)
- extraction quality vs the hand-written gold requirements (full pipeline only)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from fitcheck import extract, label  # noqa: E402
from fitcheck.schemas import JobRequirements, Profile  # noqa: E402
from fitcheck.skills import backend_name, clean  # noqa: E402


def key(r) -> tuple:
    """How we decide two requirements are 'the same' when comparing to gold."""
    if r.type == "degree":
        return ("degree", r.degree_level, r.hard)
    if r.type == "experience":
        return ("experience", float(r.min_years or 0), r.hard)
    if r.type == "skill":
        return ("skill", clean(r.value), r.hard)
    return (r.type, r.hard)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", action="store_true", help="use hand-written extraction (tests the rules only)")
    args = ap.parse_args()

    cases = json.loads((ROOT / "labels.json").read_text())
    profiles = {p.stem: Profile.model_validate_json(p.read_text()) for p in (ROOT / "profiles").glob("*.json")}
    jobs, ex_stats = {}, Counter()

    for posting in sorted({c["posting"] for c in cases}):
        gold = JobRequirements.model_validate_json((ROOT / "gold" / f"{posting}.json").read_text())
        if args.gold:
            jobs[posting] = gold
            continue
        text = (ROOT / "postings" / f"{posting}.txt").read_text(encoding="utf-8")
        job, dropped = extract(text)
        jobs[posting] = job
        g, p = Counter(map(key, gold.requirements)), Counter(map(key, job.requirements))
        ex_stats["gold"] += sum(g.values())
        ex_stats["found"] += sum((g & p).values())
        ex_stats["extra"] += sum((p - g).values())
        ex_stats["dropped"] += len(dropped)
        ex_stats["internships_flag_ok"] += int(job.internships_count == gold.internships_count)
        missed = list((g - p).elements())
        if missed:
            print(f"  [{posting}] missed or different: {missed}")

    confusion, wrong = Counter(), []
    for c in cases:
        got = label(jobs[c["posting"]], profiles[c["profile"]]).label
        confusion[(c["expected"], got)] += 1
        if got != c["expected"]:
            wrong.append((c["posting"], c["profile"], c["expected"], got))

    n = len(cases)
    correct = sum(v for (e, g), v in confusion.items() if e == g)
    strong_wrong = sum(v for (e, g), v in confusion.items() if g == "Strong fit" and e != "Strong fit")
    strong_total = sum(v for (e, g), v in confusion.items() if g == "Strong fit")

    print(f"\nMode: {'gold extraction (rules only)' if args.gold else 'LLM extraction + rules'}")
    print(f"Skill matching: {backend_name()}")
    print(f"Label accuracy: {correct}/{n} = {correct / n:.0%}")
    print(f"Wrong 'Strong fit' labels: {strong_wrong} of {strong_total} predicted Strong fit")
    if not args.gold:
        print(f"Extraction: found {ex_stats['found']}/{ex_stats['gold']} gold requirements, "
              f"{ex_stats['extra']} extra, {ex_stats['dropped']} dropped by grounding, "
              f"internships flag correct on {ex_stats['internships_flag_ok']}/{len(jobs)} postings")
    if wrong:
        print("\nDisagreements (posting, profile, expected, got):")
        for w in wrong:
            print("  ", *w)


if __name__ == "__main__":
    main()
