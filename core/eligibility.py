"""Proactive Benefit Discovery: a citizen fills ONE profile and sees every scheme they may qualify for,
with a reason and a cited clause for each decision (eligible / not eligible / need more info).

Rules live in data/scheme_rules.json and are distilled from the same trusted documents the RAG
engine indexes, so every decision links back to a retrievable source section.
"""
from __future__ import annotations

import json
from pathlib import Path

import config

OPS = {
    ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b,
    "==": lambda a, b: a == b, "in": lambda a, b: a in b,
}


def load_rules(path: Path = config.RULES_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _eval(cond: dict, profile: dict) -> bool | None:
    """True / False / None (unknown because a field is missing)."""
    if "all" in cond:
        res = [_eval(c, profile) for c in cond["all"]]
        if False in res:
            return False
        return None if None in res else True
    if "any" in cond:
        res = [_eval(c, profile) for c in cond["any"]]
        if True in res:
            return True
        return None if None in res else False
    val = profile.get(cond["field"])
    if val is None or val == "":
        return None
    try:
        return bool(OPS[cond["op"]](val, cond["value"]))
    except TypeError:
        return None


def _check_list(conds: list[dict], profile: dict, source: str, section: str):
    passed, failed, unknown = [], [], []
    for c in conds:
        r = _eval(c, profile)
        item = {"rule": c.get("why", c.get("field", "condition")), "source": source, "section": section}
        (passed if r is True else failed if r is False else unknown).append(item)
    return passed, failed, unknown


def assess(profile: dict, rules: dict | None = None) -> list[dict]:
    rules = rules or load_rules()
    six = rules["six_step"]
    p = dict(profile)
    if p.get("monthly_household_income") is not None and p.get("annual_family_income") is None:
        p["annual_family_income"] = p["monthly_household_income"] * 12
    results = []
    for s in rules["schemes"]:
        passed, failed, unknown = _check_list(s["all"], p, s["source"], s["section"])
        if s.get("six_step"):
            a, b, c = _check_list(six["all"], p, six["source"], six["section"])
            passed += a; failed += b; unknown += c
        status = "not_eligible" if failed else ("needs_info" if unknown else "eligible")
        benefit = s.get("benefit_annual", 0)
        if s.get("benefit_multiplier"):
            benefit *= int(p.get(s["benefit_multiplier"]) or 0)
        results.append({
            "id": s["id"], "name": s["name"], "domain": s["domain"], "status": status,
            "benefit_annual": benefit if status == "eligible" else 0, "benefit_text": s["benefit_text"],
            "passed": passed, "failed": failed, "unknown": unknown, "apply": s.get("apply", ""),
            "source": s["source"], "section": s["section"], "group": s.get("exclusive_group"),
            "conditional": s.get("conditional", False), "note": "",
        })
    # Only one pension per household (NTR Bharosa doc, Eligibility): keep the highest, show the rest as alternatives
    groups: dict[str, list[dict]] = {}
    for r in results:
        if r["group"] and r["status"] == "eligible":
            groups.setdefault(r["group"], []).append(r)
    for members in groups.values():
        members.sort(key=lambda r: -r["benefit_annual"])
        for alt in members[1:]:
            alt.update(status="alternative", benefit_annual=0,
                       note=f"Only one of these pensions is ordinarily allowed per household; "
                            f"counted under {members[0]['name']}.")
    for r in results:
        if r["conditional"] and r["status"] == "eligible":
            r["note"] = "Paid only if the student qualifies in the selection test; not counted in the total."
    order = {"eligible": 0, "alternative": 1, "needs_info": 2, "not_eligible": 3}
    return sorted(results, key=lambda r: (order[r["status"]], -r["benefit_annual"]))


def summary(results: list[dict]) -> dict:
    el = [r for r in results if r["status"] == "eligible"]
    return {"eligible": len(el), "needs_info": sum(r["status"] == "needs_info" for r in results),
            "annual_value": sum(r["benefit_annual"] for r in el if not r["conditional"])}
