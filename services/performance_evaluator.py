"""Rule-based performance evaluator (preliminary, educational - NOT an official judgement).

Rules live in reference_rules.json so an instructor can edit them. Each criterion compares one
measured value (e.g. 'lead_knee_min') to an optional min / max.
Result: Correct | Needs Improvement | Unable to Evaluate.
"""
import json
import config

RULE_KEY = {"Lunge / Attack": "lunge", "Advance": "advance", "Retreat": "retreat"}


def load_rules():
    with open(config.RULES_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def validate_rules(data):
    """Raise ValueError with a readable message if an edited rules file is malformed."""
    if not isinstance(data, dict) or "rules" not in data:
        raise ValueError("Top level must contain a 'rules' object.")
    for mv, block in data["rules"].items():
        for c in block.get("criteria", []):
            for key in ("id", "label", "metric"):
                if key not in c:
                    raise ValueError(f"Rule '{mv}': criterion is missing '{key}'.")
            for key in ("min", "max"):
                if c.get(key) is not None and not isinstance(c[key], (int, float)):
                    raise ValueError(f"Rule '{mv}/{c['id']}': '{key}' must be a number or null.")
    return True


def evaluate(segment, pose_coverage, rules=None):
    out = {"result": "Unable to Evaluate", "messages": [], "criteria": [], "disclaimer": None}
    try:
        rules = rules or load_rules()
    except Exception as exc:
        out["messages"].append(f"Reference rules could not be loaded ({exc}).")
        return out
    out["disclaimer"] = rules.get("disclaimer")
    if segment is None:
        out["messages"].append("Movement sequence could not be verified (no movement detected).")
        return out
    if pose_coverage < rules.get("min_pose_coverage", config.GOOD_POSE_COVERAGE):
        out["messages"].append(f"Insufficient pose visibility ({pose_coverage * 100:.0f}% of frames had a reliable pose).")
        return out
    key = RULE_KEY.get(segment["movement"])
    if key is None or key not in rules["rules"]:
        out["messages"].append(f"No reference rules exist for '{segment['movement']}'. Movement sequence could not be verified.")
        return out
    crit = rules["rules"][key]["criteria"]
    out["source"] = rules["rules"][key].get("source")
    failed, evaluable = 0, 0
    for c in crit:
        val = segment["metrics"].get(c["metric"])
        row = {"label": c["label"], "value": val, "unit": c.get("unit", ""), "min": c.get("min"), "max": c.get("max"), "status": "n/a"}
        if val is None:
            out["criteria"].append(row); continue
        evaluable += 1
        if c.get("min") is not None and val < c["min"]:
            row["status"] = "low"; failed += 1; out["messages"].append(c.get("low_msg") or f"{c['label']} is below the reference range.")
        elif c.get("max") is not None and val > c["max"]:
            row["status"] = "high"; failed += 1; out["messages"].append(c.get("high_msg") or f"{c['label']} is above the reference range.")
        else:
            row["status"] = "ok"
        out["criteria"].append(row)
    if not crit or evaluable / len(crit) < rules.get("min_evaluable_fraction", 0.6):
        out["result"] = "Unable to Evaluate"; out["messages"].append("Too few measurements were available.")
    elif failed == 0:
        out["result"] = "Correct"; out["messages"].append("All measured values are inside the reference ranges.")
    else:
        out["result"] = "Needs Improvement"
    return out
