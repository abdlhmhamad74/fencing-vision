"""Step 3 - derive (a) the attack gate and (b) the default LUNGE reference ranges from MFAD.

    python -m training.derive_reference_rules

(a) models/attack_gate.json  - thresholds a movement window must pass to be called "attack-like".
    Set at the 10th/90th percentile of MFAD attacks, so ~90% of each single condition is met by
    real attacks. MFAD has NO non-attack data, so the false-positive rate on advances/retreats is
    NOT measured here (test with the MIT videos or AGH FFD).
(b) reference_rules.json     - ranges for the performance evaluator. Lunge ranges are the
    5th-95th percentile of ELITE (level 3) fencers in MFAD; advance/retreat values are unvalidated
    starter values. Existing file is only overwritten with --force so manual edits are kept.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def main():
    d = np.load(os.path.join(config.PROCESSED_DIR, "mfad_features.npz"), allow_pickle=True)
    M = {n: d["metrics"][:, i] for i, n in enumerate(d["metric_names"])}
    lvl = d["level"]; act = d["y"]
    pct = lambda v, q: float(np.percentile(v, q))

    gate = {
        "wpn_elbow_max_min": round(pct(M["wpn_elbow_max"], 10), 1),
        "rear_knee_max_min": round(pct(M["rear_knee_max"], 10), 1),
        "ankle_sep_gain_min": round(pct(M["ankle_sep_gain"], 10), 2),
        "lead_knee_min_max": round(pct(M["lead_knee_min"], 90), 1),
        "derived_from": f"MFAD, all {len(act)} attack sequences, 10th/90th percentile",
    }
    hits = ((M["wpn_elbow_max"] >= gate["wpn_elbow_max_min"]).astype(int) + (M["rear_knee_max"] >= gate["rear_knee_max_min"]) +
            (M["ankle_sep_gain"] >= gate["ankle_sep_gain_min"]) + (M["lead_knee_min"] <= gate["lead_knee_min_max"]))
    gate["min_conditions_met"] = 3          # a window is "attack-like" if >= 3 of the 4 conditions hold
    ok = hits >= gate["min_conditions_met"]
    gate["recall_on_mfad_attacks"] = round(float(ok.mean()), 3)
    gate["note"] = "False-positive rate on non-attack footwork is NOT measured (no such data in MFAD)."
    with open(config.GATE_PATH, "w") as fh:
        json.dump(gate, fh, indent=2)
    print("attack gate:", gate)

    if os.path.exists(config.RULES_PATH) and "--force" not in sys.argv:
        print("reference_rules.json exists - kept (use --force to regenerate)."); return 0

    elite = (lvl == "elite") & np.isin(act, ["lunge", "one_step_forward_lunge"])
    e = {k: v[elite] for k, v in M.items()}
    src = f"MFAD elite (level 3) lunges, n={int(elite.sum())}, 5th-95th percentile, Kinect skeletons"
    rules = {
        "version": 1,
        "disclaimer": "Preliminary EDUCATIONAL criteria. These are NOT official foil rules or referee decisions. "
                      "Edit the numbers to match your coach's / instructor's reference.",
        "min_pose_coverage": config.GOOD_POSE_COVERAGE,
        "min_evaluable_fraction": 0.6,
        "rules": {
            "lunge": {"source": src, "criteria": [
                {"id": "lead_knee", "label": "Front knee flexion", "metric": "lead_knee_min", "unit": "deg",
                 "min": round(pct(e["lead_knee_min"], 5), 1), "max": round(pct(e["lead_knee_min"], 95), 1),
                 "low_msg": "Front knee is bent too much (very deep lunge).",
                 "high_msg": "Front knee is not bent enough - sink into the lunge more."},
                {"id": "rear_knee", "label": "Rear leg extension", "metric": "rear_knee_max", "unit": "deg",
                 "min": round(pct(e["rear_knee_max"], 5), 1), "max": None,
                 "low_msg": "Rear leg is not fully extended during the lunge."},
                {"id": "arm", "label": "Weapon-arm extension", "metric": "wpn_elbow_max", "unit": "deg",
                 "min": round(pct(e["wpn_elbow_max"], 5), 1), "max": None,
                 "low_msg": "Weapon arm is not fully extended at the end of the lunge."},
                {"id": "reach", "label": "Foot separation (lunge length)", "metric": "ankle_sep_max", "unit": "torso lengths",
                 "min": round(pct(e["ankle_sep_max"], 5), 2), "max": None,
                 "low_msg": "Lunge length looks short compared with the reference."},
                {"id": "lean", "label": "Body alignment (torso lean)", "metric": "lean_max", "unit": "deg",
                 "min": None, "max": round(pct(e["lean_max"], 95), 1),
                 "high_msg": "Body alignment is unstable - torso leans too far."},
            ]},
            "advance": {"source": "UNVALIDATED starter values (no dataset used) - please adjust", "criteria": [
                {"id": "knees", "label": "Knees stay flexed", "metric": "lead_knee_min", "unit": "deg",
                 "min": None, "max": 165.0, "high_msg": "Stance is too upright - keep the knees bent while stepping."},
                {"id": "lean", "label": "Body alignment (torso lean)", "metric": "lean_max", "unit": "deg",
                 "min": None, "max": 20.0, "high_msg": "Body alignment is unstable - keep the torso upright."},
            ]},
            "retreat": {"source": "UNVALIDATED starter values (no dataset used) - please adjust", "criteria": [
                {"id": "knees", "label": "Knees stay flexed", "metric": "lead_knee_min", "unit": "deg",
                 "min": None, "max": 165.0, "high_msg": "Stance is too upright - keep the knees bent while stepping."},
                {"id": "lean", "label": "Body alignment (torso lean)", "metric": "lean_max", "unit": "deg",
                 "min": None, "max": 20.0, "high_msg": "Body alignment is unstable - keep the torso upright."},
            ]},
        },
    }
    with open(config.RULES_PATH, "w") as fh:
        json.dump(rules, fh, indent=2)
    print("wrote", config.RULES_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
