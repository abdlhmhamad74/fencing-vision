"""Step 1 - convert MFAD skeleton files into a feature table.

    python -m training.prepare_data

Output (datasets/processed/):
    mfad_features.npz  X, y, subject, level, names, metrics
    mfad_labels.csv    one row per sequence (for inspection in Excel)
"""
import csv, glob, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from services import feature_extractor as fx

MFAD_FPS = 100          # README: depth camera sampled at 100 fps (not verified per file)
MIN_FRAMES = 15         # shorter sequences cannot hold a movement curve -> skipped (and reported)
ACTIONS = {"a1": "lunge", "a2": "one_step_forward_lunge", "a3": "fleche"}
LEVELS = {"1": "amateur", "2": "subelite", "3": "elite"}


def main():
    files = sorted(glob.glob(os.path.join(config.MFAD_DIR, "skeleton", "*.npy")))
    if not files:
        print("MFAD not found. Run:  python datasets/download_mfad.py")
        return 1
    X, y, subj, lvl, rows, metrics, skipped = [], [], [], [], [], [], []
    for f in files:
        stem = os.path.basename(f)[:-4]
        level, person, act, rep = stem.split("_")
        sk = np.load(f)
        if sk.ndim != 3 or sk.shape[1] != 18 or sk.shape[0] < MIN_FRAMES:
            skipped.append(stem)
            continue
        series = fx.compute_series(fx.from_coco18(sk), MFAD_FPS)
        srt = fx.sort_limbs(series)
        X.append(fx.ml_features(srt))
        y.append(ACTIONS[act]); subj.append(person); lvl.append(LEVELS[level])
        m = fx.window_metrics(srt); metrics.append(m)
        rows.append([stem, person, LEVELS[level], ACTIONS[act], sk.shape[0]] + [round(m[k], 3) for k in m])
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    mkeys = list(metrics[0].keys())
    np.savez(os.path.join(config.PROCESSED_DIR, "mfad_features.npz"),
             X=np.array(X), y=np.array(y), subject=np.array(subj), level=np.array(lvl),
             names=np.array(fx.feature_names()),
             metrics=np.array([[m[k] for k in mkeys] for m in metrics]), metric_names=np.array(mkeys))
    with open(os.path.join(config.PROCESSED_DIR, "mfad_labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "subject", "level", "action", "frames"] + mkeys); w.writerows(rows)
    print(f"Prepared {len(X)} sequences, {len(set(subj))} subjects, skipped {len(skipped)} (too short): {skipped}")
    print("Class counts:", {c: y.count(c) for c in sorted(set(y))})
    return 0


if __name__ == "__main__":
    sys.exit(main())
