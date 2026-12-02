"""Step 4 - re-evaluate the saved evaluation model on the held-out TEST fencers.

    python -m training.evaluate_model

Uses models/attack_type_model_eval.joblib (trained WITHOUT the test fencers) so the numbers
are honest. The deployed model (attack_type_model.joblib) is refit on all fencers and must
not be scored on MFAD because it has seen every fencer.
"""
import os, sys
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def main():
    p = os.path.join(config.MODEL_DIR, "attack_type_model_eval.joblib")
    if not os.path.exists(p):
        print("Run  python -m training.train_model  first."); return 1
    bundle = joblib.load(p)
    d = np.load(os.path.join(config.PROCESSED_DIR, "mfad_features.npz"), allow_pickle=True)
    mask = np.isin(d["subject"], bundle["test_subjects"])
    pred = bundle["model"].predict(d["X"][mask])
    labels = sorted(set(d["y"]))
    print("Test fencers:", bundle["test_subjects"], "| samples:", int(mask.sum()))
    print(classification_report(d["y"][mask], pred, labels=labels, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred), labels =", labels)
    print(confusion_matrix(d["y"][mask], pred, labels=labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
