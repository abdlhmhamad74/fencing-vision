"""Step 2 - train and evaluate the attack-type classifier on MFAD (subject-wise split).

    python -m training.train_model

What it does
  * splits by FENCER (subject), never by frame or by sample, so the test score measures
    generalisation to fencers the model has never seen (16 train / 5 validation / 6 test fencers)
  * compares a majority-class baseline, Logistic Regression and Random Forest on the validation
    fencers, picks the best macro-F1, then evaluates ONCE on the test fencers
  * also reports 5-fold leave-fencers-out cross-validation (more stable than one small split)
  * saves the model, metrics.json, classification report and confusion matrix image
"""
import json, os, sys, time
import numpy as np
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

SEED = 42
N_VAL, N_TEST = 5, 6


def split_subjects(subjects):
    uniq = sorted(set(subjects), key=lambda s: int(s[1:]))
    rng = np.random.RandomState(SEED)
    order = list(rng.permutation(uniq))
    return order[:N_TEST], order[N_TEST:N_TEST + N_VAL], order[N_TEST + N_VAL:]


def candidates():
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    }


def scores(y_true, y_pred, labels):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p, "recall_macro": r, "f1_macro": f}


def save_confusion(cm, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    short = [l.replace("one_step_forward_lunge", "OSF lunge") for l in labels]
    ax.set_xticklabels(short, rotation=20); ax.set_yticklabels(short)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    path = os.path.join(config.PROCESSED_DIR, "mfad_features.npz")
    if not os.path.exists(path):
        print("Run  python -m training.prepare_data  first."); return 1
    d = np.load(path, allow_pickle=True)
    X, y, subj = d["X"], d["y"], d["subject"]
    labels = sorted(set(y))
    test_s, val_s, train_s = split_subjects(subj)
    m_tr, m_va, m_te = (np.isin(subj, s) for s in (train_s, val_s, test_s))
    assert not (set(train_s) & set(test_s)) and not (set(train_s) & set(val_s)) and not (set(val_s) & set(test_s))
    print(f"Fencers  train={len(train_s)} val={len(val_s)} test={len(test_s)} | samples {m_tr.sum()}/{m_va.sum()}/{m_te.sum()}")

    results, fitted = {}, {}
    for name, model in candidates().items():
        model.fit(X[m_tr], y[m_tr]); fitted[name] = model
        results[name] = scores(y[m_va], model.predict(X[m_va]), labels)
        print(f"  validation {name:20s} acc={results[name]['accuracy']:.3f} macroF1={results[name]['f1_macro']:.3f}")
    best = max((n for n in results if n != "majority_baseline"), key=lambda n: results[n]["f1_macro"])
    print("Selected:", best)

    # Final model = refit on train+validation fencers; test fencers stay untouched until now.
    final = candidates()[best]
    final.fit(X[m_tr | m_va], y[m_tr | m_va])
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump({"model": final, "test_subjects": test_s}, os.path.join(config.MODEL_DIR, "attack_type_model_eval.joblib"))  # never saw the test fencers
    pred = final.predict(X[m_te])
    test = scores(y[m_te], pred, labels)
    base = candidates()["majority_baseline"].fit(X[m_tr | m_va], y[m_tr | m_va])
    test_base = scores(y[m_te], base.predict(X[m_te]), labels)
    cm = confusion_matrix(y[m_te], pred, labels=labels)
    report = classification_report(y[m_te], pred, labels=labels, zero_division=0)
    print("\nTEST (unseen fencers)  acc=%.3f  macroF1=%.3f  | baseline acc=%.3f\n%s" % (test["accuracy"], test["f1_macro"], test_base["accuracy"], report))

    cv = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=subj):
        mdl = candidates()[best].fit(X[tr], y[tr])
        cv.append(f1_score(y[te], mdl.predict(X[te]), average="macro"))
    print("5-fold leave-fencers-out macro-F1: %.3f +/- %.3f" % (np.mean(cv), np.std(cv)))

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    final_all = candidates()[best].fit(X, y)   # deployed model uses every fencer
    bundle = {"model": final_all, "labels": labels, "feature_names": list(d["names"]), "model_name": best,
              "trained_on": "MFAD skeleton sequences (Kinect, lunge / one-step-forward lunge / fleche)",
              "n_train": int(len(y)), "test_split_subjects": test_s}
    joblib.dump(bundle, config.MODEL_PATH)
    out = {"selected_model": best, "split": {"train_fencers": train_s, "val_fencers": val_s, "test_fencers": test_s},
           "validation": results, "test": test, "test_majority_baseline": test_base,
           "cv_macro_f1_mean": float(np.mean(cv)), "cv_macro_f1_std": float(np.std(cv)),
           "confusion_matrix": {"labels": labels, "matrix": cm.tolist()}, "created": time.strftime("%Y-%m-%d %H:%M")}
    with open(os.path.join(config.MODEL_DIR, "metrics.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    with open(os.path.join(config.MODEL_DIR, "classification_report.txt"), "w") as fh:
        fh.write(report)
    save_confusion(cm, labels, os.path.join(config.MODEL_DIR, "confusion_matrix.png"), f"{best} - unseen fencers")
    print("Saved model + metrics to", config.MODEL_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
