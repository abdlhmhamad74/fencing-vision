"""Replay REAL MFAD skeleton sequences through the movement-analysis core.

Purpose: check the segmentation + attack gate + classifier + performance evaluator on real motion
(without needing a video). A virtual SIDE camera is simulated: MFAD depth axis (z) -> horizontal
image axis. This is a software test, NOT an accuracy claim for real videos.

    python -m tests.test_core_replay
"""
import glob, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from services import feature_extractor as fx
from services import movement_classifier as mc
from services import performance_evaluator as pe

FPS = 100


def replay(sk, pad_s=1.0, facing=1):
    c = fx.from_coco18(sk) / 1000.0                       # metres
    n = int(pad_s * FPS)
    c = np.concatenate([np.repeat(c[:1], n, 0), c, np.repeat(c[-1:], n, 0)])
    hip = (c[:, fx.J["r_hip"]] + c[:, fx.J["l_hip"]]) / 2
    torso = np.linalg.norm(c[:, fx.J["neck"]] - hip, axis=1).mean()
    center_x = (-hip[:, 2]) / torso                       # forward (z decreasing) -> +x
    return c, center_x


def main():
    files = sorted(glob.glob(os.path.join(config.MFAD_DIR, "skeleton", "*.npy")))
    rng = np.random.RandomState(0)
    sample = rng.choice(files, size=min(240, len(files)), replace=False)
    mv, types, perf = collections.Counter(), collections.Counter(), collections.Counter()
    for f in sample:
        sk = np.load(f)
        if sk.shape[0] < 15:
            continue
        c, cx = replay(sk)
        segs, *_ = mc.analyse_segments(c, FPS, cx, facing=1)
        prim = mc.primary_segment(segs)
        mv[prim["movement"] if prim else "none"] += 1
        if prim and prim.get("attack_type"):
            types[prim["attack_type"]["name"]] += 1
        perf[pe.evaluate(prim, 1.0)["result"]] += 1
    print("primary movement over", sum(mv.values()), "real MFAD attack sequences:", dict(mv))
    print("attack types:", dict(types)); print("performance:", dict(perf))

    # logic check with a constant-pose skeleton that only translates (no attack): advance vs retreat
    sk = np.load(files[0]); c0 = fx.from_coco18(sk)[:1] / 1000.0
    T = 200
    for name, sign in (("advance", +1), ("retreat", -1)):
        c = np.repeat(c0, T, 0)
        cx = np.concatenate([np.zeros(50), np.linspace(0, sign * 1.2, 80), np.full(70, sign * 1.2)])
        segs, *_ = mc.analyse_segments(c, FPS, cx, facing=1)
        got = [s["movement"] for s in segs]
        print(f"translation test ({name}):", got)
        assert got == [name.capitalize()], got
    # facing flipped: the same motion with facing=-1 must give the opposite label
    segs, *_ = mc.analyse_segments(np.repeat(c0, T, 0), FPS, np.concatenate([np.zeros(50), np.linspace(0, 1.2, 80), np.full(70, 1.2)]), facing=-1)
    assert [s["movement"] for s in segs] == ["Retreat"], segs
    print("OK: direction logic respects facing")
    label, why = mc.tactical_label([{"movement": "Advance", "start_s": 1, "end_s": 2}])
    assert label == "Uncertain"
    label, _ = mc.tactical_label([{"movement": "Retreat", "start_s": 3, "end_s": 4}], trigger_s=2.5)
    assert label == "Defensive"
    label, _ = mc.tactical_label([{"movement": "Retreat", "start_s": 3, "end_s": 4}], trigger_s=None)
    assert label == "Uncertain"
    print("OK: advance alone / retreat without trigger -> Uncertain; retreat after trigger -> Defensive")


if __name__ == "__main__":
    main()
