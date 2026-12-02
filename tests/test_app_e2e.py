"""End-to-end test of the website with Flask's test client (no browser needed).

    python -m tests.make_test_videos some_person_photo.jpg
    python -m tests.test_app_e2e
"""
import io, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import tempfile
config.DB_PATH = os.path.join(tempfile.mkdtemp(), "test.db")      # keep the real history clean
import app as fv

MEDIA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media")
client = fv.app.test_client()
ok = lambda cond, msg: print(("PASS " if cond else "FAIL ") + msg) or (cond or sys.exit(1))


def upload(name, facing="auto", fname=None, data=None):
    data = data if data is not None else open(os.path.join(MEDIA, name), "rb").read()
    return client.post("/analyze", data={"video": (io.BytesIO(data), fname or name), "facing": facing},
                       content_type="multipart/form-data")


def wait(aid, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/status/{aid}").get_json()
        if s["status"] in ("completed", "failed"):
            return s
        time.sleep(0.5)
    raise SystemExit("timeout")


def run(name, facing="auto"):
    r = upload(name, facing)
    ok(r.status_code == 302 and "/processing/" in r.headers["Location"], f"{name}: accepted and redirected to processing page")
    aid = int(r.headers["Location"].rsplit("/", 1)[1])
    ok(client.get(f"/processing/{aid}").status_code in (200, 302), f"{name}: processing page opens")
    return aid, wait(aid)


# ---- pages
for p in ("/", "/upload", "/history", "/about", "/rules"):
    ok(client.get(p).status_code == 200, f"GET {p}")
ok(client.get("/results/9999").status_code == 404, "unknown result id -> friendly 404")

# ---- input validation
r = client.post("/analyze", data={}, content_type="multipart/form-data")
ok(r.status_code == 302, "no file -> redirected back with message")
r = upload("empty.mp4"); ok(r.status_code == 302 and "/upload" in r.headers["Location"], "empty upload rejected")
r = upload("notes.txt"); ok(r.status_code == 302 and "/upload" in r.headers["Location"], "wrong extension rejected")
ok("Unsupported file type" in client.get("/upload").get_data(as_text=True), "validation message shown")

# ---- failures must be reported, not crash
aid, s = run("corrupted.mp4");  ok(s["status"] == "failed" and s["error"], f"corrupted video -> failed with message: {s['error'][:70]}")
aid, s = run("too_short.mp4");  ok(s["status"] == "failed", f"too-short video -> {s['error'][:70]}")
aid, s = run("no_athlete.mp4"); ok(s["status"] == "failed" and "not clearly visible" in s["error"], f"no athlete -> {s['error'][:70]}")
ok("Analysis failed" in client.get(f"/results/{aid}").get_data(as_text=True), "failed analysis shows an error page, site still alive")

# ---- full successful run
aid, s = run("slide_right.mp4", facing="right")
ok(s["status"] == "completed", "slide video analysed to completion: " + str(s.get("error")))
page = client.get(f"/results/{aid}")
ok(page.status_code == 200 and "Performance details" in page.get_data(as_text=True), "results page renders")
res = json.loads(fv.db.get(aid)["result_json"])
print("   movement:", res["movement"]["primary"], "| category:", res["category"]["label"], "| performance:", res["performance"]["result"],
      "| coverage:", res["pose"]["coverage"], "| reaction:", res["reaction"]["status"])
ok(any(sg["movement"] == "Advance" for sg in res["movement"]["segments"]), "rightward travel with facing=right -> Advance detected")
ok(res["reaction"]["status"] in ("unavailable", "auto"), "reaction time is auto/unavailable, never invented")
ok(len(res["keyframes"]) > 0 and client.get(f"/media/frame/{aid}/{res['keyframes'][0]['file']}").status_code == 200, "annotated key frames saved and served")
ok(client.get(f"/media/video/{aid}").status_code in (200, 206), "uploaded video is served")

# ---- facing flipped -> opposite label
aid2, s2 = run("slide_right.mp4", facing="left")
res2 = json.loads(fv.db.get(aid2)["result_json"])
ok(any(sg["movement"] == "Retreat" for sg in res2["movement"]["segments"]), "same video with facing=left -> Retreat")
ok(res2["category"]["label"] == "Uncertain", "retreat without opponent trigger -> category Uncertain (not guessed)")

# ---- manual reaction time
r = client.post(f"/api/reaction/{aid2}", json={"trigger_s": 0.5, "response_s": 1.05}).get_json()
ok(r["reaction"]["status"] == "manual" and r["reaction"]["ms"] == 550, "manual reaction time = 550 ms")
ok(r["category"]["label"] == "Defensive", "retreat after marked trigger -> Defensive")
r = client.post(f"/api/reaction/{aid2}", json={"trigger_s": 1.0, "response_s": 1.01}).get_json()
ok(r["reaction"]["status"] == "unavailable", "implausible 10 ms -> unavailable")
ok(client.post(f"/api/reaction/{aid2}", json={}).status_code == 400, "missing marks -> 400")
client.post(f"/api/reaction/{aid2}", json={"trigger_s": 0.5, "response_s": 1.05})

# ---- history
h = client.get("/history").get_data(as_text=True)
ok("slide_right.mp4" in h and "550 ms" in h, "history lists analyses with reaction time")
ok(client.get(f"/results/{aid2}").status_code == 200, "previous result can be reopened from history")

# ---- missing model must not crash
from services import movement_classifier as mc
saved = dict(mc._MODEL); mc._MODEL.update(loaded=True, bundle=None, gate=None)
aid3, s3 = run("slide_right.mp4", facing="right")
ok(s3["status"] == "completed", "analysis still completes with the model and gate files missing")
mc._MODEL.update(saved)

# ---- rules editor validation
r = client.post("/rules", data={"rules_json": "{bad json"}, follow_redirects=True)
ok("NOT saved" in r.get_data(as_text=True), "invalid rules JSON rejected")
print("\nALL END-TO-END CHECKS PASSED")
