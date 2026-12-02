"""Fencing Vision - Flask web application.

Run:  python app.py      then open  http://127.0.0.1:5000
"""
import json, os, threading, uuid
from concurrent.futures import ThreadPoolExecutor

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

import config
from database import database as db
from services import movement_classifier as mc
from services import performance_evaluator as pe
from services import video_processor as vp

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

for d in (config.UPLOAD_DIR, config.FRAMES_DIR, config.MODEL_DIR):
    os.makedirs(d, exist_ok=True)
db.init_db()
db.mark_stale_as_failed()
_executor = ThreadPoolExecutor(max_workers=1)      # one video at a time: MediaPipe is CPU heavy
_last_pct = {}


# ------------------------------------------------------------------ background job
def _run_job(aid, path, options):
    def progress(stage, pct):
        if _last_pct.get(aid) != (stage, pct // 2):          # limit DB writes
            _last_pct[aid] = (stage, pct // 2)
            db.update(aid, status="processing", stage=stage, progress=int(pct))
    try:
        db.update(aid, status="processing", stage=vp.STAGES[0], progress=1)
        result = vp.analyze(aid, path, options, progress)
        if not result.get("ok"):
            db.update(aid, status="failed", error_message=result.get("error", "Unknown error"), progress=100)
            return
        _store_result(aid, result, status="completed")
    except Exception as exc:                                  # never leave a row stuck in 'processing'
        db.update(aid, status="failed", error_message=f"Unexpected error: {exc}")
    finally:
        _last_pct.pop(aid, None)


def _store_result(aid, result, status=None):
    rx = result["reaction"]
    fields = dict(movement_category=result["category"]["label"], detected_movement=result["movement"]["primary"],
                  performance_result=result["performance"]["result"], reaction_time_ms=rx.get("ms"),
                  reaction_time_source=rx["status"], result_json=json.dumps(result))
    if status:
        fields.update(status=status, stage="Done", progress=100, error_message=None)
    db.update(aid, **fields)


# ------------------------------------------------------------------ pages
@app.route("/")
def home():
    return render_template("home.html", stages=vp.STAGES)


@app.route("/upload")
def upload():
    return render_template("upload.html", exts=sorted(config.ALLOWED_EXTENSIONS), max_mb=config.MAX_UPLOAD_MB,
                           max_s=config.MAX_VIDEO_SECONDS)


@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("video")
    if f is None or not f.filename:
        flash("Please choose a video file first.", "error")
        return redirect(url_for("upload"))
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        flash(f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}.", "error")
        return redirect(url_for("upload"))
    stored = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(config.UPLOAD_DIR, stored)
    f.save(path)
    if os.path.getsize(path) == 0:
        os.remove(path)
        flash("The uploaded file is empty (0 bytes).", "error")
        return redirect(url_for("upload"))
    facing = request.form.get("facing", "auto")
    options = {"facing": facing if facing in ("auto", "left", "right") else "auto"}
    aid = db.create_analysis(secure_filename(f.filename) or "video" + ext, stored, options)
    _executor.submit(_run_job, aid, path, options)
    return redirect(url_for("processing", aid=aid))


@app.route("/processing/<int:aid>")
def processing(aid):
    row = db.get(aid) or abort(404)
    if row["status"] == "completed":
        return redirect(url_for("results", aid=aid))
    return render_template("processing.html", aid=aid, stages=vp.STAGES, filename=row["original_filename"])


@app.route("/api/status/<int:aid>")
def api_status(aid):
    row = db.get(aid)
    if not row:
        return jsonify({"error": "not found"}), 404
    return jsonify({"status": row["status"], "stage": row["stage"], "progress": row["progress"], "error": row["error_message"]})


@app.route("/results/<int:aid>")
def results(aid):
    row = db.get(aid) or abort(404)
    if row["status"] in ("queued", "processing"):
        return redirect(url_for("processing", aid=aid))
    if row["status"] == "failed" or not row["result_json"]:
        return render_template("error.html", title="Analysis failed", message=row["error_message"] or "The analysis did not finish.",
                               back=url_for("upload"), back_text="Try another video"), 200
    return render_template("results.html", row=row, r=json.loads(row["result_json"]))


@app.route("/api/reaction/<int:aid>", methods=["POST"])
def api_reaction(aid):
    row = db.get(aid)
    if not row or not row["result_json"]:
        return jsonify({"error": "analysis not found"}), 404
    data = request.get_json(silent=True) or {}
    try:
        trig, resp = float(data["trigger_s"]), float(data["response_s"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Both a trigger time and a response time are required."}), 400
    result = vp.apply_manual_reaction(json.loads(row["result_json"]), trig, resp)
    _store_result(aid, result)
    return jsonify({"reaction": result["reaction"], "category": result["category"]})


@app.route("/history")
def history():
    return render_template("history.html", rows=db.list_all())


@app.route("/history/<int:aid>/delete", methods=["POST"])
def delete(aid):
    stored = db.delete(aid)
    if stored:
        try:
            os.remove(os.path.join(config.UPLOAD_DIR, stored))
        except OSError:
            pass
    flash("Analysis deleted.", "info")
    return redirect(url_for("history"))


@app.route("/media/video/<int:aid>")
def media_video(aid):
    row = db.get(aid) or abort(404)
    return send_from_directory(config.UPLOAD_DIR, row["stored_filename"], conditional=True)


@app.route("/media/frame/<int:aid>/<name>")
def media_frame(aid, name):
    return send_from_directory(os.path.join(config.FRAMES_DIR, str(aid)), secure_filename(name))


@app.route("/media/model/<name>")
def media_model(name):
    if name not in ("confusion_matrix.png",):
        abort(404)
    return send_from_directory(config.MODEL_DIR, name)


@app.route("/rules", methods=["GET", "POST"])
def rules():
    text = None
    if request.method == "POST":
        text = request.form.get("rules_json", "")
        try:
            data = json.loads(text)
            pe.validate_rules(data)
            with open(config.RULES_PATH, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            flash("Reference rules saved. New analyses will use them.", "info")
            return redirect(url_for("rules"))
        except (ValueError, json.JSONDecodeError) as exc:
            flash(f"Rules were NOT saved: {exc}", "error")
    if text is None:
        try:
            with open(config.RULES_PATH, encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            text = "{}"
            flash("reference_rules.json is missing. Run: python -m training.derive_reference_rules", "error")
    return render_template("rules.html", rules_text=text)


@app.route("/about")
def about():
    metrics = None
    try:
        with open(os.path.join(config.MODEL_DIR, "metrics.json")) as fh:
            metrics = json.load(fh)
    except Exception:
        pass
    gate = None
    try:
        with open(config.GATE_PATH) as fh:
            gate = json.load(fh)
    except Exception:
        pass
    return render_template("about.html", metrics=metrics, gate=gate, status=mc.model_status())


# ------------------------------------------------------------------ errors
@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", title="Page not found", message="That page or analysis does not exist.",
                           back=url_for("home"), back_text="Go home"), 404


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return render_template("error.html", title="File too large", message=f"The limit is {config.MAX_UPLOAD_MB} MB. Please trim or compress the video.",
                           back=url_for("upload"), back_text="Back to upload"), 413


@app.errorhandler(500)
def server_error(_):
    return render_template("error.html", title="Something went wrong", message="An unexpected error happened. The rest of the site still works.",
                           back=url_for("home"), back_text="Go home"), 500


@app.template_filter("pct")
def pct(v):
    return f"{v * 100:.0f}%"


if __name__ == "__main__":
    # threaded server so the page can poll progress while a video is being processed
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
