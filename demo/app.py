"""
Flask server for the live face-recognition demo.

Run:  facenv\Scripts\python.exe demo\app.py
Open: http://localhost:5000

Every visitor gets their OWN in-memory gallery, keyed by a session cookie.
The server writes nothing to disk -- the generated .pkl belongs to the user's
device (IndexedDB, plus an explicit file download). Two people using the site
at once can never see each other's faces.
"""

import base64
import os
import secrets
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

from flask import Flask, g, jsonify, make_response, request, send_from_directory

# ``python demo/app.py`` puts demo/ on sys.path, not always the repository
# root.  Add the root before importing the persistent management package.
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pipeline as P
from management import (
    AttendanceManager,
    AttendanceRepository,
    CalibrationService,
    CollegeRegistry,
    EnrollmentService,
    HierarchyService,
    StudentService,
    SecurityService,
    create_auth_blueprint,
    create_attendance_blueprint,
    create_management_blueprint,
)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB

# Persistent administration data is deliberately separate from the temporary
# browser-session gallery.  Attendance only reads one selected division's
# READY embeddings; it never falls back to the global demo gallery or pickle.
_data_root = Path(os.environ.get("RAR_DATA_ROOT", _project_root / "data"))
college_registry = CollegeRegistry(_data_root)
hierarchy_service = HierarchyService(college_registry.database, college_registry.paths)
student_service = StudentService(college_registry.database, college_registry.paths, hierarchy_service)
enrollment_service = EnrollmentService(
    college_registry.database, college_registry.paths, student_service, P
)
calibration_service = CalibrationService(college_registry.database)
attendance_repository = AttendanceRepository(college_registry.database)
attendance_manager = AttendanceManager(attendance_repository, calibration_service, P)
security_service = SecurityService(college_registry.database)
security_service.install(app)
app.register_blueprint(create_auth_blueprint(security_service, hierarchy_service))
app.register_blueprint(
    create_management_blueprint(
        college_registry,
        hierarchy_service,
        student_service,
        enrollment_service,
        calibration_service,
        security_service,
    )
)

SESSION_TTL = 4 * 3600
SESSIONS = {}
_SESS_LOCK = threading.Lock()

_status = {"ready": False, "error": None, "seconds": None}

app.register_blueprint(
    create_attendance_blueprint(
        hierarchy_service,
        attendance_manager,
        attendance_repository,
        is_model_ready=lambda: _status["ready"],
        security=security_service,
    )
)


def _warm():
    t0 = time.time()
    try:
        P.warmup()
        _status["ready"] = True
    except Exception as exc:
        _status["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        _status["seconds"] = round(time.time() - t0, 1)
        print(f"[warmup] ready={_status['ready']} in {_status['seconds']}s")


threading.Thread(target=_warm, daemon=True).start()


# --------------------------------------------------------------------------
# per-visitor session
# --------------------------------------------------------------------------
@app.before_request
def _attach_session():
    # Persistent management is deliberately not part of the temporary demo
    # gallery, so an administrator request must not create a browser session.
    if (
        not request.path.startswith("/api/")
        or request.path.startswith("/api/admin/")
        or request.path.startswith("/api/attendance/")
    ):
        return
    sid = request.cookies.get("sid")
    now = time.time()
    with _SESS_LOCK:
        for dead in [s for s, v in SESSIONS.items() if now - v["touched"] > SESSION_TTL]:
            SESSIONS.pop(dead, None)
        if not sid or sid not in SESSIONS:
            sid = secrets.token_urlsafe(18)
            SESSIONS[sid] = {"gallery": P.Gallery(), "dismissed": set(), "touched": now}
            g.new_sid = sid
        SESSIONS[sid]["touched"] = now
        g.sid = sid
        g.gallery = SESSIONS[sid]["gallery"]
        # pairs the user confirmed are DIFFERENT people: frozenset({a, b})
        g.dismissed = SESSIONS[sid]["dismissed"]


@app.after_request
def _issue_cookie(resp):
    sid = getattr(g, "new_sid", None)
    if sid:
        resp.set_cookie("sid", sid, httponly=True, samesite="Lax", max_age=SESSION_TTL)
    return resp


def _replace_gallery(gal, dismissed=None):
    dismissed = dismissed if dismissed is not None else set()
    with _SESS_LOCK:
        SESSIONS[g.sid]["gallery"] = gal
        SESSIONS[g.sid]["dismissed"] = dismissed
    g.gallery = gal
    g.dismissed = dismissed


def _forget_dismissals(person_id):
    for pair in [p for p in g.dismissed if person_id in p]:
        g.dismissed.discard(pair)


def _session_payload():
    return {
        "people": g.gallery.summary(),
        "total_embeddings": sum(len(v) for v in g.gallery.data.values()),
        "duplicates": P.find_duplicates(g.gallery.data, g.dismissed),
    }


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/attendance")
def attendance_page():
    """Small operational page for class selection, start/stop, and metrics."""
    return send_from_directory(app.static_folder, "attendance.html")


@app.get("/api/status")
def status():
    return jsonify({**_status, "people": len(g.gallery.data)})


@app.get("/api/session")
def session_info():
    return jsonify(_session_payload())


@app.post("/api/session/reset")
def session_reset():
    _replace_gallery(P.Gallery())
    return jsonify({"ok": True})


@app.post("/api/enroll")
def enroll():
    """Crop + embed one or more images and file them under person_id.

    Camera shots and uploaded photos both arrive here, so both go through the
    identical pipeline. Reports per-image success so a bad frame is visible.
    """
    body = request.get_json(force=True, silent=True) or {}
    person_id = (body.get("person_id") or "").strip()
    images = body.get("images") or []

    if not person_id:
        return jsonify({"error": "a name is required"}), 400
    if not images:
        return jsonify({"error": "no images supplied"}), 400
    if not _status["ready"]:
        return jsonify({"error": "models still loading"}), 503

    results = []
    added = 0
    for idx, data_url in enumerate(images):
        try:
            bgr = P.decode_data_url(data_url)
            faces = P.extract_faces(bgr)
            if not faces:
                results.append({"index": idx, "ok": False, "reason": "no face detected"})
                continue
            if len(faces) > 1:
                # enrollment must be unambiguous: one face per reference image
                results.append({
                    "index": idx, "ok": False,
                    "reason": f"{len(faces)} faces in frame - register one at a time",
                })
                continue

            face = faces[0]
            g.gallery.add(person_id, P.embed(face["crop_bgr"]))
            added += 1
            results.append({
                "index": idx,
                "ok": True,
                "confidence": round(face["confidence"], 4),
                "crop": P.encode_jpeg_data_url(face["crop_bgr"], quality=75),
            })
        except Exception as exc:
            results.append({"index": idx, "ok": False, "reason": str(exc)})

    return jsonify({
        "person_id": person_id,
        "added": added,
        "total": len(g.gallery.data.get(person_id, [])),
        "cohesion": P.cohesion(g.gallery.data.get(person_id, [])),
        "results": results,
    })


@app.post("/api/recognize")
def recognize():
    """Score one frame against this session's gallery.

    Returns the FULL ranked list per face, not just the winner, so the client
    can recompute accept/reject at any threshold without re-running the model.
    """
    body = request.get_json(force=True, silent=True) or {}
    data_url = body.get("image")

    if not data_url:
        return jsonify({"error": "image is required"}), 400
    if not _status["ready"]:
        return jsonify({"error": "models still loading"}), 503
    if not g.gallery.data:
        return jsonify({"error": "nobody registered yet"}), 400

    t0 = time.time()
    try:
        bgr = P.decode_data_url(data_url)
        h, w = bgr.shape[:2]
        faces = P.extract_faces(bgr)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    out = []
    for face in faces:
        ranked = g.gallery.rank(P.embed(face["crop_bgr"]))
        top = ranked[0] if ranked else None
        runner = ranked[1] if len(ranked) > 1 else None
        out.append({
            "box": face["box"],
            "confidence": round(face["confidence"], 4),
            "crop": P.encode_jpeg_data_url(face["crop_bgr"], quality=70),
            "ranked": [{"id": r["id"], "score": round(r["score"], 4)} for r in ranked],
            "top": {"id": top["id"], "score": round(top["score"], 4)} if top else None,
            # gap to the next DIFFERENT identity - the real confidence signal
            "margin": round(top["score"] - runner["score"], 4) if runner else None,
        })

    return jsonify({
        "faces": out,
        "frame": {"width": w, "height": h},
        "elapsed_ms": int((time.time() - t0) * 1000),
    })


# path: converter so a name containing "/" still routes
@app.delete("/api/person/<path:person_id>")
def delete_person(person_id):
    ok = g.gallery.remove(person_id)
    _forget_dismissals(person_id)
    return jsonify({"ok": ok})


# --------------------------------------------------------------------------
# duplicate identities -- one face registered under two names
# --------------------------------------------------------------------------
@app.post("/api/person/merge")
def merge_people():
    """'Same person': file source's embeddings under target, drop source."""
    body = request.get_json(force=True, silent=True) or {}
    source = (body.get("source") or "").strip()
    target = (body.get("target") or "").strip()
    try:
        g.gallery.merge(source, target)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    _forget_dismissals(source)
    return jsonify({"ok": True, **_session_payload()})


@app.post("/api/duplicates/dismiss")
def dismiss_duplicate():
    """'Different people': stop flagging this pair (lookalikes, twins)."""
    body = request.get_json(force=True, silent=True) or {}
    a = (body.get("a") or "").strip()
    b = (body.get("b") or "").strip()
    if not a or not b or a == b or a not in g.gallery.data or b not in g.gallery.data:
        return jsonify({"error": "pick two different registered people"}), 400
    g.dismissed.add(frozenset((a, b)))
    return jsonify({"ok": True, **_session_payload()})


# --------------------------------------------------------------------------
# export / import  (the user's device owns the file, not us)
# --------------------------------------------------------------------------
@app.get("/api/session/export.pkl")
def export_pkl():
    # Raw biometric vectors must never cross a public HTTP boundary.  Use the
    # authenticated database backup process for disaster recovery instead.
    return jsonify({"error": "raw embedding export is disabled in secure deployment"}), 410


@app.get("/api/session/export.json")
def export_json():
    return jsonify({"error": "raw embedding export is disabled in secure deployment"}), 410


@app.post("/api/session/import")
def import_gallery():
    """Rehydrate a session from a previous one.

    'json' is the trusted-by-construction path used by IndexedDB restore.
    'pkl_b64' accepts a real .pkl but goes through a restricted unpickler --
    plain pickle.load() on an uploaded file is remote code execution.
    """
    body = request.get_json(force=True, silent=True) or {}
    try:
        if body.get("json") is not None:
            gal = P.Gallery.from_json(body["json"])
        elif body.get("pkl_b64"):
            gal = P.Gallery.from_pickle_bytes(base64.b64decode(body["pkl_b64"]))
        else:
            return jsonify({"error": "send either 'json' or 'pkl_b64'"}), 400
    except Exception as exc:
        return jsonify({"error": f"could not load: {exc}"}), 400

    dismissed = set()
    for pair in body.get("dismissed") or []:
        if (isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(isinstance(x, str) and x in gal.data for x in pair)
                and pair[0] != pair[1]):
            dismissed.add(frozenset(pair))

    _replace_gallery(gal, dismissed)
    return jsonify({"ok": True, **_session_payload()})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    url = f"http://localhost:{port}"
    print(f"\n  Face recognition demo -> {url}\n")
    print("  Models load in the background; the page says when they are ready.\n")
    if "--open" in sys.argv:
        # the start scripts pass --open; give the server a moment to bind first
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
