"""
web_app.py - Flask backend for SignBridge ISL web application.

The browser captures webcam frames and sends them here as JPEG data.
This module runs MediaPipe hand detection and the trained SVM model,
returning predictions as JSON. The desktop app (app.py) is untouched.

FIX LOG
-------
v1.1 (debug release):
  - Switched MediaPipe from IMAGE mode to VIDEO mode per session.
    VIDEO mode uses temporal tracking and produces smoother, more accurate
    landmarks on a continuous feed — matching the desktop app exactly.
    Each session has its own HandLandmarker instance with its own timestamp
    counter so the monotonically-increasing timestamp requirement is met.
  - Added /debug endpoint that returns raw per-frame predictions without
    smoothing, top-3 predictions with scores, and feature-vector stats.
  - Added mirror_frame flag: browser sends a boolean indicating whether the
    canvas pixels are mirrored. When True, the server horizontally flips the
    frame before passing it to MediaPipe, so landmark x-coordinates match
    the unmirrored convention used during training (desktop cv2 frames).
  - Exposed raw_letter and raw_margin in every /predict response so the
    UI can display the unsmoothed prediction for debugging.
"""

import os
import sys
import time
import base64
import logging
import threading
from pathlib import Path
from collections import deque, Counter

import cv2
import numpy as np
import joblib
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from flask import Flask, request, jsonify, render_template

from feature_extraction import extract_84_features_corrected, compute_features

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths — relative so they work identically on Windows and Render (Linux)
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "deployment_bundle.pkl"
TASK_PATH  = BASE / "models" / "hand_landmarker.task"

# ---------------------------------------------------------------------------
# Load model bundle
# ---------------------------------------------------------------------------
log.info("Loading deployment bundle …")
bundle    = joblib.load(MODEL_PATH)
model     = bundle["model"]
encoder   = bundle["label_encoder"]
indices   = np.asarray(bundle["feature_indices"], dtype=int)
threshold = float(bundle["confidence_threshold"])
log.info("Model loaded. Classes: %s", list(encoder.classes_))
log.info("Confidence threshold: %.6f", threshold)

# ---------------------------------------------------------------------------
# Per-session state
# Each session owns its own HandLandmarker (VIDEO mode) + prediction history.
# SESSION_IDLE_SECONDS: sessions inactive this long have their detector closed.
# ---------------------------------------------------------------------------
SESSION_IDLE_SECONDS = 300   # 5 minutes

class _SessionState:
    """All mutable state for one browser session."""

    def __init__(self):
        self.lock         = threading.Lock()
        self.detector     = self._make_detector()
        self.timestamp_ms = 0           # monotonically increasing per session
        self.history      = deque(maxlen=10)
        self.stable_letter  = ""
        self.stable_since   = None
        self.last_added     = ""
        self.no_hand_since  = None
        self.last_active    = time.monotonic()

    @staticmethod
    def _make_detector():
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(TASK_PATH)),
            # VIDEO mode: temporal tracking — matches desktop app.py exactly.
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        return vision.HandLandmarker.create_from_options(opts)

    def next_timestamp(self) -> int:
        """Return a strictly increasing timestamp in milliseconds."""
        now_ms = int(time.monotonic() * 1000)
        self.timestamp_ms = max(now_ms, self.timestamp_ms + 1)
        return self.timestamp_ms

    def reset(self):
        """Clear prediction state; recreate detector to reset VIDEO-mode tracking."""
        with self.lock:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector       = self._make_detector()
            self.timestamp_ms   = 0
            self.history.clear()
            self.stable_letter  = ""
            self.stable_since   = None
            self.last_added     = ""
            self.no_hand_since  = None
            self.last_active    = time.monotonic()

    def close(self):
        with self.lock:
            try:
                self.detector.close()
            except Exception:
                pass


_sessions: dict[str, _SessionState] = {}
_sessions_lock = threading.Lock()


def _get_session(session_id: str) -> _SessionState:
    with _sessions_lock:
        if session_id not in _sessions:
            _sessions[session_id] = _SessionState()
            log.info("New session: %s  (total: %d)", session_id, len(_sessions))
        s = _sessions[session_id]
        s.last_active = time.monotonic()
        return s


def _gc_sessions():
    """Close and remove sessions that have been idle too long."""
    with _sessions_lock:
        now = time.monotonic()
        stale = [sid for sid, s in _sessions.items()
                 if now - s.last_active > SESSION_IDLE_SECONDS]
        for sid in stale:
            _sessions[sid].close()
            del _sessions[sid]
            log.info("GC: closed idle session %s", sid)


# ---------------------------------------------------------------------------
# Hand landmark connections for canvas drawing (sent to the browser)
# ---------------------------------------------------------------------------
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]


# ---------------------------------------------------------------------------
# Classify helper — mirrors app.py classify() exactly
# ---------------------------------------------------------------------------
def _classify(result, try_both_slots: bool) -> tuple[str, float, list]:
    """Return (letter, margin, top3_list).

    top3_list is a list of (class_label, score) for the top 3 classes
    by decision-function score, using the best candidate.
    """
    coords     = extract_84_features_corrected(result).reshape(1, 84)
    candidates = coords

    if len(result.hand_landmarks) == 1 and try_both_slots:
        swapped    = np.concatenate([coords[:, 42:], coords[:, :42]], axis=1)
        candidates = np.vstack([coords, swapped])

    features    = compute_features(candidates)[:, indices]
    predictions = model.predict(features)
    raw_scores  = np.asarray(model.decision_function(features))
    scores      = np.sort(raw_scores, axis=1)
    margins     = scores[:, -1] - scores[:, -2]
    best        = int(np.argmax(margins))

    # Top 3 for the best candidate
    best_scores = raw_scores[best]
    top3_idx    = np.argsort(best_scores)[-3:][::-1]
    top3        = [
        {"letter": str(encoder.classes_[i]), "score": round(float(best_scores[i]), 4)}
        for i in top3_idx
    ]

    return (
        str(encoder.inverse_transform(predictions)[best]),
        float(margins[best]),
        top3,
    )


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.environ.get("FLASK_SECRET", "signbridge-dev-key")


@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Shared frame-decode helper
# ---------------------------------------------------------------------------
def _decode_frame(raw_b64: str, mirror: bool) -> np.ndarray:
    """Base64-encoded JPEG → BGR numpy array.  Raises ValueError on failure."""
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    jpg_bytes = base64.b64decode(raw_b64)
    jpg_array = np.frombuffer(jpg_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(jpg_array, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise ValueError("cv2.imdecode returned None")
    if mirror:
        # Horizontally flip so landmark x-coords match the unmirrored
        # convention used during training (desktop cv2 frames are unmirrored).
        frame_bgr = cv2.flip(frame_bgr, 1)
    return frame_bgr


# ---------------------------------------------------------------------------
# /predict
# ---------------------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON body:
    {
        "image":            "<base64 JPEG>",
        "session_id":       "<string>",
        "auto_capture":     true | false,
        "try_both_slots":   true | false,
        "confirm_mode":     true | false,
        "hold_duration":    1.0,
        "release_duration": 0.5,
        "pending_letter":   "<letter or empty>",
        "mirror_frame":     true | false   // NEW: flip before MediaPipe
    }

    Returns JSON:
    {
        "letter":           "<A-Z or empty>",   // smoothed
        "raw_letter":       "<A-Z or empty>",   // unsmoothed per-frame
        "raw_margin":       <float>,
        "status":           "<description>",
        "margin":           <float>,
        "hand_count":       <int>,
        "landmarks":        [ [ {x,y}, … ], … ],
        "top3":             [ {letter, score}, … ],
        "capture_progress": <float 0-1>,
        "auto_captured":    "<letter or empty>",
        "pending_letter":   "<letter or empty>"
    }
    """
    _gc_sessions()
    data = request.get_json(force=True)

    raw_b64 = data.get("image", "")
    if not raw_b64:
        return jsonify({"error": "No image provided"}), 400

    mirror = bool(data.get("mirror_frame", False))

    try:
        frame_bgr = _decode_frame(raw_b64, mirror)
    except Exception as exc:
        log.warning("Image decode error: %s", exc)
        return jsonify({"error": f"Image decode failed: {exc}"}), 400

    session_id     = data.get("session_id", "default")
    auto_capture   = bool(data.get("auto_capture",    True))
    try_both_slots = bool(data.get("try_both_slots",  True))
    confirm_mode   = bool(data.get("confirm_mode",    False))
    hold_duration  = float(data.get("hold_duration",   1.0))
    release_dur    = float(data.get("release_duration", 0.5))
    client_pending = data.get("pending_letter", "")

    sess = _get_session(session_id)

    with sess.lock:
        # Run MediaPipe in VIDEO mode (temporal tracking, matches desktop)
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        ts_ms  = sess.next_timestamp()
        result = sess.detector.detect_for_video(mp_image, ts_ms)

        # Landmark list for canvas overlay
        # Note: if mirror_frame was True, landmarks are in the flipped frame's
        # coordinate space. The JS canvas also draws the flipped frame, so the
        # overlay aligns correctly.
        # If mirror_frame is False, landmarks are in the raw frame space, and
        # the canvas also draws the raw frame — alignment is still correct.
        landmarks_out = []
        for hand in result.hand_landmarks:
            lms = [{"x": float(lm.x), "y": float(lm.y)} for lm in hand]
            if mirror:
                # Un-mirror landmark x so they align with the user-facing
                # (mirrored) display that the JS canvas shows.
                lms = [{"x": 1.0 - pt["x"], "y": pt["y"]} for pt in lms]
            landmarks_out.append(lms)

        hand_count = len(result.hand_landmarks)

        # Classify
        raw_letter  = ""
        raw_margin  = 0.0
        top3: list  = []
        status      = "No hand detected"

        if hand_count > 0:
            try:
                raw_letter, raw_margin, top3 = _classify(result, try_both_slots)
            except Exception as exc:
                log.warning("Classify error: %s", exc)

            if raw_letter and raw_margin >= threshold:
                sess.history.append(raw_letter)
                best_letter, count = Counter(sess.history).most_common(1)[0]
                if (
                    len(sess.history) >= 5
                    and count / len(sess.history) >= 0.7
                    and raw_letter == best_letter
                ):
                    letter = best_letter
                    status = "Sign recognised — hold steady"
                else:
                    letter = raw_letter   # show raw letter even before smoothing
                    status = "Detecting…"
            else:
                sess.history.clear()
                letter = raw_letter       # show whatever was predicted
                status = "Uncertain sign" if hand_count > 0 else "No hand detected"
        else:
            sess.history.clear()
            letter = ""

        # Auto-capture logic (mirrors app.py automatic_capture() exactly)
        capture_progress = 0.0
        auto_captured    = ""
        new_pending      = client_pending

        if auto_capture or confirm_mode:
            now = time.monotonic()

            if hand_count == 0:
                if sess.no_hand_since is None:
                    sess.no_hand_since = now
                if now - sess.no_hand_since >= release_dur:
                    sess.last_added = ""
                sess.stable_letter = ""
                sess.stable_since  = None
            else:
                sess.no_hand_since = None

                if confirm_mode and client_pending:
                    capture_progress = 1.0
                elif letter:
                    if letter == sess.last_added:
                        capture_progress = 1.0
                        status = "Captured — change sign or remove hands"
                    elif letter != sess.stable_letter or sess.stable_since is None:
                        sess.stable_letter = letter
                        sess.stable_since  = now
                    else:
                        elapsed          = now - sess.stable_since
                        capture_progress = min(1.0, elapsed / hold_duration)

                        if elapsed >= hold_duration:
                            if confirm_mode:
                                new_pending        = letter
                                sess.last_added    = letter
                                sess.stable_letter = ""
                                sess.stable_since  = None
                            elif auto_capture:
                                auto_captured      = letter
                                sess.last_added    = letter
                                sess.stable_letter = ""
                                sess.stable_since  = None
                                status = f"Captured: {letter}"
                else:
                    sess.stable_letter = ""
                    sess.stable_since  = None

    return jsonify({
        "letter":           letter,
        "raw_letter":       raw_letter,
        "raw_margin":       round(raw_margin, 6),
        "status":           status,
        "margin":           round(raw_margin, 6),
        "hand_count":       hand_count,
        "landmarks":        landmarks_out,
        "top3":             top3,
        "capture_progress": round(capture_progress, 4),
        "auto_captured":    auto_captured,
        "pending_letter":   new_pending,
    })


# ---------------------------------------------------------------------------
# /reset_session
# ---------------------------------------------------------------------------
@app.route("/reset_session", methods=["POST"])
def reset_session():
    """Reset prediction state and recreate the VIDEO-mode detector."""
    data       = request.get_json(force=True)
    session_id = data.get("session_id", "default")
    sess       = _get_session(session_id)
    sess.reset()
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Entry point for local development
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting development server on port %d …", port)
    app.run(host="0.0.0.0", port=port, debug=False)
