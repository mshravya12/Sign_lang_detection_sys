# SignBridge Web — Deployment Guide

## Project structure after conversion

```
Sign_lang_detection_sys/
├── app.py                   ← desktop app (unchanged)
├── app.py.bak               ← backup of earlier desktop version
├── feature_extraction.py    ← shared feature logic (unchanged)
├── main.py                  ← original CLI script (unchanged)
├── test_model.py            ← model verification script (unchanged)
├── web_app.py               ← NEW: Flask backend
├── requirements.txt         ← original desktop requirements
├── requirements-web.txt     ← NEW: web deployment requirements
├── models/
│   ├── deployment_bundle.pkl
│   └── hand_landmarker.task
├── templates/
│   └── index.html           ← NEW: web UI
└── static/
    ├── css/style.css        ← NEW: stylesheet
    └── js/app.js            ← NEW: frontend controller
```

---

## Test locally (Windows)

### 1. Create and activate a virtual environment

```powershell
python -m venv venv-web
.\venv-web\Scripts\Activate.ps1
```

### 2. Install web dependencies

```powershell
pip install -r requirements-web.txt
```

> On Windows, `opencv-python-headless` is fine for local testing.
> Render will install the same package on Linux without issue.

### 3. Run the Flask development server

```powershell
python web_app.py
```

The server starts on http://localhost:5000

### 4. Open the app

Navigate to http://localhost:5000 in Chrome or Edge (required for
`getUserMedia` webcam access — Firefox also works).

### 5. Test production server locally (optional)

```powershell
pip install waitress          # Windows-compatible WSGI server
waitress-serve --port=5000 web_app:app
```

Or install gunicorn inside WSL and run:
```bash
gunicorn --bind 0.0.0.0:5000 web_app:app
```

---

## Deploy to Render

1. Push the repository to GitHub (include `models/` or use Render's
   persistent disk / environment variable to point to model files).

2. Create a new **Web Service** on Render, connect the repository.

3. Set:
   - **Build command:** `pip install -r requirements-web.txt`
   - **Start command:** `gunicorn --bind 0.0.0.0:$PORT web_app:app`
   - **Python version:** 3.11 (set in Render dashboard or add a
     `.python-version` file containing `3.11`)

4. Deploy. Render will install all packages, load the model, and
   start Gunicorn. The `$PORT` environment variable is set automatically.

### Add a `.python-version` file (recommended)

```
3.11
```

This pins Render to Python 3.11, which is compatible with all packages
in `requirements-web.txt`.

---

## How the web app works

| Desktop (`app.py`) | Web (`web_app.py` + JS) |
|---|---|
| `cv2.VideoCapture(0)` reads frames | Browser `getUserMedia` reads frames |
| MediaPipe runs in a tkinter loop | MediaPipe runs in Flask `/predict` |
| `pyttsx3` speaks text | Browser `SpeechSynthesisUtterance` speaks |
| Hold-progress bar in tkinter | Progress bar driven by JSON response |
| Confirm mode via CTkSwitch | Confirm mode via HTML toggle + JSON |

The feature extraction pipeline (`extract_84_features_corrected` →
`compute_features` → index slicing → SVM decision function) is
**identical** in both versions. `feature_extraction.py` is imported
unchanged by `web_app.py`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: mediapipe` | Confirm you installed `requirements-web.txt`, not `requirements.txt` |
| Camera permission denied | Use HTTPS (Render provides this automatically) or localhost |
| Slow predictions | Render free tier has limited CPU; first request is slow while dyno wakes |
| Model version warning from scikit-learn | Pin `scikit-learn==1.6.1` in `requirements-web.txt` (already done) |
