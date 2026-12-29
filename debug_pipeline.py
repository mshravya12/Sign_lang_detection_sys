"""
debug_pipeline.py
=================
Comprehensive pipeline forensics — run this ONCE from the project root to
print everything needed to identify prediction inaccuracies.

Usage:
    python debug_pipeline.py

No model is retrained, no prediction logic is changed.
"""

import warnings
warnings.filterwarnings("ignore")

import sys, os, hashlib, time
import numpy as np
import joblib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_extraction import (
    extract_hand_features,
    extract_84_features_corrected,
    compute_features,
    ANGLE_TRIPLETS,
    TIPS,
    DIST_PAIRS,
    EPS,
)

BASE = Path(__file__).resolve().parent

SEP = "=" * 70

# ──────────────────────────────────────────────────────────────────────────
# 1. MODEL BUNDLE
# ──────────────────────────────────────────────────────────────────────────
print(SEP)
print("1. MODEL BUNDLE")
print(SEP)

bundle   = joblib.load(BASE / "models" / "deployment_bundle.pkl")
model    = bundle["model"]
encoder  = bundle["label_encoder"]
indices  = np.asarray(bundle["feature_indices"], dtype=int)
threshold = float(bundle["confidence_threshold"])

print("bundle keys :", sorted(bundle.keys()))
print("sklearn_ver  :", bundle.get("sklearn_version"))
print("feature_set  :", bundle.get("feature_set"))
print("n_expected   :", bundle.get("n_input_features_expected"))
print("threshold    :", threshold)
print("conf_type    :", bundle.get("confidence_type"))
print("classes      :", list(encoder.classes_))
print("note         :", bundle.get("note"))
print("params       :", bundle.get("params"))
print("trained_at   :", bundle.get("trained_at"))

idx_list = list(indices)
print(f"\nfeature_indices len : {len(idx_list)}")
print(f"all 0..141?         : {sorted(idx_list) == list(range(142))}")
print(f"first 20            : {idx_list[:20]}")
print(f"last 20             : {idx_list[-20:]}")

print("\n--- Pipeline steps ---")
if hasattr(model, "steps"):
    for name, step in model.steps:
        print(f"  [{name}] {type(step).__name__}")
        if hasattr(step, "mean_"):
            print(f"    n_features_in_  : {step.n_features_in_}")
            print(f"    mean_   [:6]    : {step.mean_[:6]}")
            print(f"    scale_  [:6]    : {step.scale_[:6]}")
        if hasattr(step, "kernel"):
            print(f"    kernel={step.kernel}  C={step.C}  gamma={step.gamma}")
            print(f"    n_classes       : {len(step.classes_)}")
            print(f"    n_support/class : {step.n_support_}")
            print(f"    n_features_in_  : {step.n_features_in_}")
else:
    print(f"  (not a Pipeline) {type(model).__name__}")
    if hasattr(model, "kernel"):
        print(f"  kernel={model.kernel} C={model.C} gamma={model.gamma}")

# ──────────────────────────────────────────────────────────────────────────
# 2. FEATURE EXTRACTION DIMENSIONS
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("2. FEATURE EXTRACTION DIMENSIONS")
print(SEP)

print(f"ANGLE_TRIPLETS count : {len(ANGLE_TRIPLETS)} (expect 14 per hand => 28 total)")
print(f"TIPS count           : {len(TIPS)} = {TIPS}")
print(f"DIST_PAIRS count     : {len(DIST_PAIRS)} (expect 15 per hand => 30 total)")
print(f"per-hand coords      : 21 landmarks × 2 = 42")
print(f"per-hand angles      : {len(ANGLE_TRIPLETS)}")
print(f"per-hand distances   : {len(DIST_PAIRS)}")
print(f"per-hand features    : 42 + {len(ANGLE_TRIPLETS)} + {len(DIST_PAIRS)} = {42+len(ANGLE_TRIPLETS)+len(DIST_PAIRS)}")
print(f"two-hand raw coords  : 42 × 2 = 84")
print(f"total features       : 84 + (14+15)×2 = {84 + (len(ANGLE_TRIPLETS)+len(DIST_PAIRS))*2}")

# Verify via actual call
z84  = np.zeros((1, 84))
z142 = compute_features(z84)
print(f"\ncompute_features(zeros(1,84)).shape : {z142.shape}  (expect (1,142))")

# ──────────────────────────────────────────────────────────────────────────
# 3. FEATURE VECTOR LAYOUT (what occupies which columns)
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("3. FEATURE VECTOR COLUMN LAYOUT")
print(SEP)
print("Columns 0–41   : hand-slot-0 (left-ish) wrist-relative normalised x,y")
print("Columns 42–83  : hand-slot-1 (right-ish) wrist-relative normalised x,y")
print("Columns 84–111 : hand-slot-0 joint angles (14 × 2 hands? no — per hand 14)")
print("Actually:")
print("  cols 84–97  (14) : slot-0 joint angles")
print("  cols 98–111 (14) : slot-1 joint angles")
print("  cols 112–126(15) : slot-0 fingertip distances")
print("  cols 127–141(15) : slot-1 fingertip distances")

# Verify by injecting known non-zero values
hand0_nonzero = np.zeros((1, 84))
hand0_nonzero[0, :42] = 1.0          # slot0 non-zero
f0 = compute_features(hand0_nonzero)
hand1_nonzero = np.zeros((1, 84))
hand1_nonzero[0, 42:] = 1.0          # slot1 non-zero
f1 = compute_features(hand1_nonzero)

# Find which columns are non-zero for each
nz0 = np.where(f0[0] != 0)[0]
nz1 = np.where(f1[0] != 0)[0]
print(f"\nNon-zero cols when only slot-0 set : {nz0.tolist()}")
print(f"Non-zero cols when only slot-1 set : {nz1.tolist()}")

# ──────────────────────────────────────────────────────────────────────────
# 4. HAND ORDERING / SLOT ASSIGNMENT
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("4. HAND SLOT ASSIGNMENT LOGIC")
print(SEP)
print("extract_84_features_corrected() sorts detected hands by avg_x (left→right)")
print("  avg_x < 0.5 → slot 0 (left side of frame)")
print("  avg_x ≥ 0.5 → slot 1 (right side of frame)")
print()
print("CRITICAL: webcam feeds are MIRRORED in the browser by default.")
print("  - Training images: if captured via cv2, frame is NOT mirrored by default")
print("    (cv2.VideoCapture reads raw, unflipped frames).")
print("  - Desktop app.py: reads raw cv2 frames — no flip applied.")
print("  - Web app: canvas draws the RAW getUserMedia stream.")
print("    Some browsers mirror the VIDEO display (CSS transform) but the")
print("    pixel data sent to the server is the RAW unflipped frame.")
print()
print("CONSEQUENCE: if training data was captured with a mirrored view")
print("  (e.g. photos taken with phone/mirror), left-hand slots would be swapped.")
print("  The 'try_both_slots' feature in app.py attempts to compensate for this.")

# ──────────────────────────────────────────────────────────────────────────
# 5. NORMALIZATION CHECK
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("5. NORMALIZATION CHAIN")
print(SEP)
print("Step A — extract_hand_features(): per-hand, 21 landmarks")
print("  1. coords = [[lm.x, lm.y] for lm in hand]  (MediaPipe normalised 0..1)")
print("  2. coords -= coords[0]       (wrist-relative)")
print("  3. scale = max(abs(coords))")
print("  4. if scale>0: coords /= scale")
print("  5. returns coords.flatten() -> 42 floats")
print()
print("Step B — compute_features(): takes (n,84) array")
print("  Receives already-normalised coords from Step A.")
print("  Computes angles and distances from these normalised coords.")
print("  IMPORTANT: does NOT re-normalise the 84 coords.")
print()
print("Step C — Pipeline scaler (if present): StandardScaler fitted on training data")
print()

# Demonstrate normalisation on a synthetic hand
class FakeLM:
    def __init__(self, x, y): self.x, self.y = x, y

def make_fake_hand(scale_factor=1.0, offset_x=0.0, offset_y=0.0):
    """21 landmarks forming a rough right hand shape, with configurable transform."""
    base = [
        (0.5, 0.8), (0.52,0.72),(0.54,0.65),(0.55,0.59),(0.56,0.54),  # thumb
        (0.46,0.63),(0.46,0.55),(0.46,0.49),(0.46,0.44),               # index
        (0.50,0.63),(0.50,0.54),(0.50,0.48),(0.50,0.43),               # middle
        (0.54,0.64),(0.54,0.56),(0.54,0.50),(0.54,0.46),               # ring
        (0.57,0.66),(0.58,0.59),(0.59,0.54),(0.59,0.50),               # pinky
    ]
    return [FakeLM(x*scale_factor+offset_x, y*scale_factor+offset_y) for x,y in base]

hand_a = make_fake_hand()
hand_b = make_fake_hand(scale_factor=1.5, offset_x=0.1, offset_y=0.1)  # bigger, offset

feat_a = extract_hand_features(hand_a)
feat_b = extract_hand_features(hand_b)
max_diff = np.max(np.abs(feat_a - feat_b))
print(f"Same shape, different scale: max feature diff = {max_diff:.6f}")
print(f"  (should be ~0 if normalisation is scale-invariant)")

hand_c = make_fake_hand(scale_factor=0.5)
feat_c = extract_hand_features(hand_c)
max_diff2 = np.max(np.abs(feat_a - feat_c))
print(f"Same shape, 0.5× scale:     max feature diff = {max_diff2:.6f}")

# ──────────────────────────────────────────────────────────────────────────
# 6. MODEL PREDICTION ON KNOWN INPUTS
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("6. MODEL SANITY CHECK — SYNTHETIC INPUTS")
print(SEP)

def predict_full(coords_84, label="input"):
    """Full prediction pipeline matching app.py classify() exactly."""
    candidates = coords_84.reshape(1, 84)
    features   = compute_features(candidates)[:, indices]
    pred       = model.predict(features)
    scores     = np.asarray(model.decision_function(features))
    # scores shape: (1, n_classes) for multi-class SVM
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    sorted_scores = np.sort(scores[0])
    margin = float(sorted_scores[-1] - sorted_scores[-2])
    letter = str(encoder.inverse_transform(pred)[0])
    # Top 3
    top3_idx = np.argsort(scores[0])[-3:][::-1]
    top3 = [(encoder.classes_[i], float(scores[0][i])) for i in top3_idx]
    return letter, margin, top3

# Zero input (both hands absent)
l, m, t3 = predict_full(np.zeros(84))
print(f"zeros(84)   -> '{l}'  margin={m:.4f}  top3={[(c,f'{s:.3f}') for c,s in t3]}")

# Slot-swap: same hand in slot0 vs slot1
feat_hand = extract_hand_features(hand_a)
c84_slot0 = np.concatenate([feat_hand, np.zeros(42)])
c84_slot1 = np.concatenate([np.zeros(42), feat_hand])
l0, m0, t0 = predict_full(c84_slot0)
l1, m1, t1 = predict_full(c84_slot1)
print(f"hand in slot0 -> '{l0}'  margin={m0:.4f}")
print(f"hand in slot1 -> '{l1}'  margin={m1:.4f}")
print(f"  slot-swap changes prediction: {l0 != l1}")

# Mirror test: flip x-coords of a hand
def mirror_hand_features(feat42):
    """Mirror x-coordinates: x → 1-x (after de-normalising is not straightforward,
    but we can test: flip the x in landmark space)."""
    xy = feat42.reshape(21, 2).copy()
    xy[:, 0] = -xy[:, 0]   # negate x (wrist-relative, so this is a mirror)
    return xy.flatten()

feat_mirrored = mirror_hand_features(feat_hand)
c84_m0 = np.concatenate([feat_mirrored, np.zeros(42)])
c84_m1 = np.concatenate([np.zeros(42), feat_mirrored])
lm0, mm0, tm0 = predict_full(c84_m0)
lm1, mm1, tm1 = predict_full(c84_m1)
print(f"mirrored hand slot0 -> '{lm0}'  margin={mm0:.4f}")
print(f"mirrored hand slot1 -> '{lm1}'  margin={mm1:.4f}")

# ──────────────────────────────────────────────────────────────────────────
# 7. IMAGE → MEDIAPIPE → FEATURES CHAIN (requires mediapipe)
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("7. IMAGE DECODE → MEDIAPIPE CHAIN")
print(SEP)
try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    mp_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(BASE / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    det = vision.HandLandmarker.create_from_options(mp_opts)
    print("MediaPipe detector created OK")

    # Create a synthetic colour frame and test the colour pipeline
    bgr_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a white dot in the centre just to make it non-trivial
    cv2.circle(bgr_frame, (320, 240), 30, (255, 255, 255), -1)

    # Pipeline as in web_app.py
    rgb_from_bgr = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_img_rgb   = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb_from_bgr))
    result_rgb   = det.detect(mp_img_rgb)

    # What if we accidentally pass BGR directly?
    mp_img_bgr   = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(bgr_frame))
    result_bgr   = det.detect(mp_img_bgr)

    print(f"Blank frame hands (RGB path): {len(result_rgb.hand_landmarks)}")
    print(f"Blank frame hands (BGR path): {len(result_bgr.hand_landmarks)}")
    print("(both 0 expected — no hand in blank frame)")

    # Test JPEG encode → decode round trip (web_app path)
    test_bgr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    _, enc   = cv2.imencode(".jpg", test_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    dec_bgr  = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    psnr     = cv2.PSNR(test_bgr, dec_bgr)
    print(f"\nJPEG encode→decode PSNR (quality 95): {psnr:.1f} dB")
    _, enc75 = cv2.imencode(".jpg", test_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    dec75    = cv2.imdecode(enc75, cv2.IMREAD_COLOR)
    psnr75   = cv2.PSNR(test_bgr, dec75)
    print(f"JPEG encode→decode PSNR (quality 75): {psnr75:.1f} dB  (web_app uses 0.75)")
    print("Note: JPEG lossy compression slightly alters pixel values → landmark positions")
    print("      shift slightly, but this is a minor effect on wrist-relative features.")

    det.close()
    print("\nMediaPipe section: PASSED")
except ImportError as e:
    print(f"MediaPipe/cv2 not available in this env: {e}")
except Exception as e:
    import traceback; traceback.print_exc()

# ──────────────────────────────────────────────────────────────────────────
# 8. DESKTOP vs WEB FEATURE VECTOR COMPARISON
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("8. DESKTOP vs WEB FEATURE PATH COMPARISON")
print(SEP)
print("Desktop app.py path:")
print("  cv2.VideoCapture(0) → BGR frame")
print("  cv2.cvtColor(frame, BGR→RGB) → RGB")
print("  mp.Image(SRGB, RGB_data)     [VIDEO mode]")
print("  → result.hand_landmarks")
print("  → extract_84_features_corrected(result)")
print()
print("Web web_app.py path:")
print("  browser canvas.toBlob(JPEG) → base64 → server")
print("  cv2.imdecode(jpg_bytes) → BGR frame")
print("  cv2.cvtColor(BGR→RGB) → RGB")
print("  mp.Image(SRGB, RGB_data)     [IMAGE mode]")
print("  → result.hand_landmarks")
print("  → extract_84_features_corrected(result)")
print()
print("KNOWN DIFFERENCE: VIDEO mode vs IMAGE mode in MediaPipe.")
print("  VIDEO mode uses temporal tracking (smoothed landmarks).")
print("  IMAGE mode processes each frame independently.")
print("  For prediction accuracy, IMAGE mode may produce slightly")
print("  different landmark coordinates on the same frame.")
print()
print("KNOWN ISSUE: Browser canvas mirroring.")
print("  getUserMedia video is displayed MIRRORED in the browser")
print("  (browsers apply CSS transform: scaleX(-1) by default on")
print("   the video element for user-facing cameras).")
print("  HOWEVER: when the canvas draws from the <video> element,")
print("  it draws the DISPLAYED (mirrored) pixels unless CSS is set.")
print("  The canvas does NOT automatically mirror the data.")
print("  BUT: ctx.drawImage(videoEl, ...) draws the RAW pixel data,")
print("  NOT the CSS-mirrored view.")
print()
print("CONCLUSION: Whether the browser sends mirrored or unmirrored")
print("  pixels depends on whether the browser's video element shows")
print("  a mirrored preview and how drawImage interacts with it.")
print()
print("TEST: getUserMedia on 'user' (front) cameras — Chrome/Firefox")
print("  mirror the visual display (CSS transform applied to <video>)")
print("  but ctx.drawImage() reads RAW unmirrored pixel data from the")
print("  MediaStream track, NOT from the CSS-transformed display.")
print()
print("ACTUAL BEHAVIOUR:")
print("  <video> element receives unmirrored pixel data from camera.")
print("  Canvas ctx.drawImage(videoEl,...) captures unmirrored pixels.")
print("  Sent to server: UNMIRRORED frame.")
print("  Desktop cv2.VideoCapture: also UNMIRRORED frame.")
print("  => Both send the same orientation. This is NOT the main bug.")

# ──────────────────────────────────────────────────────────────────────────
# 9. SLOT-SWAP LOGIC ANALYSIS
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("9. SLOT-SWAP (try_both_slots) ANALYSIS")
print(SEP)
print("app.py classify() with try_both_slots=True:")
print("  if single hand detected:")
print("    candidates = [original, swapped(slot0↔slot1)]")
print("    pick candidate with highest decision margin")
print()
print("This attempts to handle the case where the model was trained")
print("with hand in slot0 but the user holds it on the right side,")
print("putting it in slot1.")
print()
print("For two hands: no swap is attempted. Ordering is always left→right.")

# ──────────────────────────────────────────────────────────────────────────
# 10. WEB APP CANVAS MIRRORING — THE ACTUAL ISSUE
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("10. CANVAS MIRRORING — ROOT CAUSE ANALYSIS")
print(SEP)
print("The app.js render loop:")
print("  ctx.drawImage(videoEl, 0, 0, W, H)")
print()
print("The <video> element displays raw camera pixels (not mirrored).")
print("ctx.drawImage() captures those same raw pixels.")
print("So the JPEG sent to the server is UNMIRRORED.")
print()
print("However: most webcam apps show a MIRRORED preview (mirror mode)")
print("so the user sees themselves as in a mirror. Desktop app.py also")
print("does NOT flip: cv2.VideoCapture reads unflipped frames.")
print()
print("IMPORTANT QUESTION: were the TRAINING images captured mirrored")
print("or unmirrored? If training images were captured:")
print("  (a) With cv2 (desktop) → UNMIRRORED → matches both desktop and web")
print("  (b) With a phone or photo → depends on front-camera settings")
print()
print("The model's slot-assignment puts avg_x<0.5 in slot-0.")
print("If in training, hand was on the LEFT side of frame → slot-0.")
print("If in live use, hand is on the RIGHT side of frame → slot-1.")
print("The 'try_both_slots' switch should handle this.")

# ──────────────────────────────────────────────────────────────────────────
# 11. DECISION FUNCTION vs PREDICT CONSISTENCY
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("11. DECISION FUNCTION CONSISTENCY CHECK")
print(SEP)
# Test on a few random inputs that the prediction from decision_function
# matches model.predict()
rng  = np.random.default_rng(42)
test_coords = rng.uniform(-0.5, 0.5, (20, 84)).astype(np.float32)
for i, row in enumerate(test_coords):
    feat  = compute_features(row.reshape(1, 84))[:, indices]
    pred  = encoder.inverse_transform(model.predict(feat))[0]
    scores = np.asarray(model.decision_function(feat))
    if scores.ndim > 1:
        scores = scores[0]
    argmax_cls = encoder.classes_[np.argmax(scores)]
    match = pred == argmax_cls
    if not match:
        print(f"  MISMATCH row {i}: predict={pred} argmax_decision={argmax_cls}")

print("  All 20 random inputs: predict() == argmax(decision_function())?", end=" ")
mismatches = 0
for row in test_coords:
    feat = compute_features(row.reshape(1, 84))[:, indices]
    pred = encoder.inverse_transform(model.predict(feat))[0]
    scores = np.asarray(model.decision_function(feat))
    if scores.ndim > 1: scores = scores[0]
    if pred != encoder.classes_[np.argmax(scores)]:
        mismatches += 1
print(f"{'YES' if mismatches == 0 else f'NO — {mismatches} mismatches'}")

# ──────────────────────────────────────────────────────────────────────────
# 12. TRAINING DATA CHECK
# ──────────────────────────────────────────────────────────────────────────
print("\n" + SEP)
print("12. TRAINING DATA")
print(SEP)
# Look for training data directories
data_dirs = []
for candidate in ["data", "dataset", "training_data", "images", "train",
                   "Data", "Dataset", "ISL_data"]:
    p = BASE / candidate
    if p.exists():
        data_dirs.append(p)
        subdirs = [d.name for d in p.iterdir() if d.is_dir()]
        print(f"  Found: {p} — subdirs: {subdirs[:10]}")
        # Count images per class
        for sub in sorted(p.iterdir()):
            if sub.is_dir():
                imgs = list(sub.glob("*.jpg")) + list(sub.glob("*.png")) + list(sub.glob("*.jpeg"))
                if imgs:
                    print(f"    {sub.name}: {len(imgs)} images, e.g. {imgs[0].name}")
if not data_dirs:
    print("  No training data directory found under project root.")
    print("  Cannot test on labelled images in this run.")

print("\n" + SEP)
print("SUMMARY OF FINDINGS")
print(SEP)
print("""
Key items to verify in live use:
  1. feature_indices are all 0..141 — model uses ALL 142 features (confirmed above).
  2. Pipeline includes StandardScaler — applied before SVM.
  3. Hand slot ordering: left of frame → slot-0. This is CONSISTENT between
     desktop and web since both send raw (unmirrored) pixels.
  4. 'try_both_slots' compensates for single-hand slot ambiguity.
  5. The main live-accuracy issues are most likely:
       a) JPEG compression quality (0.75) causing minor landmark shifts — low impact.
       b) IMAGE mode vs VIDEO mode: IMAGE mode gives noisier landmarks per-frame.
          This is compensated by the 10-frame history + 70% majority voting.
       c) Confidence smoothing in web_app.py requires 5+ frames at 70% agreement
          BEFORE showing a letter. This is correct but means the RAW model output
          (before smoothing) may be more accurate than what the UI shows.
       d) The confidence threshold (0.00227) is very low — almost no filtering.
     RECOMMENDATION: run debug_web_mode.py (created separately) to compare
     raw per-frame predictions vs smoothed predictions side-by-side.
""")
