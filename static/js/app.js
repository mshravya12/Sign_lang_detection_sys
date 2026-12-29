/**
 * SignBridge Web — frontend controller
 *
 * v1.1 changes:
 *   - Mirror mode: canvas is drawn horizontally flipped so the user sees a
 *     natural mirror-image preview. The server receives a mirrored_frame=true
 *     flag and flips the JPEG back before passing it to MediaPipe, keeping
 *     landmark coordinates in the same unmirrored convention used at training.
 *   - Debug panel: shows raw (unsmoothed) per-frame prediction, top-3 scores,
 *     hand count, decision margin, and an on-canvas landmark overlay with
 *     slot labels.
 *   - raw_letter and top3 exposed from server response.
 *
 * Architecture:
 *   - getUserMedia → hidden <video> element.
 *   - requestAnimationFrame loop: draws video (mirrored) onto canvas,
 *     overlays landmarks from last server response.
 *   - Prediction loop: fires every PREDICT_INTERVAL ms, blobs the canvas,
 *     posts to /predict, updates all UI.  One request in-flight at a time.
 */

"use strict";

// -------------------------------------------------------------------------
// Constants
// -------------------------------------------------------------------------
const PREDICT_INTERVAL = 100;    // ms between prediction requests (~10 fps)
const JPEG_QUALITY     = 0.85;   // raised from 0.75 for slightly better landmarks
const SESSION_ID       = crypto.randomUUID();

// -------------------------------------------------------------------------
// DOM refs — existing UI
// -------------------------------------------------------------------------
const videoEl          = document.getElementById("webcam-video");
const canvasEl         = document.getElementById("webcam-canvas");
const ctx              = canvasEl.getContext("2d");
const videoOffLabel    = document.getElementById("video-off-label");

const cameraBadge      = document.getElementById("camera-badge");
const startBtn         = document.getElementById("btn-start");
const stopBtn          = document.getElementById("btn-stop");

const predLetter       = document.getElementById("pred-letter");
const predStatus       = document.getElementById("pred-status");

const pendingLetter    = document.getElementById("confirm-pending-letter");
const confirmStatusTxt = document.getElementById("confirm-status-text");
const acceptBtn        = document.getElementById("btn-accept");
const rejectBtn        = document.getElementById("btn-reject");

const progressFill     = document.getElementById("progress-fill");
const metricsText      = document.getElementById("metrics-text");

const toggleAuto       = document.getElementById("toggle-auto");
const toggleSlots      = document.getElementById("toggle-slots");
const toggleConfirm    = document.getElementById("toggle-confirm");
const toggleMirror     = document.getElementById("toggle-mirror");   // NEW
const toggleDebug      = document.getElementById("toggle-debug");    // NEW

const addLetterBtn     = document.getElementById("btn-add-letter");
const textOutput       = document.getElementById("text-output");

const btnSpace         = document.getElementById("btn-space");
const btnBackspace     = document.getElementById("btn-backspace");
const btnClear         = document.getElementById("btn-clear");
const btnSpeak         = document.getElementById("btn-speak");

const toast            = document.getElementById("toast");

// Debug panel elements (created dynamically if toggle exists)
const debugPanel       = document.getElementById("debug-panel");
const dbgRawLetter     = document.getElementById("dbg-raw-letter");
const dbgRawMargin     = document.getElementById("dbg-raw-margin");
const dbgTop3          = document.getElementById("dbg-top3");
const dbgHandCount     = document.getElementById("dbg-hand-count");
const dbgFrameTime     = document.getElementById("dbg-frame-time");
const dbgMirrorStatus  = document.getElementById("dbg-mirror-status");

// -------------------------------------------------------------------------
// State
// -------------------------------------------------------------------------
let stream             = null;
let cameraRunning      = false;
let rafId              = null;
let predictTimer       = null;
let predicting         = false;
let lastFrameTime      = 0;
let frameCount         = 0;
let fps                = 0;
let lastPredictMs      = 0;   // wall-clock time of last completed prediction

let currentLetter      = "";
let pendingLetterVal   = "";
let recognizedText     = "";

// Latest landmarks from server [ [ {x,y}, … ], … ]
// These are already in display (possibly mirrored) coordinates.
let latestLandmarks    = [];
let latestTop3         = [];

// Hand landmark connections (matches Python CONNECTIONS list)
const CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17],
];

// -------------------------------------------------------------------------
// Mirror helper
// -------------------------------------------------------------------------
function isMirrorEnabled() {
  return toggleMirror ? toggleMirror.checked : true;
}

function isDebugEnabled() {
  return toggleDebug ? toggleDebug.checked : false;
}

// -------------------------------------------------------------------------
// Camera
// -------------------------------------------------------------------------
async function startCamera() {
  if (cameraRunning) return;

  setBadge("initialising");
  startBtn.disabled = true;

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();
  } catch (err) {
    showToast("Camera access denied: " + err.message);
    setBadge("inactive");
    startBtn.disabled = false;
    return;
  }

  cameraRunning = true;
  videoOffLabel.style.display = "none";
  setBadge("active");
  stopBtn.disabled = false;

  await fetch("/reset_session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: SESSION_ID }),
  }).catch(() => {});

  currentLetter    = "";
  pendingLetterVal = "";
  latestLandmarks  = [];
  latestTop3       = [];
  updatePredDisplay("", "Waiting for hand…");
  updateConfirmUI();
  setProgress(0);

  startRenderLoop();
  startPredictLoop();
}

function stopCamera() {
  cameraRunning = false;

  if (predictTimer) { clearInterval(predictTimer); predictTimer = null; }
  if (rafId)        { cancelAnimationFrame(rafId); rafId = null; }

  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  videoEl.srcObject = null;
  latestLandmarks  = [];
  latestTop3       = [];

  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  videoOffLabel.style.display = "";

  currentLetter    = "";
  pendingLetterVal = "";
  updatePredDisplay("", "Camera stopped");
  updateConfirmUI();
  setProgress(0);
  metricsText.textContent = "Hands: 0 | FPS: 0";
  updateDebugPanel(null);
  addLetterBtn.disabled = true;

  setBadge("inactive");
  startBtn.disabled = false;
  stopBtn.disabled  = true;
}

// -------------------------------------------------------------------------
// Render loop — video + landmark overlay at display frame rate
// -------------------------------------------------------------------------
function startRenderLoop() {
  function render(ts) {
    if (!cameraRunning) return;
    rafId = requestAnimationFrame(render);
    if (videoEl.readyState < 2) return;

    if (canvasEl.width  !== videoEl.videoWidth  ||
        canvasEl.height !== videoEl.videoHeight) {
      canvasEl.width  = videoEl.videoWidth  || 640;
      canvasEl.height = videoEl.videoHeight || 480;
    }

    // Mirror the canvas if mirror mode is on so the user sees a selfie view.
    // The blob sent to the server contains these mirrored pixels and
    // mirror_frame=true tells the server to flip back before MediaPipe.
    if (isMirrorEnabled()) {
      ctx.save();
      ctx.translate(canvasEl.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
      ctx.restore();
    } else {
      ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
    }

    drawLandmarks(latestLandmarks);

    // Client-side FPS
    frameCount++;
    if (ts - lastFrameTime >= 1000) {
      fps           = frameCount;
      frameCount    = 0;
      lastFrameTime = ts;
    }
  }
  rafId = requestAnimationFrame(render);
}

function drawLandmarks(handsArray) {
  if (!handsArray || handsArray.length === 0) return;
  const W = canvasEl.width;
  const H = canvasEl.height;

  handsArray.forEach((hand, hi) => {
    // Connections
    ctx.strokeStyle = "#00FF00";
    ctx.lineWidth   = 2;
    for (const [a, b] of CONNECTIONS) {
      if (!hand[a] || !hand[b]) continue;
      ctx.beginPath();
      ctx.moveTo(hand[a].x * W, hand[a].y * H);
      ctx.lineTo(hand[b].x * W, hand[b].y * H);
      ctx.stroke();
    }
    // Joints
    ctx.fillStyle = "#FF0000";
    for (const lm of hand) {
      ctx.beginPath();
      ctx.arc(lm.x * W, lm.y * H, 3, 0, 2 * Math.PI);
      ctx.fill();
    }

    // Debug: hand slot label (slot-0 = left-of-frame after mirroring, slot-1 = right)
    if (isDebugEnabled() && hand[0]) {
      const wx = hand[0].x * W;
      const wy = hand[0].y * H;
      ctx.font      = "bold 13px monospace";
      ctx.fillStyle = "#FACC15";
      ctx.fillText(`H${hi}`, wx + 4, wy - 6);
    }
  });
}

// -------------------------------------------------------------------------
// Prediction loop
// -------------------------------------------------------------------------
function startPredictLoop() {
  predictTimer = setInterval(runPredict, PREDICT_INTERVAL);
}

function runPredict() {
  if (!cameraRunning || predicting) return;
  if (videoEl.readyState < 2) return;

  // The canvas already contains the (possibly mirrored) frame.
  canvasEl.toBlob(async (blob) => {
    if (!blob) return;
    predicting = true;
    const t0 = performance.now();
    try {
      const b64  = await blobToBase64(blob);
      const body = {
        image:            b64,
        session_id:       SESSION_ID,
        auto_capture:     toggleAuto.checked,
        try_both_slots:   toggleSlots ? toggleSlots.checked : true,
        confirm_mode:     toggleConfirm.checked,
        hold_duration:    1.0,
        release_duration: 0.5,
        pending_letter:   pendingLetterVal,
        mirror_frame:     isMirrorEnabled(),   // NEW: tell server to flip back
      };

      const resp = await fetch("/predict", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(body),
      });

      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      lastPredictMs = Math.round(performance.now() - t0);
      handlePrediction(data);
    } catch (err) {
      console.warn("Predict error:", err);
    } finally {
      predicting = false;
    }
  }, "image/jpeg", JPEG_QUALITY);
}

// -------------------------------------------------------------------------
// Handle prediction response
// -------------------------------------------------------------------------
function handlePrediction(data) {
  latestLandmarks = data.landmarks || [];
  latestTop3      = data.top3      || [];
  currentLetter   = data.letter    || "";

  updatePredDisplay(currentLetter, data.status);

  metricsText.textContent =
    `Hands: ${data.hand_count} | FPS: ${fps}\nDecision margin: ${data.margin.toFixed(4)}`;

  setProgress(data.capture_progress || 0);

  if (data.auto_captured) {
    recognizedText += data.auto_captured;
    updateTextOutput();
  }

  if (data.pending_letter !== pendingLetterVal) {
    pendingLetterVal = data.pending_letter || "";
    updateConfirmUI();
  }

  addLetterBtn.disabled = !currentLetter;

  updateDebugPanel(data);
}

// -------------------------------------------------------------------------
// Debug panel
// -------------------------------------------------------------------------
function updateDebugPanel(data) {
  if (!debugPanel) return;
  const show = isDebugEnabled();
  debugPanel.style.display = show ? "" : "none";
  if (!show || !data) return;

  if (dbgRawLetter)   dbgRawLetter.textContent  = data.raw_letter  || "-";
  if (dbgRawMargin)   dbgRawMargin.textContent  = (data.raw_margin || 0).toFixed(4);
  if (dbgHandCount)   dbgHandCount.textContent  = data.hand_count  ?? "-";
  if (dbgFrameTime)   dbgFrameTime.textContent  = lastPredictMs + " ms";
  if (dbgMirrorStatus) dbgMirrorStatus.textContent = isMirrorEnabled() ? "ON" : "OFF";

  if (dbgTop3 && latestTop3.length) {
    dbgTop3.textContent = latestTop3
      .map(t => `${t.letter}: ${t.score.toFixed(3)}`)
      .join("  |  ");
  } else if (dbgTop3) {
    dbgTop3.textContent = "—";
  }
}

// -------------------------------------------------------------------------
// UI helpers
// -------------------------------------------------------------------------
function updatePredDisplay(letter, status) {
  predLetter.textContent = letter || "-";
  predLetter.classList.toggle("uncertain", !letter);
  predStatus.textContent = status || "";
}

function updateConfirmUI() {
  const hasPending = !!pendingLetterVal;
  pendingLetter.textContent = pendingLetterVal || "-";
  acceptBtn.disabled = !hasPending;
  rejectBtn.disabled = !hasPending;

  if (toggleConfirm.checked) {
    if (hasPending) {
      confirmStatusTxt.textContent = `Pending: ${pendingLetterVal}`;
      confirmStatusTxt.style.color = "#FACC15";
    } else {
      confirmStatusTxt.textContent = "Ready — hold sign 1s";
      confirmStatusTxt.style.color = "#94A3B8";
    }
  } else {
    confirmStatusTxt.textContent = "Confirmation: Off";
    confirmStatusTxt.style.color = "#64748B";
  }
}

function setProgress(value) {
  progressFill.style.width =
    (Math.min(1, Math.max(0, value)) * 100).toFixed(1) + "%";
}

function updateTextOutput() {
  textOutput.value = recognizedText;
  textOutput.scrollTop = textOutput.scrollHeight;
}

function setBadge(state) {
  cameraBadge.className = "camera-badge";
  if (state === "active") {
    cameraBadge.textContent = "● Camera Active";
    cameraBadge.classList.add("active");
  } else if (state === "initialising") {
    cameraBadge.textContent = "● Initialising Camera";
    cameraBadge.classList.add("initialising");
  } else {
    cameraBadge.textContent = "● Camera Inactive";
  }
}

// -------------------------------------------------------------------------
// Text action buttons
// -------------------------------------------------------------------------
function addLetterManually() {
  if (!currentLetter) return;
  recognizedText += currentLetter;
  updateTextOutput();
  fetch("/reset_session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: SESSION_ID }),
  }).catch(() => {});
}

function addSpace() {
  if (recognizedText && !recognizedText.endsWith(" ")) {
    recognizedText += " ";
    updateTextOutput();
  }
}

function backspace() {
  recognizedText = recognizedText.slice(0, -1);
  updateTextOutput();
}

function clearText() {
  recognizedText = "";
  updateTextOutput();
  fetch("/reset_session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: SESSION_ID }),
  }).catch(() => {});
}

function speakText() {
  const text = recognizedText.trim();
  if (!text) return;
  if (!("speechSynthesis" in window)) {
    showToast("Speech synthesis not supported in this browser.");
    return;
  }
  window.speechSynthesis.cancel();
  const utter   = new SpeechSynthesisUtterance(text);
  utter.rate    = 0.95;
  utter.pitch   = 1;
  window.speechSynthesis.speak(utter);
}

function acceptLetter() {
  if (!pendingLetterVal) return;
  recognizedText   += pendingLetterVal;
  pendingLetterVal  = "";
  updateTextOutput();
  updateConfirmUI();
  setProgress(0);
  showToast(`Accepted: ${recognizedText.slice(-1)}`);
}

function rejectLetter() {
  if (!pendingLetterVal) return;
  const rejected   = pendingLetterVal;
  pendingLetterVal = "";
  updateConfirmUI();
  setProgress(0);
  showToast(`Rejected: ${rejected}`);
}

// -------------------------------------------------------------------------
// Toggle callbacks
// -------------------------------------------------------------------------
if (toggleAuto) {
  toggleAuto.addEventListener("change", () => {
    fetch("/reset_session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID }),
    }).catch(() => {});
    setProgress(0);
  });
}

if (toggleConfirm) {
  toggleConfirm.addEventListener("change", () => {
    pendingLetterVal = "";
    fetch("/reset_session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID }),
    }).catch(() => {});
    setProgress(0);
    updateConfirmUI();
  });
}

if (toggleMirror) {
  toggleMirror.addEventListener("change", () => {
    // Session reset ensures the VIDEO-mode detector restarts cleanly
    // after a mirror flip (landmark positions change discontinuously).
    fetch("/reset_session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID }),
    }).catch(() => {});
    setProgress(0);
  });
}

if (toggleDebug) {
  toggleDebug.addEventListener("change", () => {
    if (debugPanel) {
      debugPanel.style.display = isDebugEnabled() ? "" : "none";
    }
  });
}

// -------------------------------------------------------------------------
// Keyboard shortcuts
// -------------------------------------------------------------------------
document.addEventListener("keydown", (e) => {
  if (e.target === textOutput) return;
  if (e.key === "Enter") { e.preventDefault(); addLetterManually(); }
  if (e.key === " ")     { e.preventDefault(); addSpace(); }
});

// -------------------------------------------------------------------------
// Toast
// -------------------------------------------------------------------------
let toastTimeout = null;
function showToast(msg, duration = 2500) {
  toast.textContent = msg;
  toast.classList.add("show");
  if (toastTimeout) clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => toast.classList.remove("show"), duration);
}

// -------------------------------------------------------------------------
// Utility
// -------------------------------------------------------------------------
function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader  = new FileReader();
    reader.onload  = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

// -------------------------------------------------------------------------
// Wire up event listeners
// -------------------------------------------------------------------------
startBtn.addEventListener("click",     startCamera);
stopBtn.addEventListener("click",      stopCamera);
addLetterBtn.addEventListener("click", addLetterManually);
btnSpace.addEventListener("click",     addSpace);
btnBackspace.addEventListener("click", backspace);
btnClear.addEventListener("click",     clearText);
btnSpeak.addEventListener("click",     speakText);
acceptBtn.addEventListener("click",    acceptLetter);
rejectBtn.addEventListener("click",    rejectLetter);

// -------------------------------------------------------------------------
// Initial UI state
// -------------------------------------------------------------------------
stopBtn.disabled      = true;
addLetterBtn.disabled = true;
acceptBtn.disabled    = true;
rejectBtn.disabled    = true;
if (debugPanel) debugPanel.style.display = "none";
updateConfirmUI();
