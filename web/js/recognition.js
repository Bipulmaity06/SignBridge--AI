/**
 * Real-time browser hand tracking via MediaPipe Tasks Vision (HandLandmarker)
 * + throttled (~15 RPS) FastAPI /predict inference + 10-frame majority smoothing
 * + 1.5s hold-to-append Word Builder + speechSynthesis TTS.
 */

import { API_BASE, showToast } from "/js/app.js";

const MP_VISION_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const MP_WASM_DIR =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MP_HAND_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const SMOOTHING_WINDOW = 10;
const MIN_VOTES = 3;
const PREDICT_INTERVAL_MS = 67; // ~15 requests per second max
const HOLD_DURATION_MS = 1500;
const CONF_RING_CIRC = 364.4; // 2 * pi * 58
const HOLD_RING_CIRC = 408.4; // 2 * pi * 65

let handLandmarker = null;
let mediaStream = null;
let isRunning = false;
let rafId = null;
let lastVideoTime = -1;
let lastPredictTime = 0;
let requestInFlight = false;
let lastFpsTime = performance.now();
let frameCounter = 0;

let confThreshold = 0.65;
const voteHistory = []; // Array of {label, confidence} | null
let candidateLabel = null;
let candidateStartMs = 0;
let lastDisplayedChar = null;

// DOM refs
const video = document.getElementById("webcamVideo");
const canvas = document.getElementById("landmarkCanvas");
const ctx = canvas?.getContext("2d");
const startBtn = document.getElementById("startCamBtn");
const stopBtn = document.getElementById("stopCamBtn");
const loadingOverlay = document.getElementById("camLoadingOverlay");
const stateOverlay = document.getElementById("camStateOverlay");
const stateTitle = document.getElementById("camStateTitle");
const stateDesc = document.getElementById("camStateDesc");
const fpsBadge = document.getElementById("fpsBadge");
const handBadge = document.getElementById("handBadge");
const confSlider = document.getElementById("confSlider");
const confSliderVal = document.getElementById("confSliderVal");

const predCharEl = document.getElementById("predChar");
const predConfTextEl = document.getElementById("predConfText");
const confRingEl = document.getElementById("confRingCircle");
const holdRingEl = document.getElementById("holdRingCircle");
const confBarFillEl = document.getElementById("confBarFill");
const holdPercentEl = document.getElementById("holdPercentText");
const top3ListEl = document.getElementById("top3List");
const backendBanner = document.getElementById("backendOfflineBanner");

const wordOutput = document.getElementById("wordOutput");

async function ensureHandLandmarker() {
  if (handLandmarker) return handLandmarker;
  loadingOverlay?.classList.remove("hidden");

  const visionPkg = await import(MP_VISION_URL);
  const { FilesetResolver, HandLandmarker } = visionPkg;
  const vision = await FilesetResolver.forVisionTasks(MP_WASM_DIR);

  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MP_HAND_MODEL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
    });
  } catch {
    // Fallback to CPU delegate if WebGL/GPU delegate is unavailable
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MP_HAND_MODEL, delegate: "CPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
    });
  } finally {
    loadingOverlay?.classList.add("hidden");
  }
  return handLandmarker;
}

function drawSkeleton(landmarksList) {
  if (!ctx || !canvas) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarksList || !landmarksList.length) return;

  for (const hand of landmarksList) {
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(34, 211, 238, 0.85)";
    for (const [a, b] of HAND_CONNECTIONS) {
      const p1 = hand[a];
      const p2 = hand[b];
      ctx.beginPath();
      ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
      ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
      ctx.stroke();
    }

    for (let i = 0; i < hand.length; i++) {
      const pt = hand[i];
      ctx.beginPath();
      ctx.arc(pt.x * canvas.width, pt.y * canvas.height, i === 0 ? 5.5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? "#22d3ee" : "#a78bfa";
      ctx.fill();
      ctx.strokeStyle = "#070b14";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }
}

function pushVote(entry) {
  voteHistory.push(entry);
  if (voteHistory.length > SMOOTHING_WINDOW) {
    voteHistory.shift();
  }
}

function getSmoothedPrediction() {
  const valid = voteHistory.filter((item) => item !== null);
  if (valid.length < MIN_VOTES) return { label: null, confidence: 0 };

  const counts = new Map();
  for (const item of valid) {
    counts.set(item.label, (counts.get(item.label) || 0) + 1);
  }
  let bestLabel = null;
  let bestCount = 0;
  for (const [lbl, cnt] of counts.entries()) {
    if (cnt > bestCount) {
      bestLabel = lbl;
      bestCount = cnt;
    }
  }
  if (!bestLabel || bestCount < MIN_VOTES) return { label: null, confidence: 0 };

  const confs = valid.filter((v) => v.label === bestLabel).map((v) => v.confidence);
  const avgConf = confs.reduce((a, b) => a + b, 0) / confs.length;
  return { label: bestLabel, confidence: avgConf };
}

function updateTop3UI(top3) {
  if (!top3ListEl) return;
  if (!top3 || !top3.length) {
    top3ListEl.innerHTML = `<span style="font-size:0.85rem;color:var(--text-muted)">Show a hand sign to see top candidates.</span>`;
    return;
  }
  top3ListEl.innerHTML = top3
    .map(
      (item) => `
      <div class="top3-row">
        <span class="top3-lbl">${item.label}</span>
        <div class="top3-bar-track">
          <div class="top3-bar-fill" style="width:${(item.confidence * 100).toFixed(1)}%"></div>
        </div>
        <span class="top3-pct">${(item.confidence * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

function updatePredictionUI(label, confidence, holdProgress, handDetected) {
  if (predCharEl) {
    const nextChar = label || "—";
    if (nextChar !== lastDisplayedChar) {
      predCharEl.textContent = nextChar;
      predCharEl.classList.remove("pop");
      void predCharEl.offsetWidth;
      predCharEl.classList.add("pop");
      lastDisplayedChar = nextChar;
    }
  }
  const pct = Math.max(0, Math.min(1, confidence));
  if (predConfTextEl) predConfTextEl.textContent = `${(pct * 100).toFixed(1)}%`;
  if (confBarFillEl) confBarFillEl.style.width = `${(pct * 100).toFixed(1)}%`;
  if (confRingEl) {
    confRingEl.style.strokeDashoffset = String(CONF_RING_CIRC * (1 - pct));
  }

  const holdClamped = Math.max(0, Math.min(1, holdProgress));
  if (holdRingEl) {
    holdRingEl.style.strokeDashoffset = String(HOLD_RING_CIRC * (1 - holdClamped));
  }
  if (holdPercentEl) {
    holdPercentEl.textContent = `${Math.round(holdClamped * 100)}%`;
  }

  window.dispatchEvent(
    new CustomEvent("asl:prediction", {
      detail: { label, confidence: pct, handDetected },
    })
  );
}

async function sendLandmarksForPrediction(landmarksList, nowMs) {
  if (requestInFlight || nowMs - lastPredictTime < PREDICT_INTERVAL_MS) return;
  lastPredictTime = nowMs;
  requestInFlight = true;

  try {
    const payload = {
      hands: landmarksList.slice(0, 2).map((hand) =>
        hand.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z ?? 0 }))
      ),
    };

    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    backendBanner?.classList.add("hidden");
    const data = await res.json();

    updateTop3UI(data.top3 || []);
    if (data.label && data.confidence >= confThreshold) {
      pushVote({ label: data.label, confidence: data.confidence });
    } else {
      pushVote(null);
    }
  } catch {
    backendBanner?.classList.remove("hidden");
    pushVote(null);
  } finally {
    requestInFlight = false;
  }
}

function processHoldBuilder(smoothedLabel, nowMs) {
  if (!smoothedLabel) {
    candidateLabel = null;
    candidateStartMs = nowMs;
    return 0;
  }
  if (smoothedLabel !== candidateLabel) {
    candidateLabel = smoothedLabel;
    candidateStartMs = nowMs;
    return 0;
  }

  const elapsed = nowMs - candidateStartMs;
  const progress = Math.min(1, elapsed / HOLD_DURATION_MS);
  if (elapsed >= HOLD_DURATION_MS) {
    if (wordOutput) {
      wordOutput.value += smoothedLabel;
    }
    candidateStartMs = nowMs;
    return 0;
  }
  return progress;
}

function detectionLoop() {
  if (!isRunning || !video || !handLandmarker) return;

  const nowMs = performance.now();
  frameCounter += 1;
  if (nowMs - lastFpsTime >= 500) {
    const fps = (frameCounter * 1000) / (nowMs - lastFpsTime);
    if (fpsBadge) fpsBadge.textContent = `${fps.toFixed(0)} FPS`;
    frameCounter = 0;
    lastFpsTime = nowMs;
  }

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
    }

    const results = handLandmarker.detectForVideo(video, nowMs);
    const hands = results?.landmarks || [];
    const handDetected = hands.length > 0;

    drawSkeleton(hands);

    if (handDetected) {
      if (handBadge) {
        handBadge.textContent = `${hands.length} Hand${hands.length > 1 ? "s" : ""} Tracked`;
        handBadge.classList.remove("badge-muted");
      }
      sendLandmarksForPrediction(hands, nowMs);
    } else {
      if (handBadge) {
        handBadge.textContent = "No Hand Detected";
        handBadge.classList.add("badge-muted");
      }
      pushVote(null);
      updateTop3UI([]);
    }

    const smoothed = getSmoothedPrediction();
    const holdProgress = processHoldBuilder(smoothed.label, nowMs);
    updatePredictionUI(smoothed.label, smoothed.confidence, holdProgress, handDetected);
  }

  rafId = requestAnimationFrame(detectionLoop);
}

export async function startCamera() {
  if (isRunning) return;
  try {
    stateOverlay?.classList.add("hidden");
    await ensureHandLandmarker();

    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });

    video.srcObject = mediaStream;
    await video.play();

    isRunning = true;
    startBtn?.classList.add("hidden");
    stopBtn?.classList.remove("hidden");
    if (handBadge) handBadge.textContent = "Searching…";
    showToast("Camera started — tracking landmarks locally");
    rafId = requestAnimationFrame(detectionLoop);
  } catch (err) {
    stateOverlay?.classList.remove("hidden");
    const denied = err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError";
    if (stateTitle) {
      stateTitle.textContent = denied ? "Camera Permission Denied" : "Camera Unavailable";
    }
    if (stateDesc) {
      stateDesc.textContent = denied
        ? "Please allow camera access in your browser address bar and click Start Camera again."
        : `Could not access webcam (${err?.message || "device error"}).`;
    }
    showToast(denied ? "Camera permission denied" : "Could not start camera");
  }
}

export function stopCamera() {
  isRunning = false;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;

  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (video) video.srcObject = null;
  if (ctx && canvas) ctx.clearRect(0, 0, canvas.width, canvas.height);

  voteHistory.length = 0;
  candidateLabel = null;
  startBtn?.classList.remove("hidden");
  stopBtn?.classList.add("hidden");
  stateOverlay?.classList.remove("hidden");
  if (stateTitle) stateTitle.textContent = "Camera Stopped";
  if (stateDesc) stateDesc.textContent = "Click Start Camera whenever you are ready to sign again.";
  if (fpsBadge) fpsBadge.textContent = "0 FPS";
  if (handBadge) {
    handBadge.textContent = "Camera Off";
    handBadge.classList.add("badge-muted");
  }
  updatePredictionUI(null, 0, 0, false);
}

function initControls() {
  startBtn?.addEventListener("click", startCamera);
  stopBtn?.addEventListener("click", stopCamera);

  confSlider?.addEventListener("input", (e) => {
    confThreshold = parseFloat(e.target.value);
    if (confSliderVal) confSliderVal.textContent = `${Math.round(confThreshold * 100)}%`;
  });

  document.getElementById("wbSpaceBtn")?.addEventListener("click", () => {
    if (wordOutput) wordOutput.value += " ";
  });

  document.getElementById("wbBackBtn")?.addEventListener("click", () => {
    if (wordOutput) wordOutput.value = wordOutput.value.slice(0, -1);
  });

  document.getElementById("wbClearBtn")?.addEventListener("click", () => {
    if (wordOutput) wordOutput.value = "";
    showToast("Cleared built text");
  });

  document.getElementById("wbCopyBtn")?.addEventListener("click", async () => {
    const text = wordOutput?.value || "";
    if (!text) {
      showToast("Nothing to copy yet");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      showToast("Copied text to clipboard");
    } catch {
      showToast("Clipboard permission unavailable");
    }
  });

  document.getElementById("wbSpeakBtn")?.addEventListener("click", () => {
    const text = wordOutput?.value.trim() || "";
    if (!text) {
      showToast("Word builder is empty");
      return;
    }
    if (!("speechSynthesis" in window)) {
      showToast("Browser speechSynthesis not supported");
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 0.95;
    window.speechSynthesis.speak(utterance);
  });

  window.addEventListener("asl:request-camera", () => {
    if (!isRunning) startCamera();
  });
}

document.addEventListener("DOMContentLoaded", initControls);
