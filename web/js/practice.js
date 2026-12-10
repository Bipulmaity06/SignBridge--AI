/**
 * Gamified Practice Mode: random sign challenges, difficulty selector
 * (letters / digits / mixed), 60s timer, score, streak & localStorage best-streak,
 * and celebration confetti on match.
 */

import { launchConfetti } from "/js/animations.js";
import { SIGN_LIBRARY, showToast } from "/js/app.js";

const BEST_STREAK_KEY = "signpulse_best_streak";
const ROUND_DURATION_SEC = 60;

const difficultyEl = document.getElementById("practiceDifficulty");
const startBtn = document.getElementById("practiceStartBtn");
const skipBtn = document.getElementById("practiceSkipBtn");
const hintBtn = document.getElementById("practiceHintBtn");
const hintBox = document.getElementById("practiceHintBox");
const hintImg = document.getElementById("practiceHintImg");
const hintDesc = document.getElementById("practiceHintDesc");

const targetCharEl = document.getElementById("practiceTargetChar");
const promptTextEl = document.getElementById("practicePromptText");
const detectedEl = document.getElementById("practiceDetected");
const statusEl = document.getElementById("practiceStatus");
const scoreEl = document.getElementById("practiceScore");
const streakEl = document.getElementById("practiceStreak");
const bestEl = document.getElementById("practiceBest");
const timerEl = document.getElementById("practiceTimer");

let active = false;
let score = 0;
let streak = 0;
let bestStreak = parseInt(localStorage.getItem(BEST_STREAK_KEY) || "0", 10);
let timeLeft = ROUND_DURATION_SEC;
let timerInterval = null;
let currentTarget = null;
let matchCooldown = false;

function getPool() {
  const mode = difficultyEl?.value || "mixed";
  if (mode === "letters") return SIGN_LIBRARY.filter((s) => s.category === "letter");
  if (mode === "digits") return SIGN_LIBRARY.filter((s) => s.category === "digit");
  return SIGN_LIBRARY;
}

function pickNextTarget() {
  const pool = getPool();
  let next = pool[Math.floor(Math.random() * pool.length)];
  if (pool.length > 1 && currentTarget && next.label === currentTarget.label) {
    next = pool[(pool.indexOf(next) + 1) % pool.length];
  }
  currentTarget = next;
  if (targetCharEl) targetCharEl.textContent = next.label;
  if (hintImg) hintImg.src = `/assets/signs/${next.label}.jpg`;
  if (hintDesc) hintDesc.textContent = next.desc;
  if (statusEl) statusEl.textContent = "Show this sign to your camera!";
}

function renderStats() {
  if (scoreEl) scoreEl.textContent = String(score);
  if (streakEl) streakEl.textContent = `${streak} 🔥`;
  if (bestEl) bestEl.textContent = `${bestStreak} 🏆`;
  if (timerEl) timerEl.textContent = `${timeLeft}s`;
}

function endRound() {
  active = false;
  clearInterval(timerInterval);
  timerInterval = null;
  if (skipBtn) skipBtn.disabled = true;
  if (startBtn) startBtn.textContent = "Play Again";
  if (statusEl) statusEl.textContent = `Time's up! Final score: ${score}`;
  if (promptTextEl) {
    promptTextEl.textContent = `Round complete — you scored ${score} with a best streak of ${bestStreak}.`;
  }
  showToast(`Practice round finished! Score: ${score}`);
}

function startRound() {
  active = true;
  score = 0;
  streak = 0;
  timeLeft = ROUND_DURATION_SEC;
  matchCooldown = false;

  // Automatically offer to turn on webcam if not running
  window.dispatchEvent(new CustomEvent("asl:request-camera"));

  pickNextTarget();
  renderStats();

  if (skipBtn) skipBtn.disabled = false;
  if (startBtn) startBtn.textContent = "Restart Round";
  if (promptTextEl) promptTextEl.textContent = "Match the sign above before the timer hits zero!";

  clearInterval(timerInterval);
  timerInterval = setInterval(() => {
    timeLeft -= 1;
    renderStats();
    if (timeLeft <= 0) {
      endRound();
    }
  }, 1000);
}

function handleMatch() {
  if (!active || matchCooldown) return;
  matchCooldown = true;

  score += 10 + streak * 2;
  streak += 1;
  if (streak > bestStreak) {
    bestStreak = streak;
    localStorage.setItem(BEST_STREAK_KEY, String(bestStreak));
  }
  renderStats();
  launchConfetti();
  if (statusEl) statusEl.textContent = `Matched "${currentTarget.label}"! +points 🎉`;
  showToast(`Nice! Matched "${currentTarget.label}" (Streak ${streak})`);

  setTimeout(() => {
    matchCooldown = false;
    if (active) pickNextTarget();
  }, 850);
}

function initPractice() {
  renderStats();

  startBtn?.addEventListener("click", startRound);

  skipBtn?.addEventListener("click", () => {
    if (!active) return;
    streak = 0;
    renderStats();
    pickNextTarget();
    showToast("Skipped sign — streak reset");
  });

  hintBtn?.addEventListener("click", () => {
    if (!hintBox) return;
    const isHidden = hintBox.classList.toggle("hidden");
    hintBtn.textContent = isHidden ? "Show Hand Tip" : "Hide Hand Tip";
  });

  difficultyEl?.addEventListener("change", () => {
    if (active) pickNextTarget();
  });

  window.addEventListener("asl:prediction", (e) => {
    const { label, confidence, handDetected } = e.detail || {};
    if (detectedEl) {
      detectedEl.textContent = label
        ? `${label} (${(confidence * 100).toFixed(0)}%)`
        : handDetected
        ? "Detecting…"
        : "No hand";
    }
    if (active && currentTarget && label === currentTarget.label && !matchCooldown) {
      handleMatch();
    }
  });
}

document.addEventListener("DOMContentLoaded", initPractice);
