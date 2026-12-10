/**
 * Visual animations: 3D-style floating hand/landmark particle canvas,
 * scroll-reveal observer, stat counters, cursor glow, and confetti burst.
 */

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Canonical 21-point hand skeleton topology (normalized 3D coordinates around palm)
const HAND_TEMPLATE = [
  [0, 0.9, 0],        // 0: Wrist
  [-0.35, 0.65, 0.1], // 1: Thumb CMC
  [-0.6, 0.35, 0.15], // 2: Thumb MCP
  [-0.78, 0.05, 0.2], // 3: Thumb IP
  [-0.92, -0.2, 0.25],// 4: Thumb Tip
  [-0.32, 0.12, 0],   // 5: Index MCP
  [-0.38, -0.32, 0],  // 6: Index PIP
  [-0.4, -0.62, 0],   // 7: Index DIP
  [-0.42, -0.88, 0],  // 8: Index Tip
  [-0.08, 0.06, -0.02],// 9: Middle MCP
  [-0.08, -0.42, -0.02],// 10: Middle PIP
  [-0.08, -0.74, -0.02],// 11: Middle DIP
  [-0.08, -1.0, -0.02], // 12: Middle Tip
  [0.16, 0.12, -0.04], // 13: Ring MCP
  [0.2, -0.34, -0.04], // 14: Ring PIP
  [0.22, -0.64, -0.04],// 15: Ring DIP
  [0.24, -0.88, -0.04],// 16: Ring Tip
  [0.4, 0.24, -0.06],  // 17: Pinky MCP
  [0.48, -0.14, -0.06],// 18: Pinky PIP
  [0.54, -0.38, -0.06],// 19: Pinky DIP
  [0.58, -0.58, -0.06] // 20: Pinky Tip
];

const HAND_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17]
];

function initHeroParticles() {
  const canvas = document.getElementById("heroCanvas");
  if (!canvas || prefersReducedMotion) return;
  const ctx = canvas.getContext("2d");

  let width = 0;
  let height = 0;
  const resize = () => {
    width = canvas.width = canvas.offsetWidth;
    height = canvas.height = canvas.offsetHeight;
  };
  resize();
  window.addEventListener("resize", resize);

  // Ambient floating particles
  const particles = Array.from({ length: 48 }, () => ({
    x: Math.random(),
    y: Math.random(),
    r: 1.2 + Math.random() * 2.2,
    vx: (Math.random() - 0.5) * 0.00025,
    vy: (Math.random() - 0.5) * 0.00025,
    hue: Math.random() > 0.5 ? "34, 211, 238" : "167, 139, 250",
  }));

  // Two floating 3D-projected hand constellations
  const hands = [
    { cx: 0.16, cy: 0.45, scale: 120, speed: 0.45, phase: 0 },
    { cx: 0.84, cy: 0.52, scale: 135, speed: -0.38, phase: 1.8 },
  ];

  let t = 0;
  function frame() {
    ctx.clearRect(0, 0, width, height);
    t += 0.012;

    // Draw ambient particles
    for (const p of particles) {
      p.x = (p.x + p.vx + 1) % 1;
      p.y = (p.y + p.vy + 1) % 1;
      ctx.beginPath();
      ctx.arc(p.x * width, p.y * height, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${p.hue}, 0.45)`;
      ctx.fill();
    }

    // Draw 3D rotating hand landmark constellations
    for (const h of hands) {
      if (width < 760 && h.cx < 0.5) continue;
      const angleY = t * h.speed + h.phase;
      const angleX = Math.sin(t * 0.6 + h.phase) * 0.25;
      const cosY = Math.cos(angleY);
      const sinY = Math.sin(angleY);
      const cosX = Math.cos(angleX);
      const sinX = Math.sin(angleX);
      const bobY = Math.sin(t * 1.1 + h.phase) * 14;

      const projected = HAND_TEMPLATE.map(([x, y, z]) => {
        const x1 = x * cosY - z * sinY;
        const z1 = x * sinY + z * cosY;
        const y2 = y * cosX - z1 * sinX;
        const z2 = y * sinX + z1 * cosX;
        const depth = 2.6 / (2.6 + z2);
        return {
          px: h.cx * width + x1 * h.scale * depth,
          py: h.cy * height + bobY + y2 * h.scale * depth,
          depth,
        };
      });

      ctx.lineWidth = 1.4;
      ctx.strokeStyle = "rgba(34, 211, 238, 0.26)";
      for (const [a, b] of HAND_EDGES) {
        ctx.beginPath();
        ctx.moveTo(projected[a].px, projected[a].py);
        ctx.lineTo(projected[b].px, projected[b].py);
        ctx.stroke();
      }

      for (const pt of projected) {
        ctx.beginPath();
        ctx.arc(pt.px, pt.py, 2.8 * pt.depth, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(167, 139, 250, 0.72)";
        ctx.fill();
      }
    }

    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function initScrollReveal() {
  const els = document.querySelectorAll(".reveal");
  if (prefersReducedMotion || !("IntersectionObserver" in window)) {
    els.forEach((el) => el.classList.add("is-visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      }
    },
    { threshold: 0.12 }
  );
  els.forEach((el) => observer.observe(el));
}

function initCounters() {
  const counters = document.querySelectorAll(".stat-value[data-count]");
  counters.forEach((el) => {
    const target = parseFloat(el.dataset.count || "0");
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    const suffix = el.dataset.suffix || "";

    if (prefersReducedMotion) {
      el.textContent = `${target.toFixed(decimals)}${suffix}`;
      return;
    }

    const duration = 1100;
    const start = performance.now();
    function tick(now) {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = `${(target * eased).toFixed(decimals)}${suffix}`;
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });
}

function initCursorGlow() {
  const glow = document.getElementById("cursorGlow");
  if (!glow || prefersReducedMotion) return;

  window.addEventListener(
    "pointermove",
    (e) => {
      glow.style.left = `${e.clientX}px`;
      glow.style.top = `${e.clientY}px`;
    },
    { passive: true }
  );
}

/**
 * Trigger a celebratory confetti burst over the viewport.
 */
export function launchConfetti() {
  if (prefersReducedMotion) return;
  const canvas = document.getElementById("confettiCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;

  const colors = ["#22d3ee", "#a78bfa", "#10b981", "#f59e0b", "#f472b6"];
  const pieces = Array.from({ length: 95 }, () => ({
    x: canvas.width * (0.3 + Math.random() * 0.4),
    y: canvas.height * 0.45,
    vx: (Math.random() - 0.5) * 14,
    vy: -6 - Math.random() * 11,
    size: 5 + Math.random() * 6,
    rot: Math.random() * Math.PI * 2,
    vrot: (Math.random() - 0.5) * 0.25,
    color: colors[Math.floor(Math.random() * colors.length)],
    life: 1.0,
  }));

  function step() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    let alive = false;
    for (const p of pieces) {
      p.x += p.vx;
      p.y += p.vy;
      p.vy += 0.35; // gravity
      p.rot += p.vrot;
      p.life -= 0.014;
      if (p.life > 0) {
        alive = true;
        ctx.save();
        ctx.globalAlpha = Math.max(0, p.life);
        ctx.translate(p.x, p.y);
        ctx.rotate(p.rot);
        ctx.fillStyle = p.color;
        ctx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size * 0.6);
        ctx.restore();
      }
    }
    if (alive) {
      requestAnimationFrame(step);
    } else {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }
  requestAnimationFrame(step);
}

document.addEventListener("DOMContentLoaded", () => {
  initHeroParticles();
  initScrollReveal();
  initCounters();
  initCursorGlow();
});
