/**
 * Core application controller: theme toggle, navigation, backend /health check,
 * toast notifications, and searchable 36-sign library with flip cards.
 */

export const SIGN_LIBRARY = [
  // Digits 0-9
  { label: "0", category: "digit", desc: "Form a closed 'O' ring by curving all four fingertips to touch the thumb tip." },
  { label: "1", category: "digit", desc: "Extend only the index finger straight up; curl middle, ring, and pinky fingers under the thumb." },
  { label: "2", category: "digit", desc: "Extend index and middle fingers in a clean 'V' shape; keep ring and pinky tucked." },
  { label: "3", category: "digit", desc: "Extend thumb, index, and middle fingers upward while curling ring and pinky into the palm." },
  { label: "4", category: "digit", desc: "Extend all four fingers straight up together while folding the thumb across the palm." },
  { label: "5", category: "digit", desc: "Open hand with all five fingers and thumb spread wide, palm facing forward." },
  { label: "6", category: "digit", desc: "Extend index, middle, and ring fingers; touch the pinky tip to the thumb tip." },
  { label: "7", category: "digit", desc: "Extend index, middle, and pinky fingers; touch the ring fingertip to the thumb tip." },
  { label: "8", category: "digit", desc: "Extend index, ring, and pinky fingers; touch the middle fingertip to the thumb tip." },
  { label: "9", category: "digit", desc: "Touch index fingertip to thumb tip to form a circle while extending middle, ring, and pinky." },

  // Letters A-Z
  { label: "A", category: "letter", desc: "Closed fist with fingers curled into the palm and the thumb resting upright against the side of the index finger." },
  { label: "B", category: "letter", desc: "Four fingers extended straight and pressed together; thumb folded neatly across the palm." },
  { label: "C", category: "letter", desc: "Curve all four fingers and thumb into a wide, open 'C' arc facing sideways." },
  { label: "D", category: "letter", desc: "Point index finger straight up while touching middle, ring, and pinky tips to the thumb in a loop." },
  { label: "E", category: "letter", desc: "Curl all four fingertips down to rest over the folded thumb like a compact claw." },
  { label: "F", category: "letter", desc: "Pinch index tip and thumb tip together in a circle while middle, ring, and pinky stand straight up." },
  { label: "G", category: "letter", desc: "Point index finger and thumb horizontally to the side parallel to each other; curl remaining fingers." },
  { label: "H", category: "letter", desc: "Extend index and middle fingers together horizontally sideways; tuck thumb, ring, and pinky." },
  { label: "I", category: "letter", desc: "Make a closed fist and extend only the pinky finger straight upward." },
  { label: "J", category: "letter", desc: "Start with the 'I' pinky-up fist and trace a 'J' hook; static classifiers track the hold pose." },
  { label: "K", category: "letter", desc: "Extend index and middle fingers in a 'V' and wedge the thumb tip between their base knuckles." },
  { label: "L", category: "letter", desc: "Extend index finger straight up and thumb outward at 90 degrees to form an 'L'." },
  { label: "M", category: "letter", desc: "Tuck the thumb beneath the index, middle, and ring fingers draped forward in a fist." },
  { label: "N", category: "letter", desc: "Tuck the thumb beneath only the index and middle fingers draped forward over it." },
  { label: "O", category: "letter", desc: "Curve all fingers together to meet the thumb tip, forming an oval 'O' shape." },
  { label: "P", category: "letter", desc: "Form the 'K' handshape tilted downward so the middle finger points toward the floor." },
  { label: "Q", category: "letter", desc: "Form the 'G' index-and-thumb pinch pointed downward toward the ground." },
  { label: "R", category: "letter", desc: "Extend index and middle fingers upward and cross the middle finger over the index finger." },
  { label: "S", category: "letter", desc: "Make a tight fist with the thumb wrapped horizontally across the front of the curled fingers." },
  { label: "T", category: "letter", desc: "Make a fist and poke the thumb tip forward between the index and middle fingers." },
  { label: "U", category: "letter", desc: "Extend index and middle fingers straight up pressed tightly side-by-side." },
  { label: "V", category: "letter", desc: "Extend index and middle fingers upward and spread them apart into a 'V'." },
  { label: "W", category: "letter", desc: "Extend index, middle, and ring fingers upward and spread; thumb holds the pinky down." },
  { label: "X", category: "letter", desc: "Make a fist and raise the index finger bent into a tight hook shape." },
  { label: "Y", category: "letter", desc: "Extend both the thumb and pinky outward while curling the middle three fingers." },
  { label: "Z", category: "letter", desc: "Point the index finger forward/up to trace a 'Z' in the air; static classifiers detect the hold pose." },
];

export const API_BASE = "";

export function showToast(message, durationMs = 2600) {
  const container = document.getElementById("toastContainer");
  if (!container) return;
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateY(8px)";
    setTimeout(() => toast.remove(), 220);
  }, durationMs);
}

function initTheme() {
  const root = document.documentElement;
  const toggleBtn = document.getElementById("themeToggle");
  const icon = document.getElementById("themeIcon");
  const saved = localStorage.getItem("signpulse_theme") || "dark";

  const applyTheme = (theme) => {
    root.setAttribute("data-theme", theme);
    if (icon) icon.textContent = theme === "dark" ? "☀️" : "🌙";
    localStorage.setItem("signpulse_theme", theme);
  };
  applyTheme(saved);

  toggleBtn?.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    showToast(`Switched to ${next} theme`);
  });
}

function initMobileMenu() {
  const btn = document.getElementById("mobileMenuBtn");
  const nav = document.getElementById("navLinks");
  if (!btn || !nav) return;

  btn.addEventListener("click", () => {
    const isOpen = nav.classList.toggle("open");
    btn.setAttribute("aria-expanded", String(isOpen));
  });

  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("open");
      btn.setAttribute("aria-expanded", "false");
    });
  });
}

export async function checkBackendHealth() {
  const pill = document.getElementById("apiStatusPill");
  const statusText = pill?.querySelector(".status-text");
  const banner = document.getElementById("backendOfflineBanner");

  try {
    const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    pill?.classList.remove("status-loading", "status-offline");
    pill?.classList.add("status-online");
    if (statusText) {
      const pct = data.test_accuracy ? ` (${(data.test_accuracy * 100).toFixed(1)}%)` : "";
      statusText.textContent = `${data.model || "API"} Online${pct}`;
    }
    banner?.classList.add("hidden");
    return true;
  } catch {
    pill?.classList.remove("status-loading", "status-online");
    pill?.classList.add("status-offline");
    if (statusText) statusText.textContent = "Backend Offline";
    banner?.classList.remove("hidden");
    return false;
  }
}

function renderSignLibrary() {
  const grid = document.getElementById("libraryGrid");
  const searchInput = document.getElementById("librarySearch");
  const filterButtons = document.querySelectorAll(".filter-pill");
  if (!grid) return;

  let activeFilter = "all";
  let query = "";

  function draw() {
    const q = query.trim().toLowerCase();
    const items = SIGN_LIBRARY.filter((item) => {
      const matchesCat = activeFilter === "all" || item.category === activeFilter;
      const matchesQuery =
        !q ||
        item.label.toLowerCase().includes(q) ||
        item.desc.toLowerCase().includes(q) ||
        item.category.includes(q);
      return matchesCat && matchesQuery;
    });

    grid.innerHTML = "";
    if (!items.length) {
      grid.innerHTML = `<p style="grid-column: 1/-1; text-align:center; color: var(--text-secondary);">No matching signs found.</p>`;
      return;
    }

    for (const item of items) {
      const card = document.createElement("div");
      card.className = "flip-card";
      card.setAttribute("role", "button");
      card.setAttribute("tabindex", "0");
      card.setAttribute("aria-label", `ASL sign ${item.label}. Press Enter or click to flip.`);
      card.setAttribute("aria-pressed", "false");

      card.innerHTML = `
        <div class="flip-card-inner">
          <div class="flip-face flip-front">
            <span class="sign-badge">${item.label}</span>
            <img src="/assets/signs/${item.label}.jpg" alt="ASL sign ${item.label}" loading="lazy" />
            <span class="flip-hint">Click or Enter to flip</span>
          </div>
          <div class="flip-face flip-back">
            <h4>Sign "${item.label}"</h4>
            <p>${item.desc}</p>
            <span class="flip-hint">${item.category === "digit" ? "Digit 0–9" : "Letter A–Z"} • Click to return</span>
          </div>
        </div>
      `;

      const toggleFlip = () => {
        const flipped = card.classList.toggle("is-flipped");
        card.setAttribute("aria-pressed", String(flipped));
      };

      card.addEventListener("click", toggleFlip);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggleFlip();
        }
      });

      grid.appendChild(card);
    }
  }

  searchInput?.addEventListener("input", (e) => {
    query = e.target.value;
    draw();
  });

  filterButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      filterButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.filter || "all";
      draw();
    });
  });

  draw();
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initMobileMenu();
  renderSignLibrary();
  checkBackendHealth();
  setInterval(checkBackendHealth, 15000);
});
