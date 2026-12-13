/**
 * TruthLens AI - Shared Frontend API Client & UI Utilities
 * Handles authentication tokens, API requests, sidebar navigation,
 * model readiness indicator, toast messages, and report downloads.
 */

const TruthLens = (() => {
  const TOKEN_KEY = "truthlens_token";
  const USER_KEY = "truthlens_user";

  const API_BASE =
    window.location.protocol === "file:" ||
    (window.location.port && window.location.port !== "5000")
      ? "http://127.0.0.1:5000"
      : "";

  function getToken() {
    return localStorage.getItem(TOKEN_KEY) || "";
  }

  function getUser() {
    try {
      const raw = localStorage.getItem(USER_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function setSession(token, user) {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    if (user) localStorage.setItem(USER_KEY, JSON.stringify(user));
  }

  function clearSession() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  }

  function getInitials(name) {
    if (!name) return "TL";
    const parts = name.trim().split(/\s+/);
    return ((parts[0]?.[0] || "") + (parts[1]?.[0] || "")).toUpperCase() || "TL";
  }

  async function apiFetch(path, options = {}) {
    const headers = new Headers(options.headers || {});
    const token = getToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
    });

    let data = {};
    const contentType = res.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      data = await res.json();
    } else {
      const text = await res.text();
      data = { message: text };
    }

    if (res.status === 401 && !options.skipAuthRedirect) {
      clearSession();
      window.location.href = "login.html";
      throw new Error(data.error || "Session expired. Please log in.");
    }

    if (!res.ok) {
      const errMsg = data.details ? `${data.error} (${data.details})` : data.error || "Request failed.";
      throw new Error(errMsg);
    }

    return data;
  }

  async function requireAuth() {
    const token = getToken();
    if (!token) {
      window.location.href = "login.html";
      return null;
    }
    try {
      const data = await apiFetch("/api/auth/me");
      setSession(token, data.user);
      return data.user;
    } catch {
      clearSession();
      window.location.href = "login.html";
      return null;
    }
  }

  async function logout() {
    try {
      if (getToken()) {
        await apiFetch("/api/auth/logout", { method: "POST", skipAuthRedirect: true });
      }
    } catch {
      // Ignore network errors on logout
    }
    clearSession();
    window.location.href = "login.html";
  }

  function showToast(message, type = "info") {
    let container = document.getElementById("toastContainer");
    if (!container) {
      container = document.createElement("div");
      container.id = "toastContainer";
      container.className = "toast-container";
      document.body.appendChild(container);
    }
    const toast = document.createElement("div");
    toast.className = "toast";
    if (type === "error") toast.style.borderColor = "rgba(244,63,94,0.6)";
    if (type === "success") toast.style.borderColor = "rgba(16,185,129,0.6)";
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 3800);
  }

  function verdictBadgeClass(verdict) {
    if (verdict === "AI Generated") return "badge-ai";
    if (verdict === "Real / Original") return "badge-real";
    if (verdict === "Possibly Manipulated") return "badge-manipulated";
    return "badge-uncertain";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatDate(iso) {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  }

  function downloadReport(detectionId, format = "txt") {
    const token = getToken();
    if (!token) return;
    const url = `${API_BASE}/api/report/${detectionId}?format=${encodeURIComponent(
      format
    )}&token=${encodeURIComponent(token)}`;
    const link = document.createElement("a");
    link.href = url;
    link.target = "_blank";
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function setupPasswordToggles() {
    document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-toggle-password");
        const input = document.getElementById(targetId);
        if (!input) return;
        const isHidden = input.type === "password";
        input.type = isHidden ? "text" : "password";
        btn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
        btn.innerHTML = isHidden
          ? `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94"/><path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19"/><line x1="1" y1="1" x2="23" y2="23"/></svg>`
          : `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>`;
      });
    });
  }

  async function refreshModelStatusPill() {
    const dot = document.getElementById("sidebarModelDot");
    const text = document.getElementById("sidebarModelText");
    if (!dot || !text) return;

    try {
      const data = await apiFetch("/api/health", { skipAuthRedirect: true });
      if (data.model && data.model.ready) {
        dot.className = "status-dot online";
        text.textContent = "AI Model Online";
        text.title = data.model.model_name || "";
      } else {
        dot.className = "status-dot offline";
        text.textContent = "Model Unavailable";
        text.title = (data.model && data.model.error) || "Check backend logs";
      }
    } catch {
      dot.className = "status-dot offline";
      text.textContent = "Backend Offline";
    }
  }

  function renderSidebar(activePage, user) {
    const sidebar = document.getElementById("appSidebar");
    if (!sidebar) return;

    const navItems = [
      {
        id: "dashboard",
        href: "dashboard.html",
        label: "Dashboard",
        icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/></svg>`,
      },
      {
        id: "image",
        href: "image-detection.html",
        label: "Image Detection",
        icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`,
      },
      {
        id: "video",
        href: "video-detection.html",
        label: "Video Detection",
        icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>`,
      },
      {
        id: "history",
        href: "history.html",
        label: "Detection History",
        icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`,
      },
      {
        id: "profile",
        href: "profile.html",
        label: "User Profile",
        icon: `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>`,
      },
    ];

    const displayName = user?.full_name || "Analyst";
    const displayEmail = user?.email || "";

    sidebar.innerHTML = `
      <a href="index.html" class="sidebar-brand">
        <img src="assets/logo.svg" alt="TruthLens AI logo" />
        <span>TruthLens <span class="brand-accent">AI</span></span>
      </a>
      <nav class="sidebar-nav">
        ${navItems
          .map(
            (item) => `
          <a href="${item.href}" class="sidebar-link ${activePage === item.id ? "active" : ""}">
            ${item.icon}
            <span>${item.label}</span>
          </a>
        `
          )
          .join("")}
      </nav>
      <div class="sidebar-footer">
        <div class="model-status-pill">
          <span id="sidebarModelDot" class="status-dot"></span>
          <span id="sidebarModelText">Checking AI Engine...</span>
        </div>
        <div class="user-mini-card">
          <div class="avatar-circle">${escapeHtml(getInitials(displayName))}</div>
          <div style="min-width:0; flex:1;">
            <div style="font-size:0.86rem;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
              ${escapeHtml(displayName)}
            </div>
            <div style="font-size:0.75rem;color:var(--text-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
              ${escapeHtml(displayEmail)}
            </div>
          </div>
        </div>
        <button id="sidebarLogoutBtn" type="button" class="btn btn-secondary btn-sm" style="width:100%;">
          Logout
        </button>
      </div>
    `;

    document.getElementById("sidebarLogoutBtn")?.addEventListener("click", logout);

    const mobileToggle = document.getElementById("mobileMenuToggle");
    if (mobileToggle) {
      mobileToggle.addEventListener("click", () => {
        sidebar.classList.toggle("open");
      });
    }

    refreshModelStatusPill();
  }

  return {
    API_BASE,
    getToken,
    getUser,
    setSession,
    clearSession,
    getInitials,
    apiFetch,
    requireAuth,
    logout,
    showToast,
    verdictBadgeClass,
    escapeHtml,
    formatBytes,
    formatDate,
    downloadReport,
    setupPasswordToggles,
    renderSidebar,
    refreshModelStatusPill,
  };
})();
