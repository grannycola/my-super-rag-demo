const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question");
const submitBtn = document.getElementById("submit-btn");
const btnLabel = submitBtn.querySelector(".btn-label");
const btnSpinner = submitBtn.querySelector(".btn-spinner");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("status-text");
const logsEl = document.getElementById("logs");
const logsPanel = document.getElementById("logs-panel");
const logsBackdrop = document.getElementById("logs-backdrop");
const logsDrawerHandle = document.getElementById("logs-drawer-handle");
const logsEdgeSwipe = document.getElementById("logs-edge-swipe");
const closeLogsBtn = document.getElementById("close-logs");
const clearLogsBtn = document.getElementById("clear-logs");

function nowTime() {
  return new Date().toLocaleTimeString("en-GB", { hour12: false });
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function addLog(type, message, html = null) {
  const line = document.createElement("div");
  line.className = `log-line log-${type}`;
  line.innerHTML = `
    <span class="log-time">${nowTime()}</span>
    <span class="log-msg">${html || escapeHtml(message)}</span>
  `;
  logsEl.appendChild(line);
  logsEl.scrollTop = logsEl.scrollHeight;
}

function logChunk(chunk) {
  const score = chunk.rerank_score != null
    ? `rerank ${chunk.rerank_score.toFixed(3)}`
    : chunk.score != null
      ? `score ${chunk.score.toFixed(3)}`
      : "";

  const summaryText = `#${chunk.rank} chunk found${score ? ` · ${score}` : ""}`;

  const html = `
    <details class="log-chunk-spoiler">
      <summary>
        <span class="chunk-arrow" aria-hidden="true">▶</span>
        <span class="chunk-summary-text">${escapeHtml(summaryText)}</span>
      </summary>
      <div class="log-chunk-card">
        <div class="chunk-title">${escapeHtml(chunk.title || "Untitled")}</div>
        <div class="chunk-meta">${escapeHtml(chunk.section || "")} · ${escapeHtml(chunk.source_url)}</div>
        <div class="chunk-snippet">${escapeHtml(chunk.snippet)}</div>
      </div>
    </details>
  `;

  const line = document.createElement("div");
  line.className = "log-line log-chunk";
  line.innerHTML = `
    <span class="log-time">${nowTime()}</span>
    <span class="log-msg">${html}</span>
  `;
  logsEl.appendChild(line);
  logsEl.scrollTop = logsEl.scrollHeight;
}

function scrollChatToBottom() {
  const scroll = () => {
    chatLog.scrollTop = chatLog.scrollHeight;
  };

  scroll();
  requestAnimationFrame(scroll);
  setTimeout(scroll, 0);
  setTimeout(scroll, 150);
}

function appendMessage(role, html, options = {}) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.innerHTML = html;
  if (options.markdown) {
    finalizeAssistantMessage(div);
  }
  chatLog.appendChild(div);
  scrollChatToBottom();
  return div;
}

function appendLoadingMessage(text) {
  return appendMessage(
    "assistant loading",
    `<p>${escapeHtml(text)} <span class="typing-dots"><span></span><span></span><span></span></span></p>`
  );
}

function formatCitations(citations) {
  if (!citations?.length) return "";
  const items = citations
    .map((c) => {
      const id = c.citation_id.replace(/\[|\]/g, "");
      return `<li id="cite-${id}"><span class="cite-badge">${c.citation_id}</span> <a href="${c.source_url}" target="_blank" rel="noopener">${escapeHtml(c.title || c.source_url)}</a></li>`;
    })
    .join("");
  return `<div class="citations"><h4>Sources</h4><ul>${items}</ul></div>`;
}

function setHitRate(hitRate) {
  if (typeof hitRate !== "number" || Number.isNaN(hitRate)) return;
  document.getElementById("stat-hit-rate").textContent = `${(hitRate * 100).toFixed(0)}%`;
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    document.getElementById("stat-chunks").textContent = data.indexed_chunks.toLocaleString();
    setHitRate(data.retrieval_hit_rate);
    statusEl.classList.add("ok");
    statusText.textContent = "Online";
  } catch {
    statusEl.classList.add("error");
    statusText.textContent = "Offline";
  }
}

async function loadMetrics() {
  try {
    const res = await fetch(`/metrics.json?v=${Date.now()}`, { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    setHitRate(data.hit_rate);
  } catch {
    // optional fallback
  }
}

clearLogsBtn.addEventListener("click", () => {
  logsEl.innerHTML = "";
  addLog("info", "Logs cleared.");
});

const MOBILE_DRAWER_MQ = window.matchMedia("(max-width: 1100px)");
const LOGS_OPEN_THRESHOLD = 72;

let logsDrawerOpen = false;
let logsTouchStartX = 0;
let logsTouchStartY = 0;
let logsTouchMode = null;
let logsSuppressClick = false;

function isLogsCloseTarget(target) {
  return target === logsPanel;
}

function clearLogsDragUi() {
  logsPanel.classList.remove("is-dragging");
  logsDrawerHandle?.classList.remove("is-dragging");
}

function isMobileDrawer() {
  return MOBILE_DRAWER_MQ.matches;
}

function updateAppHeaderHeight() {
  const header = document.querySelector(".header");
  if (!header) return;
  document.documentElement.style.setProperty("--app-header-height", `${header.offsetHeight}px`);
}

function syncDrawerBackdrop() {
  logsBackdrop.classList.toggle("is-visible", logsDrawerOpen);
  logsBackdrop.setAttribute("aria-hidden", logsDrawerOpen ? "false" : "true");
  document.body.classList.toggle("drawer-open", logsDrawerOpen);
}

function setLogsDragOffset(px) {
  document.documentElement.style.setProperty("--logs-drag-offset", `${px}px`);
}

function clearLogsDragOffset() {
  document.documentElement.style.removeProperty("--logs-drag-offset");
}

function setLogsDrawerOpen(open) {
  if (!isMobileDrawer()) return;

  logsDrawerOpen = open;
  logsPanel.classList.toggle("is-open", open);
  logsDrawerHandle.setAttribute("aria-expanded", open ? "true" : "false");
  document.body.classList.toggle("logs-drawer-open", open);
  clearLogsDragOffset();
  syncDrawerBackdrop();
}

function openLogsDrawer() {
  setLogsDrawerOpen(true);
}

function closeLogsDrawer() {
  setLogsDrawerOpen(false);
}

function handleLogsTouchStart(event) {
  if (!isMobileDrawer()) return;

  const touch = event.touches[0];
  logsTouchStartX = touch.clientX;
  logsTouchStartY = touch.clientY;
  logsSuppressClick = false;
  logsTouchMode = isLogsCloseTarget(event.currentTarget) ? "close" : "open";

  if (logsTouchMode === "open" && logsDrawerOpen) {
    logsTouchMode = null;
    return;
  }

  if (logsTouchMode === "close" && !logsDrawerOpen) {
    logsTouchMode = null;
    return;
  }

  if (isLogsCloseTarget(event.currentTarget)) {
    logsPanel.classList.add("is-dragging");
  } else {
    logsDrawerHandle?.classList.add("is-dragging");
    logsPanel.classList.add("is-dragging");
  }
}

function handleLogsTouchMove(event) {
  if (!isMobileDrawer() || !logsTouchMode) return;

  const touch = event.touches[0];
  const deltaX = touch.clientX - logsTouchStartX;
  const deltaY = touch.clientY - logsTouchStartY;

  if (Math.abs(deltaY) > Math.abs(deltaX) * 1.2) {
    logsTouchMode = null;
    clearLogsDragUi();
    clearLogsDragOffset();
    return;
  }

  if (logsTouchMode === "open" && deltaX > 0) {
    if (deltaX > 8) logsSuppressClick = true;
    event.preventDefault();
    setLogsDragOffset(Math.min(deltaX, logsPanel.offsetWidth));
    return;
  }

  if (logsTouchMode === "close" && deltaX < 0) {
    if (Math.abs(deltaX) > 8) logsSuppressClick = true;
    event.preventDefault();
    if (logsDrawerOpen) {
      logsPanel.classList.remove("is-open");
      document.body.classList.remove("logs-drawer-open");
      logsDrawerOpen = false;
      syncDrawerBackdrop();
    }
    setLogsDragOffset(Math.max(logsPanel.offsetWidth + deltaX, 0));
  }
}

function handleLogsTouchEnd(event) {
  if (!isMobileDrawer() || !logsTouchMode) return;

  clearLogsDragUi();
  const touch = event.changedTouches[0];
  const deltaX = touch.clientX - logsTouchStartX;

  if (logsTouchMode === "open") {
    setLogsDrawerOpen(deltaX >= LOGS_OPEN_THRESHOLD);
  } else if (logsTouchMode === "close") {
    setLogsDrawerOpen(deltaX > -LOGS_OPEN_THRESHOLD);
  }

  clearLogsDragOffset();
  logsTouchMode = null;
}

function bindDrawerTouch(target, handlers) {
  if (!target) return;
  target.addEventListener("touchstart", handlers.start, { passive: true });
  target.addEventListener("touchmove", handlers.move, { passive: false });
  target.addEventListener("touchend", handlers.end, { passive: true });
}

const logsTouchHandlers = {
  start: handleLogsTouchStart,
  move: handleLogsTouchMove,
  end: handleLogsTouchEnd,
};

logsDrawerHandle.addEventListener("click", (event) => {
  if (logsSuppressClick) {
    logsSuppressClick = false;
    event.preventDefault();
    return;
  }
  openLogsDrawer();
});
closeLogsBtn.addEventListener("click", closeLogsDrawer);
logsBackdrop.addEventListener("click", closeLogsDrawer);

bindDrawerTouch(logsEdgeSwipe, logsTouchHandlers);
bindDrawerTouch(logsDrawerHandle, logsTouchHandlers);
bindDrawerTouch(logsPanel, logsTouchHandlers);

MOBILE_DRAWER_MQ.addEventListener("change", () => {
  updateAppHeaderHeight();
  if (!isMobileDrawer()) {
    setLogsDrawerOpen(false);
    clearLogsDragUi();
  }
});

window.addEventListener("resize", updateAppHeaderHeight);
updateAppHeaderHeight();

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const question = questionInput.value.trim();
  if (!question) return;

  appendMessage("user", `<p>${escapeHtml(question)}</p>`);
  questionInput.value = "";
  submitBtn.disabled = true;
  btnLabel.classList.add("hidden");
  btnSpinner.classList.remove("hidden");

  addLog("info", `Query: "${question}"`);

  const loadingEl = appendLoadingMessage("Running RAG pipeline");

  try {
    addLog("info", "Embedding query (bge-small)…");

    const retrieveRes = await fetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, rerank: true }),
    });

    if (!retrieveRes.ok) {
      const err = await retrieveRes.json().catch(() => ({}));
      throw new Error(err.detail || `Retrieve failed: HTTP ${retrieveRes.status}`);
    }

    const retrieveData = await retrieveRes.json();

    addLog("success", `Retrieved ${retrieveData.total} chunks after rerank.`);
    retrieveData.chunks.forEach((chunk) => logChunk(chunk));

    if (retrieveData.total === 0) {
      addLog("error", "No chunks found — check index.");
      loadingEl.remove();
      appendMessage("assistant", "<p>No relevant documentation found in the index.</p>");
      return;
    }

    addLog("info", "Assembling context and calling Groq LLM…");
    loadingEl.querySelector("p").firstChild.textContent = "Generating answer… ";

    const generateRes = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        chunks: retrieveData.chunks,
      }),
    });

    if (!generateRes.ok) {
      const err = await generateRes.json().catch(() => ({}));
      throw new Error(err.detail || `Generate failed: HTTP ${generateRes.status}`);
    }

    const data = await generateRes.json();
    loadingEl.remove();

    addLog("success", `Answer ready · ${data.citations.length} citation(s) · ${data.chunks_used} chunks used.`);

    appendMessage(
      "assistant",
      `${renderAssistantContent(data.answer)}${formatCitations(data.citations)}`,
      { markdown: true }
    );
    scrollChatToBottom();
  } catch (err) {
    loadingEl.remove();
    addLog("error", err.message);
    appendMessage("error", `<p>Error: ${escapeHtml(err.message)}</p>`);
  } finally {
    submitBtn.disabled = false;
    btnLabel.classList.remove("hidden");
    btnSpinner.classList.add("hidden");
    questionInput.focus();
  }
});

loadHealth();
loadMetrics();
