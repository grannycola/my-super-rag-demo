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
const viewTabs = document.querySelectorAll(".view-tab");
const chatView = document.getElementById("chat-view");
const metricsView = document.getElementById("metrics-view");
const panelContext = document.getElementById("panel-context");
const metricsResultsToggle = document.getElementById("metrics-results-toggle");
const metricsResultsPanel = document.getElementById("metrics-results-panel");
const metricsResultsSearch = document.getElementById("metrics-results-search");
const metricsResultsOutcome = document.getElementById("metrics-results-outcome");
const metricsResultsSplit = document.getElementById("metrics-results-split");
const metricsResultsDifficulty = document.getElementById("metrics-results-difficulty");
const metricsResultsCount = document.getElementById("metrics-results-count");
const metricsResultsEmpty = document.getElementById("metrics-results-empty");

let metricsCaseResults = [];
let metricsCaseTopK = 5;
let corpusDocs = [];
let lastRetrievedChunks = [];

const corpusPanel = document.getElementById("corpus-panel");
const corpusSearch = document.getElementById("corpus-search");
const corpusCollections = document.getElementById("corpus-collections");
const corpusCount = document.getElementById("corpus-count");
const corpusDrawerHandle = document.getElementById("corpus-drawer-handle");
const corpusEdgeSwipe = document.getElementById("corpus-edge-swipe");
const closeCorpusBtn = document.getElementById("close-corpus");
const chunkList = document.getElementById("chunk-list");
const chunkCount = document.getElementById("chunk-count");
const pipelineSteps = document.querySelectorAll("#pipeline-steps li");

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

function estimateTokens(text) {
  return Math.max(0, Math.round(String(text || "").length / 4));
}

function formatMs(ms) {
  if (typeof ms !== "number" || Number.isNaN(ms)) return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

function formatEmbedding(provider) {
  const labels = {
    "bge-small": "BGE-small-en-v1.5",
    "bge-base": "BGE-base-en-v1.5",
    "e5-base": "E5-base",
  };
  return labels[provider] || provider || "BGE-small-en-v1.5";
}

function collectionFromUrl(url) {
  if (!url) return "LangChain";
  if (url.includes("/langsmith/")) return "LangSmith";
  if (url.includes("/oss/")) return "LangChain OSS";
  return "LangChain";
}

function fileNameFromUrl(url) {
  return `${sourceLabel(url).replace(/\.md$/, "")}.md`;
}

function setPipelineStage(stage) {
  const order = ["query", "embed", "search", "rerank", "llm"];
  const activeIndex = stage === "done" ? order.length : order.indexOf(stage);
  pipelineSteps.forEach((step) => {
    const index = order.indexOf(step.dataset.stage);
    step.classList.toggle("is-active", stage !== "idle" && stage !== "done" && index === activeIndex);
    step.classList.toggle("is-done", stage === "done" || (activeIndex !== -1 && index < activeIndex));
  });
  if (stage === "idle") {
    pipelineSteps.forEach((step) => step.classList.remove("is-active", "is-done"));
  }
}

function applyPipelineConfig(data = {}) {
  const embedding = formatEmbedding(data.embedding_provider);
  const retriever = data.mode === "hybrid" ? "Hybrid Search" : "Vector Search";
  const rerank = data.rerank === false ? "Disabled" : "Enabled";
  const store = data.vector_store || "chroma";

  document.getElementById("badge-embed").textContent = embedding.replace("-en-v1.5", "");
  document.getElementById("badge-retriever").textContent = retriever;
  document.getElementById("badge-rerank").textContent = rerank === "Enabled" ? "Reranker on" : "Reranker off";
  document.getElementById("config-embed").textContent = embedding;
  document.getElementById("config-retriever").textContent = retriever;
  document.getElementById("config-rerank").textContent = rerank;
  document.getElementById("config-store").textContent = store[0].toUpperCase() + store.slice(1);
}

function renderCorpus(docs) {
  if (!corpusCollections) return;
  const query = (corpusSearch?.value || "").trim().toLowerCase();
  const filtered = docs.filter((doc) => {
    if (!query) return true;
    return `${doc.title} ${doc.file} ${doc.collection}`.toLowerCase().includes(query);
  });

  const groups = new Map();
  filtered.forEach((doc) => {
    if (!groups.has(doc.collection)) groups.set(doc.collection, []);
    groups.get(doc.collection).push(doc);
  });

  corpusCollections.innerHTML = [...groups.entries()]
    .map(([collection, items]) => `
      <section class="collection-block">
        <div class="collection-heading">
          <span>${escapeHtml(collection)}</span>
          <span>${items.length} sources</span>
        </div>
        ${items
          .map(
            (doc) => `
              <article class="doc-card" title="${escapeHtml(doc.url)}">
                <span class="doc-icon">MD</span>
                <div>
                  <strong>${escapeHtml(doc.file)}</strong>
                  <small>
                    <span class="status-pill is-indexed">Indexed</span>
                    <span>${doc.refs} eval refs</span>
                  </small>
                </div>
              </article>
            `
          )
          .join("")}
      </section>
    `)
    .join("") || `<p class="empty-hint">No matching sources.</p>`;

  if (corpusCount) {
    corpusCount.textContent = `${filtered.length} sources`;
  }
}

function buildCorpusFromMetrics(data) {
  const counts = new Map();
  (data.results || []).forEach((result) => {
    const url = result.expected_source_url;
    if (!url) return;
    counts.set(url, (counts.get(url) || 0) + 1);
  });

  corpusDocs = [...counts.entries()]
    .map(([url, refs]) => ({
      url,
      file: fileNameFromUrl(url),
      title: sourceLabel(url),
      collection: collectionFromUrl(url),
      refs,
    }))
    .sort((a, b) => b.refs - a.refs || a.file.localeCompare(b.file));

  renderCorpus(corpusDocs);
}

function renderRetrievedChunks(chunks) {
  lastRetrievedChunks = chunks || [];
  if (!chunkList) return;

  if (!lastRetrievedChunks.length) {
    chunkList.innerHTML = `<p class="empty-hint">Run a query to inspect similarity scores, rerank order, and source passages.</p>`;
    if (chunkCount) chunkCount.textContent = "Waiting for query";
    return;
  }

  chunkList.innerHTML = lastRetrievedChunks
    .map((chunk) => {
      const score = chunk.rerank_score != null
        ? `rerank ${chunk.rerank_score.toFixed(3)}`
        : chunk.score != null
          ? `sim ${chunk.score.toFixed(3)}`
          : "unscored";
      const page = chunk.section ? `§ ${chunk.section}` : "passage";
      return `
        <article class="chunk-card">
          <div class="chunk-card-top">
            <span class="chunk-rank">#${chunk.rank}</span>
            <span class="chunk-score">${escapeHtml(score)}</span>
          </div>
          <div class="chunk-title">${escapeHtml(chunk.title || "Untitled")}</div>
          <div class="chunk-meta">${escapeHtml(page)} · ${escapeHtml(sourceLabel(chunk.source_url))}</div>
          <div class="chunk-snippet">${escapeHtml(chunk.snippet || "")}</div>
        </article>
      `;
    })
    .join("");

  if (chunkCount) {
    chunkCount.textContent = `${lastRetrievedChunks.length} chunks`;
  }
}

function formatCitations(citations, chunks = lastRetrievedChunks) {
  if (!citations?.length) return "";
  const byRank = new Map((chunks || []).map((chunk) => [String(chunk.rank), chunk]));
  const items = citations
    .map((c) => {
      const id = c.citation_id.replace(/\[|\]/g, "");
      const chunk = byRank.get(id);
      const page = chunk?.section ? `§ ${chunk.section}` : "source";
      const passage = chunk?.snippet || chunk?.text || "";
      return `
        <li id="cite-${id}">
          <details class="source-ref">
            <summary>
              <span class="cite-index">${escapeHtml(c.citation_id)}</span>
              <span class="cite-title">${escapeHtml(c.title || sourceLabel(c.source_url))}</span>
              <span class="cite-page">${escapeHtml(page)}</span>
            </summary>
            <div class="source-body">
              ${passage ? `<p>${escapeHtml(passage)}</p>` : ""}
              <a href="${c.source_url}" target="_blank" rel="noopener">Open source</a>
            </div>
          </details>
        </li>
      `;
    })
    .join("");
  return `<div class="citations"><h4>Sources</h4><ul>${items}</ul></div>`;
}

function setHitRate(hitRate) {
  if (typeof hitRate !== "number" || Number.isNaN(hitRate)) return;
  document.getElementById("stat-hit-rate").textContent = `${(hitRate * 100).toFixed(0)}%`;
}

function formatPercent(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(0)}%`;
}

const FAITHFULNESS_STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
  "it", "of", "on", "or", "that", "the", "this", "to", "was", "with",
]);

function contentTokens(text) {
  return (String(text || "").toLowerCase().match(/[a-z0-9]+/g) || []).filter(
    (token) => token.length > 1 && !FAITHFULNESS_STOPWORDS.has(token)
  );
}

function tokenSupport(answer, contexts) {
  const tokens = contentTokens(answer);
  if (!tokens.length) return 1;
  const contextTokens = new Set(contexts.flatMap((text) => contentTokens(text)));
  if (!contextTokens.size) return 0;
  return tokens.filter((token) => contextTokens.has(token)).length / tokens.length;
}

function setLiveFaithfulness(score) {
  const el = document.getElementById("config-faithfulness");
  if (!el) return;
  el.textContent = typeof score === "number" ? formatPercent(score) : "—";
}

function formatScore(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toFixed(2);
}

function sourceLabel(url) {
  if (!url) return "No labeled source";
  const path = url.split("?")[0].replace(/\/$/, "");
  return path.split("/").pop()?.replace(/\.md$/, "") || url;
}

function renderMetricBars(container, items) {
  if (!container) return;
  container.innerHTML = items
    .map(({ label, value, caption = "" }) => `
      <div class="metric-bar-row">
        <div class="metric-bar-meta">
          <span>${escapeHtml(label)}</span>
          <strong>${formatPercent(value)}</strong>
        </div>
        <div class="metric-bar-track" role="meter" aria-label="${escapeHtml(label)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(value * 100)}">
          <span class="metric-bar-fill" style="--metric-value: ${Math.max(0, Math.min(1, value)) * 100}%"></span>
        </div>
        ${caption ? `<small>${escapeHtml(caption)}</small>` : ""}
      </div>
    `)
    .join("");
}

function renderMetrics(data) {
  const evaluated = data.evaluated_queries ?? data.total ?? 0;
  const topK = data.top_k ?? 5;
  const hitRate = data.hit_rate ?? 0;
  const mode = data.mode || "vector";
  const embedding = data.embedding_provider || "bge-small";
  const rerank = data.rerank === true ? "rerank on" : "rerank off";
  const environment = data.environment ? `${data.environment} · ` : "";
  const datasetSplit =
    data.dataset_split && data.dataset_split !== "all"
      ? `${data.dataset_split} split · `
      : "";

  document.getElementById("metric-hit").textContent = formatPercent(hitRate);
  document.getElementById("metric-hit-caption").textContent =
    `${data.hits ?? 0} of ${evaluated} labeled queries`;
  document.getElementById("metric-mrr").textContent = formatScore(data.mrr_at_k);
  document.getElementById("metric-ndcg").textContent = formatScore(data.ndcg_at_k);
  document.getElementById("metric-diversity").textContent =
    formatPercent(data.source_diversity_at_k);
  document.getElementById("metric-diversity-caption").textContent =
    `${formatPercent(data.duplicate_rate_at_k)} duplicate rate`;
  const faithfulness = data.faithfulness;
  document.getElementById("metric-faithfulness").textContent = formatPercent(faithfulness);
  const faithCaption = document.getElementById("metric-faithfulness-caption");
  if (faithCaption) {
    const faithSplit = data.faithfulness_split || data.generation_split || "test";
    const faithN = data.faithfulness_evaluated ?? data.generation_evaluated;
    const bigram = data.faithfulness_bigram;
    faithCaption.textContent = Number.isFinite(faithfulness)
      ? `Token overlap · ${faithN ?? "held-out"} ${faithSplit} answers${
          Number.isFinite(bigram) ? ` · bigram ${formatPercent(bigram)}` : ""
        }`
      : "Answer tokens found in retrieved chunks";
  }
  document.getElementById("metrics-run-meta").textContent =
    `${environment}${datasetSplit}${mode} · ${embedding} · ${rerank} · ${evaluated} queries`;

  applyPipelineConfig(data);
  buildCorpusFromMetrics(data);

  const hitRates = data.hit_rates || { [String(topK)]: hitRate };
  const hitBarItems = Object.entries(hitRates)
    .map(([k, value]) => ({ label: `Hit@${k}`, value }))
    .sort((a, b) => Number(a.label.slice(4)) - Number(b.label.slice(4)));
  renderMetricBars(document.getElementById("metrics-hit-bars"), hitBarItems);

  const difficultyOrder = { easy: 0, medium: 1, hard: 2 };
  const difficultyItems = Object.entries(data.difficulty_breakdown || {})
    .sort(([a], [b]) => (difficultyOrder[a] ?? 99) - (difficultyOrder[b] ?? 99))
    .map(([difficulty, stats]) => ({
      label: difficulty[0].toUpperCase() + difficulty.slice(1),
      value: stats.hit_rate,
      caption: `${stats.hits}/${stats.total} hits`,
    }));
  renderMetricBars(
    document.getElementById("metrics-difficulty-bars"),
    difficultyItems
  );

  metricsCaseResults = data.results || [];
  metricsCaseTopK = topK;
  document.getElementById("metrics-results-note").textContent =
    `${data.hits ?? 0} hits · ${Math.max(0, evaluated - (data.hits ?? 0))} misses`;
  fillMetricsFilterOptions(metricsResultsSplit, metricsCaseResults.map((result) => result.split), [
    "dev",
    "test",
  ]);
  fillMetricsFilterOptions(
    metricsResultsDifficulty,
    metricsCaseResults.map((result) => result.difficulty),
    ["easy", "medium", "hard"]
  );
  renderFilteredMetricsResults();
}

function uniqueFilterValues(values, preferredOrder = []) {
  const unique = [...new Set(values.filter(Boolean))];
  return unique.sort((left, right) => {
    const leftIndex = preferredOrder.indexOf(left);
    const rightIndex = preferredOrder.indexOf(right);
    if (leftIndex !== -1 || rightIndex !== -1) {
      return (leftIndex === -1 ? 99 : leftIndex) - (rightIndex === -1 ? 99 : rightIndex);
    }
    return String(left).localeCompare(String(right));
  });
}

function fillMetricsFilterOptions(select, values, preferredOrder = []) {
  if (!select) return;
  const current = select.value || "all";
  const options = uniqueFilterValues(values, preferredOrder);
  select.innerHTML = [
    `<option value="all">All</option>`,
    ...options.map(
      (value) =>
        `<option value="${escapeHtml(String(value))}">${escapeHtml(
          String(value)[0].toUpperCase() + String(value).slice(1)
        )}</option>`
    ),
  ].join("");
  select.value = options.includes(current) ? current : "all";
}

function matchesMetricsFilters(result) {
  const query = (metricsResultsSearch?.value || "").trim().toLowerCase();
  const outcome = metricsResultsOutcome?.value || "all";
  const split = metricsResultsSplit?.value || "all";
  const difficulty = metricsResultsDifficulty?.value || "all";
  const isHit = result.found === true;

  if (outcome === "hit" && !isHit) return false;
  if (outcome === "miss" && isHit) return false;
  if (split !== "all" && (result.split || "unspecified") !== split) return false;
  if (difficulty !== "all" && (result.difficulty || "unspecified") !== difficulty) {
    return false;
  }
  if (!query) return true;

  const haystack = [
    result.id,
    result.question,
    result.difficulty,
    result.split,
    result.expected_source_url,
    sourceLabel(result.expected_source_url),
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
  return haystack.includes(query);
}

function renderFilteredMetricsResults() {
  const resultsEl = document.getElementById("metrics-results");
  if (!resultsEl) return;

  const filtered = metricsCaseResults.filter(matchesMetricsFilters);
  resultsEl.innerHTML = filtered
    .map((result) => {
      const isHit = result.found === true;
      const rankLabel = isHit ? `Rank #${result.expected_rank}` : "Not in top-k";
      const retrievedCount = result.retrieved_urls?.length ?? metricsCaseTopK;
      const uniqueSources =
        result.unique_sources ?? new Set(result.retrieved_urls || []).size;
      return `
        <div class="metrics-result ${isHit ? "is-hit" : "is-miss"}">
          <div class="metrics-result-status" aria-label="${isHit ? "Hit" : "Miss"}">${isHit ? "✓" : "×"}</div>
          <div class="metrics-result-main">
            <div class="metrics-result-meta">
              <span>${escapeHtml((result.id || "query").toUpperCase())}</span>
              <span>${escapeHtml(result.difficulty || "unlabeled")}</span>
              <span>${escapeHtml(result.split || "all")}</span>
            </div>
            <p>${escapeHtml(result.question)}</p>
            <div class="metrics-result-source">
              <span>${escapeHtml(sourceLabel(result.expected_source_url))}</span>
              <span>${uniqueSources}/${retrievedCount} unique sources</span>
            </div>
          </div>
          <span class="metrics-rank">${rankLabel}</span>
        </div>
      `;
    })
    .join("");

  if (metricsResultsCount) {
    metricsResultsCount.textContent = `Showing ${filtered.length} of ${metricsCaseResults.length}`;
  }
  metricsResultsEmpty?.classList.toggle("hidden", filtered.length > 0);
  resultsEl.classList.toggle("hidden", filtered.length === 0);
}

function setMetricsResultsOpen(open) {
  metricsResultsPanel?.classList.toggle("hidden", !open);
  metricsResultsToggle?.setAttribute("aria-expanded", String(open));
  metricsResultsToggle?.classList.toggle("is-open", open);
}

function setWorkspaceView(view) {
  const showMetrics = view === "metrics";
  chatView.classList.toggle("hidden", showMetrics);
  metricsView.classList.toggle("hidden", !showMetrics);
  panelContext.textContent = showMetrics
    ? "Offline retrieval evaluation"
    : "Interactive RAG pipeline";

  viewTabs.forEach((tab) => {
    const active = tab.dataset.view === view;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
  });

  if (!showMetrics) {
    questionInput.focus();
  }
}

viewTabs.forEach((tab) => {
  tab.addEventListener("click", () => setWorkspaceView(tab.dataset.view));
});

metricsResultsToggle?.addEventListener("click", () => {
  const open = metricsResultsToggle.getAttribute("aria-expanded") !== "true";
  setMetricsResultsOpen(open);
});

[metricsResultsSearch, metricsResultsOutcome, metricsResultsSplit, metricsResultsDifficulty]
  .filter(Boolean)
  .forEach((control) => {
    control.addEventListener("input", renderFilteredMetricsResults);
    control.addEventListener("change", renderFilteredMetricsResults);
  });

if (new URLSearchParams(window.location.search).get("view") === "metrics") {
  setWorkspaceView("metrics");
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    document.getElementById("stat-chunks").textContent = data.indexed_chunks.toLocaleString();
    setHitRate(data.retrieval_hit_rate);
    if (data.vector_store) {
      document.getElementById("config-store").textContent =
        data.vector_store[0].toUpperCase() + data.vector_store.slice(1);
    }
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
    renderMetrics(data);
  } catch {
    // optional fallback
  }
}

clearLogsBtn.addEventListener("click", () => {
  logsEl.innerHTML = "";
  addLog("info", "Logs cleared.");
});

clearLogsBtn.addEventListener("click", () => {
  logsEl.innerHTML = "";
  addLog("info", "Logs cleared.");
});

corpusSearch?.addEventListener("input", () => renderCorpus(corpusDocs));

const MOBILE_DRAWER_MQ = window.matchMedia("(max-width: 1100px)");
const DRAWER_THRESHOLD = 72;
const drawerState = {
  corpus: { open: false, startX: 0, startY: 0, mode: null, suppressClick: false },
  pipeline: { open: false, startX: 0, startY: 0, mode: null, suppressClick: false },
};

function isMobileDrawer() {
  return MOBILE_DRAWER_MQ.matches;
}

function updateAppHeaderHeight() {
  const header = document.querySelector(".header");
  if (!header) return;
  document.documentElement.style.setProperty("--app-header-height", `${header.offsetHeight}px`);
}

function drawerEls(name) {
  return name === "corpus"
    ? { panel: corpusPanel, handle: corpusDrawerHandle, bodyClass: "corpus-drawer-open", offsetVar: "--corpus-drag-offset" }
    : { panel: logsPanel, handle: logsDrawerHandle, bodyClass: "logs-drawer-open", offsetVar: "--logs-drag-offset" };
}

function syncDrawerBackdrop() {
  const open = drawerState.corpus.open || drawerState.pipeline.open;
  logsBackdrop.classList.toggle("is-visible", open);
  logsBackdrop.setAttribute("aria-hidden", open ? "false" : "true");
  document.body.classList.toggle("drawer-open", open);
}

function setDrawerOffset(name, px) {
  document.documentElement.style.setProperty(drawerEls(name).offsetVar, `${Math.max(0, px)}px`);
}

function clearDrawerOffset(name) {
  document.documentElement.style.removeProperty(drawerEls(name).offsetVar);
}

function setDrawerOpen(name, open) {
  if (!isMobileDrawer()) {
    drawerState.corpus.open = false;
    drawerState.pipeline.open = false;
    corpusPanel?.classList.remove("is-open", "is-dragging");
    logsPanel?.classList.remove("is-open", "is-dragging");
    document.body.classList.remove("corpus-drawer-open", "logs-drawer-open", "drawer-open");
    syncDrawerBackdrop();
    return;
  }

  if (open) {
    const other = name === "corpus" ? "pipeline" : "corpus";
    if (drawerState[other].open) setDrawerOpen(other, false);
  }

  const els = drawerEls(name);
  drawerState[name].open = open;
  els.panel.classList.toggle("is-open", open);
  els.panel.classList.remove("is-dragging");
  els.handle?.classList.remove("is-dragging");
  els.handle?.setAttribute("aria-expanded", String(open));
  document.body.classList.toggle(els.bodyClass, open);
  clearDrawerOffset(name);
  syncDrawerBackdrop();
}

function bindDrawer(name, { panel, handle, edge, closeBtn, side }) {
  const state = drawerState[name];

  function clearDragUi() {
    panel?.classList.remove("is-dragging");
    handle?.classList.remove("is-dragging");
  }

  function onStart(event, modeHint) {
    if (!isMobileDrawer()) return;
    const touch = event.touches[0];
    state.startX = touch.clientX;
    state.startY = touch.clientY;
    state.suppressClick = false;
    state.mode = modeHint;
    if (state.mode === "open" && state.open) {
      state.mode = null;
      return;
    }
    if (state.mode === "close" && !state.open) {
      state.mode = null;
      return;
    }
    panel?.classList.add("is-dragging");
    if (modeHint === "open") handle?.classList.add("is-dragging");
  }

  function onMove(event) {
    if (!isMobileDrawer() || !state.mode) return;
    const touch = event.touches[0];
    const deltaX = touch.clientX - state.startX;
    const deltaY = touch.clientY - state.startY;
    if (Math.abs(deltaY) > Math.abs(deltaX) * 1.2) {
      state.mode = null;
      clearDragUi();
      clearDrawerOffset(name);
      return;
    }

    const opening = side === "left" ? deltaX > 0 : deltaX < 0;
    const closing = side === "left" ? deltaX < 0 : deltaX > 0;
    const pulled = Math.abs(deltaX);

    if (state.mode === "open" && opening) {
      if (pulled > 8) state.suppressClick = true;
      event.preventDefault();
      setDrawerOffset(name, Math.min(pulled, panel.offsetWidth));
      return;
    }

    if (state.mode === "close" && closing) {
      if (pulled > 8) state.suppressClick = true;
      event.preventDefault();
      if (state.open) {
        panel.classList.remove("is-open");
        document.body.classList.remove(drawerEls(name).bodyClass);
        state.open = false;
        syncDrawerBackdrop();
      }
      setDrawerOffset(name, Math.max(panel.offsetWidth - pulled, 0));
    }
  }

  function onEnd(event) {
    if (!isMobileDrawer() || !state.mode) return;
    clearDragUi();
    const deltaX = event.changedTouches[0].clientX - state.startX;
    const pulled = side === "left" ? deltaX : -deltaX;
    if (state.mode === "open") {
      setDrawerOpen(name, pulled >= DRAWER_THRESHOLD);
    } else if (state.mode === "close") {
      setDrawerOpen(name, pulled > -DRAWER_THRESHOLD);
    }
    clearDrawerOffset(name);
    state.mode = null;
  }

  const handlers = { start: (event) => onStart(event, event.currentTarget === panel ? "close" : "open"), move: onMove, end: onEnd };
  [edge, handle, panel].forEach((target) => {
    if (!target) return;
    target.addEventListener("touchstart", handlers.start, { passive: true });
    target.addEventListener("touchmove", handlers.move, { passive: false });
    target.addEventListener("touchend", handlers.end, { passive: true });
  });

  handle?.addEventListener("click", (event) => {
    if (state.suppressClick) {
      state.suppressClick = false;
      event.preventDefault();
      return;
    }
    setDrawerOpen(name, true);
  });
  closeBtn?.addEventListener("click", () => setDrawerOpen(name, false));
}

bindDrawer("corpus", {
  panel: corpusPanel,
  handle: corpusDrawerHandle,
  edge: corpusEdgeSwipe,
  closeBtn: closeCorpusBtn,
  side: "left",
});
bindDrawer("pipeline", {
  panel: logsPanel,
  handle: logsDrawerHandle,
  edge: logsEdgeSwipe,
  closeBtn: closeLogsBtn,
  side: "right",
});

logsBackdrop.addEventListener("click", () => {
  setDrawerOpen("corpus", false);
  setDrawerOpen("pipeline", false);
});

MOBILE_DRAWER_MQ.addEventListener("change", () => {
  updateAppHeaderHeight();
  setDrawerOpen("corpus", false);
  setDrawerOpen("pipeline", false);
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
  setPipelineStage("query");
  renderRetrievedChunks([]);

  const loadingEl = appendLoadingMessage("Running RAG pipeline");
  const startedAt = performance.now();
  let retrieveMs = 0;

  try {
    setPipelineStage("embed");
    addLog("info", "Embedding query and running hybrid retrieval…");

    const retrieveStarted = performance.now();
    setPipelineStage("search");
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
    retrieveMs = performance.now() - retrieveStarted;
    setPipelineStage("rerank");
    renderRetrievedChunks(retrieveData.chunks || []);

    addLog("success", `Retrieved ${retrieveData.total} chunks after rerank · ${formatMs(retrieveMs)}.`);
    retrieveData.chunks.forEach((chunk) => logChunk(chunk));

    if (retrieveData.total === 0) {
      addLog("error", "No chunks found — check index.");
      loadingEl.remove();
      appendMessage("assistant", "<p>No relevant documentation found in the index.</p>");
      setPipelineStage("idle");
      return;
    }

    setPipelineStage("llm");
    addLog("info", "Assembling context and calling Groq LLM…");
    loadingEl.querySelector("p").firstChild.textContent = "Generating answer… ";

    const generateStarted = performance.now();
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
    const generateMs = performance.now() - generateStarted;
    const totalMs = performance.now() - startedAt;
    loadingEl.remove();
    setPipelineStage("done");

    const promptTokens = estimateTokens(
      question + (retrieveData.chunks || []).map((chunk) => chunk.text || chunk.snippet || "").join(" ")
    );
    const completionTokens = estimateTokens(data.answer);
    document.getElementById("stat-latency").textContent = formatMs(totalMs);
    document.getElementById("stat-tokens").textContent = `${promptTokens + completionTokens}`;
    document.getElementById("stat-tokens").title =
      `est. ${promptTokens} prompt · ${completionTokens} completion`;
    document.getElementById("stat-latency").title =
      `retrieve ${formatMs(retrieveMs)} · generate ${formatMs(generateMs)}`;

    const faithfulness = tokenSupport(
      data.answer,
      (retrieveData.chunks || []).map((chunk) => chunk.text || chunk.snippet || "")
    );
    setLiveFaithfulness(faithfulness);

    addLog(
      "success",
      `Answer ready · ${data.citations.length} citation(s) · ${data.chunks_used} chunks · ${formatMs(totalMs)}.`
    );

    appendMessage(
      "assistant",
      `${renderAssistantContent(data.answer)}${formatCitations(data.citations, retrieveData.chunks)}`,
      { markdown: true }
    );
    scrollChatToBottom();
  } catch (err) {
    loadingEl.remove();
    setPipelineStage("idle");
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
