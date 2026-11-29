(() => {
  const STORAGE_KEY = "docsrag-onboarding-v3";
  const MOBILE_MQ = window.matchMedia("(max-width: 1100px)");

  const root = document.getElementById("onboarding");
  if (!root) return;

  const card = document.getElementById("onboarding-card");
  const stepEl = document.getElementById("onboarding-step");
  const titleEl = document.getElementById("onboarding-title");
  const textEl = document.getElementById("onboarding-text");
  const skipBtn = document.getElementById("onboarding-skip");
  const nextBtn = document.getElementById("onboarding-next");
  const backdrop = document.getElementById("onboarding-backdrop");

  let stepIndex = 0;
  let steps = [];
  let resizeTimer = null;
  let activeTarget = null;
  let elevatedHost = null;

  function isMobile() {
    return MOBILE_MQ.matches;
  }

  function buildSteps() {
    const mobile = isMobile();
    const common = [
      {
        id: "welcome",
        target: null,
        title: "Welcome to DocsRAG Lab",
        text:
          "This is a demo RAG system over LangChain docs: ask a question — it finds fragments, builds context, and answers with citations.",
      },
      {
        id: "stats",
        target: ".header-stats",
        title: "System status",
        text:
          "Index size, Hit@5, last-query latency, and API status stay in the top bar. The Metrics tab opens the offline evaluation dashboard.",
      },
      {
        id: "corpus",
        target: mobile ? "#corpus-drawer-handle" : "#corpus-panel",
        title: "Document corpus",
        text: mobile
          ? "Open Corpus to inspect indexed LangChain sources, collections, and indexing status."
          : "The left panel lists indexed documentation sources grouped by collection, with indexing status.",
      },
      {
        id: "chat",
        target: ".chat-panel",
        title: "Workspace",
        text: "Ask grounded questions here. Answers include expandable source passages and citations.",
      },
      {
        id: "form",
        target: "#chat-form",
        title: "Query input",
        text: "Type a documentation question and press Run to execute retrieval, reranking, and generation.",
      },
    ];

    const logsStep = mobile
      ? {
          id: "logs",
          target: "#logs-drawer-handle",
          title: "Retrieval inspector",
          text: "Open Retrieval to watch the pipeline, similarity scores, reranked chunks, and the run log.",
        }
      : {
          id: "logs",
          target: "#logs-panel",
          placement: "beside-right",
          title: "Retrieval inspector",
          text: "This panel shows the live RAG pipeline, embedding/retriever config, chunk scores, and the run log.",
        };

    const finish = {
      id: "finish",
      target: null,
      title: "You’re all set!",
      text: "Try asking, for example: “How do I create a LangChain chain?”",
      finish: true,
    };

    return [...common, logsStep, finish];
  }

  function shouldRun() {
    const params = new URLSearchParams(window.location.search);
    if (params.has("onboarding")) return true;
    if (params.get("view") === "metrics") return false;
    return sessionStorage.getItem(STORAGE_KEY) !== "1";
  }

  function clearElevation() {
    if (elevatedHost) {
      elevatedHost.classList.remove("onboarding-elevated");
      elevatedHost = null;
    }
  }

  function clearTarget() {
    if (activeTarget) {
      activeTarget.classList.remove("onboarding-target");
      activeTarget = null;
    }
    clearElevation();
  }

  function elevateTargetHost(el) {
    const host =
      el.closest(".chat-panel") ||
      el.closest(".header") ||
      el.closest(".panel");
    if (!host || host === el || host.classList.contains("onboarding-target")) return;

    host.classList.add("onboarding-elevated");
    elevatedHost = host;
  }

  function applyTarget(step) {
    clearTarget();
    if (!step.target) return null;

    const el = document.querySelector(step.target);
    if (!el) return null;

    el.classList.add("onboarding-target");
    activeTarget = el;
    elevateTargetHost(el);
    return el.getBoundingClientRect();
  }

  function isTourActive() {
    return !root.classList.contains("hidden");
  }

  function finishTour() {
    sessionStorage.setItem(STORAGE_KEY, "1");
    clearTimeout(resizeTimer);
    resizeTimer = null;
    clearTarget();
    restoreCardHome();
    root.classList.add("hidden");
    root.setAttribute("aria-hidden", "true");
    document.body.classList.remove("onboarding-active");
  }

  function resetCardStyles() {
    card.classList.remove(
      "onboarding-card--center",
      "onboarding-card--center-static",
      "onboarding-card--mobile-dock",
      "onboarding-card--in-target",
      "onboarding-card--in-target-top"
    );
    card.style.top = "";
    card.style.left = "";
    card.style.right = "";
    card.style.bottom = "";
    card.style.width = "";
    card.style.transform = "";
    card.style.visibility = "";
    card.style.maxHeight = "";
    card.style.overflowY = "";
  }

  function mountCardToBody() {
    if (card.parentElement !== document.body) {
      document.body.appendChild(card);
    }
  }

  function restoreCardHome() {
    resetCardStyles();
    if (card.parentElement !== root) {
      root.appendChild(card);
    }
  }

  function getKeepInsideRect(step) {
    const inset = 16;
    if (step.id === "chat" && activeTarget) {
      const r = activeTarget.getBoundingClientRect();
      const headerGap = isMobile() ? inset : 56;
      return {
        top: r.top + headerGap,
        left: r.left + inset,
        bottom: r.bottom - inset,
        right: r.right - inset,
      };
    }
    if (step.id === "form") {
      const host = getChatPanelRect();
      const form = activeTarget?.getBoundingClientRect();
      if (!host) return null;
      return {
        top: host.top + inset,
        left: host.left + inset,
        bottom: (form?.top ?? host.bottom) - inset,
        right: host.right - inset,
      };
    }
    return null;
  }

  function getHeaderBottom() {
    const header = document.querySelector(".header");
    return header ? header.getBoundingClientRect().bottom : 0;
  }

  function getViewport() {
    const vv = window.visualViewport;
    return {
      width: vv?.width ?? window.innerWidth,
      height: vv?.height ?? window.innerHeight,
      offsetTop: vv?.offsetTop ?? 0,
      offsetLeft: vv?.offsetLeft ?? 0,
    };
  }

  function getVisibleBounds() {
    const vv = window.visualViewport;
    if (!vv) {
      return {
        top: 0,
        left: 0,
        bottom: window.innerHeight,
        right: window.innerWidth,
      };
    }
    return {
      top: vv.offsetTop,
      left: vv.offsetLeft,
      bottom: vv.offsetTop + vv.height,
      right: vv.offsetLeft + vv.width,
    };
  }

  function setCardPosition(left, top, width) {
    card.style.position = "fixed";
    card.style.transform = "none";
    card.style.right = "";
    card.style.bottom = "";
    card.style.width = `${Math.round(width)}px`;
    card.style.left = `${Math.round(left)}px`;
    card.style.top = `${Math.round(top)}px`;
  }

  function ensureCardVisible(mobile, step) {
    if (card.classList.contains("onboarding-card--center")) return;

    const margin = 14;
    const bottomReserve = mobile ? 108 : margin;
    const headerBottom = getHeaderBottom() + margin;
    const bounds = getVisibleBounds();
    const keepInside = getKeepInsideRect(step);

    let minLeft = bounds.left + margin;
    let maxRight = bounds.right - margin;
    let minTop = Math.max(bounds.top + margin, headerBottom);
    let maxBottom = bounds.bottom - bottomReserve;

    if (keepInside) {
      minLeft = Math.max(minLeft, keepInside.left);
      maxRight = Math.min(maxRight, keepInside.right);
      minTop = Math.max(minTop, keepInside.top);
      maxBottom = Math.min(maxBottom, keepInside.bottom);
    }

    if (maxRight - minLeft < 180 || maxBottom - minTop < 120) {
      minLeft = bounds.left + margin;
      maxRight = bounds.right - margin;
      minTop = Math.max(bounds.top + margin, headerBottom);
      maxBottom = bounds.bottom - bottomReserve;
    }

    card.style.position = "fixed";
    card.style.transform = "none";
    card.style.zIndex = "210";

    let rect = card.getBoundingClientRect();
    const maxWidth = Math.max(180, maxRight - minLeft);
    if (rect.width > maxWidth) {
      card.style.width = `${Math.floor(maxWidth)}px`;
      rect = card.getBoundingClientRect();
    }

    let left = rect.left;
    let top = rect.top;

    if (left < minLeft) left = minLeft;
    if (left + rect.width > maxRight) left = maxRight - rect.width;
    if (top < minTop) top = minTop;
    if (top + rect.height > maxBottom) top = maxBottom - rect.height;

    setCardPosition(left, top, rect.width);

    rect = card.getBoundingClientRect();
    const maxHeight = maxBottom - minTop;
    if (rect.height > maxHeight && maxHeight > 120) {
      card.style.maxHeight = `${Math.floor(maxHeight)}px`;
      card.style.overflowY = "auto";
      rect = card.getBoundingClientRect();
    }

    left = rect.left;
    top = rect.top;
    if (left < minLeft) left = minLeft;
    if (left + rect.width > maxRight) left = maxRight - rect.width;
    if (top < minTop) top = minTop;
    if (top + rect.height > maxBottom) top = maxBottom - rect.height;

    setCardPosition(left, top, rect.width);
  }

  function getChatPanelRect() {
    return document.querySelector(".chat-panel")?.getBoundingClientRect() ?? null;
  }

  function measureCardHeight(mobile, viewportW, cardWidth, margin) {
    card.style.visibility = "hidden";
    card.style.display = "block";
    card.style.position = "fixed";
    card.style.top = "0";
    card.style.left = "0";
    card.style.right = "";
    card.style.width = mobile
      ? `${viewportW - margin * 2}px`
      : `${cardWidth}px`;
    if (mobile) {
      card.classList.add("onboarding-card--mobile-dock");
    }
    const height = card.offsetHeight;
    card.style.visibility = "";
    card.style.position = "";
    return height;
  }

  function positionChatStepCard(
    cardWidth,
    margin,
    viewportW,
    mobile
  ) {
    const host = activeTarget?.getBoundingClientRect() ?? getChatPanelRect();
    if (!host) return;

    const inset = 12;
    const headerGap = mobile ? inset : 56;
    const width = Math.min(
      mobile ? 340 : cardWidth,
      Math.max(220, host.width - inset * 2),
      viewportW - margin * 2
    );
    const left = host.left + inset;
    const top = host.top + headerGap;

    if (mobile) {
      card.classList.add("onboarding-card--mobile-dock");
    }

    setCardPosition(left, top, width);
  }

  function positionFormStepCard(
    cardHeight,
    cardWidth,
    margin,
    viewportW,
    mobile
  ) {
    const form = activeTarget?.getBoundingClientRect();
    const host = getChatPanelRect();
    if (!form) return;

    const inset = 12;
    const hostRect = host ?? form;
    const width = Math.min(
      mobile ? 340 : cardWidth,
      Math.max(220, hostRect.width - inset * 2),
      viewportW - margin * 2
    );
    const left = hostRect.left + inset;
    let top = form.top - cardHeight - inset;
    if (top < hostRect.top + inset) {
      top = hostRect.top + inset;
    }

    if (mobile) {
      card.classList.add("onboarding-card--mobile-dock");
    }

    setCardPosition(left, top, width);
  }

  function positionCardBesideTarget(
    targetRect,
    cardHeight,
    cardWidth,
    margin,
    viewportW,
    viewportH,
    placement
  ) {
    const width = cardWidth;
    let left;

    if (placement === "beside-right") {
      left = targetRect.right + margin;
      if (left + width > viewportW - margin) {
        left = Math.max(margin, targetRect.left + margin);
      }
    } else {
      left = targetRect.left - width - margin;
      if (left < margin) {
        left = Math.max(margin, targetRect.right + margin);
        if (left + width > viewportW - margin) {
          left = Math.max(margin, targetRect.left + margin);
        }
      }
    }

    let top = targetRect.top + margin;
    top = Math.max(margin, Math.min(top, viewportH - cardHeight - margin));

    setCardPosition(left, top, width);
  }

  function positionCardFixedNearTarget(
    targetRect,
    cardHeight,
    cardWidth,
    margin,
    viewportW,
    viewportH,
    mobile,
    placement
  ) {
    if (!mobile && placement) {
      positionCardBesideTarget(
        targetRect,
        cardHeight,
        cardWidth,
        margin,
        viewportW,
        viewportH,
        placement
      );
      return;
    }

    const width = mobile ? viewportW - margin * 2 : cardWidth;

    let left = mobile
      ? margin
      : Math.min(
          targetRect.left + margin,
          viewportW - width - margin
        );
    left = Math.max(margin, Math.min(left, viewportW - width - margin));

    let top = targetRect.bottom + margin;
    if (top + cardHeight > viewportH - margin) {
      top = targetRect.top - cardHeight - margin;
    }
    top = Math.max(margin, Math.min(top, viewportH - cardHeight - margin));

    if (mobile) {
      card.classList.add("onboarding-card--mobile-dock");
    }

    setCardPosition(left, top, width);
  }

  function layoutCenterCard(viewportW, margin, animate) {
    resetCardStyles();
    mountCardToBody();
    card.classList.add("onboarding-card--center");
    if (!animate) {
      card.classList.add("onboarding-card--center-static");
    }
    card.style.position = "fixed";
    card.style.zIndex = "210";
    card.style.top = "50%";
    card.style.left = "50%";
    card.style.transform = "translate(-50%, -50%)";
    card.style.width = `${Math.min(isMobile() ? 360 : 300, viewportW - margin * 2)}px`;
    card.style.display = "block";
  }

  function layoutCard(step, targetRect) {
    const margin = 14;
    const { width: viewportW, height: viewportH } = getViewport();
    const cardWidth = Math.min(isMobile() ? 360 : 300, viewportW - margin * 2);
    const mobile = isMobile();

    if (!targetRect || step.id === "welcome" || step.finish) {
      layoutCenterCard(viewportW, margin, step.id === "welcome");
      return;
    }

    mountCardToBody();
    card.style.display = "block";
    const cardHeight = measureCardHeight(mobile, viewportW, cardWidth, margin);
    resetCardStyles();
    card.style.display = "block";

    if (step.id === "chat" && activeTarget) {
      positionChatStepCard(cardWidth, margin, viewportW, mobile);
    } else if (step.id === "form" && activeTarget) {
      positionFormStepCard(cardHeight, cardWidth, margin, viewportW, mobile);
    } else {
      positionCardFixedNearTarget(
        targetRect,
        cardHeight,
        cardWidth,
        margin,
        viewportW,
        viewportH,
        mobile,
        step.placement
      );
    }

    ensureCardVisible(mobile, step);
  }

  function positionCard(step, targetRect) {
    layoutCard(step, targetRect);
  }

  function renderStep() {
    if (!isTourActive()) return;

    const step = steps[stepIndex];
    if (!step) return;

    stepEl.textContent = `${stepIndex + 1} / ${steps.length}`;
    titleEl.textContent = step.title;
    textEl.textContent = step.text;
    nextBtn.textContent = step.finish ? "Start" : "Next";

    const targetRect = applyTarget(step);
    const isCenterStep = step.id === "welcome" || step.finish;

    if (isCenterStep) {
      layoutCard(step, targetRect);
      return;
    }

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        layoutCard(step, activeTarget?.getBoundingClientRect() ?? targetRect);
        requestAnimationFrame(() => ensureCardVisible(isMobile(), step));
      });
    });
  }

  function nextStep() {
    if (stepIndex >= steps.length - 1) {
      finishTour();
      return;
    }
    stepIndex += 1;
    renderStep();
  }

  function startTour() {
    steps = buildSteps();
    stepIndex = 0;
    root.classList.remove("hidden");
    root.setAttribute("aria-hidden", "false");
    document.body.classList.add("onboarding-active");
    renderStep();
  }

  function scheduleLayoutUpdate() {
    if (!isTourActive()) return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(renderStep, 120);
  }

  skipBtn.addEventListener("click", finishTour);
  nextBtn.addEventListener("click", nextStep);
  backdrop.addEventListener("click", finishTour);

  MOBILE_MQ.addEventListener("change", () => {
    if (!isTourActive()) return;
    steps = buildSteps();
    stepIndex = Math.min(stepIndex, steps.length - 1);
    scheduleLayoutUpdate();
  });

  window.addEventListener("resize", scheduleLayoutUpdate);
  window.addEventListener("orientationchange", scheduleLayoutUpdate);
  window.visualViewport?.addEventListener("resize", scheduleLayoutUpdate);
  window.visualViewport?.addEventListener("scroll", scheduleLayoutUpdate);

  document.addEventListener("keydown", (event) => {
    if (root.classList.contains("hidden")) return;
    if (event.key === "Escape") finishTour();
    if (event.key === "Enter") nextStep();
  });

  function scheduleTourStart() {
    if (!shouldRun()) return;
    setTimeout(startTour, 450);
  }

  document.addEventListener("docsrag:intro-closed", scheduleTourStart);
})();
