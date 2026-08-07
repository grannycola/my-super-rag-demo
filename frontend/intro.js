(() => {
  const STORAGE_KEY = "docsrag-intro-v1";
  const AUTO_CLOSE_MS = 5200;

  const root = document.getElementById("intro");
  if (!root) return;

  const nameEl = document.getElementById("intro-name");
  const continueBtn = document.getElementById("intro-continue");
  const backdrop = document.getElementById("intro-backdrop");

  let closing = false;
  let autoTimer = null;

  function shouldShow() {
    if (new URLSearchParams(window.location.search).has("intro")) return true;
    return sessionStorage.getItem(STORAGE_KEY) !== "1";
  }

  function splitIntoLetterSpans(text, className, startIndex) {
    let index = startIndex;
    return [...text].map((char) => {
      const span = document.createElement("span");
      span.className = className;
      span.textContent = char === " " ? "\u00a0" : char;
      span.style.setProperty("--i", String(index));
      index += 1;
      return span;
    });
  }

  function buildName() {
    if (!nameEl) return;

    nameEl.replaceChildren();

    const line = document.createElement("span");
    line.className = "intro-name-line";
    line.setAttribute("aria-hidden", "true");
    splitIntoLetterSpans("Найчук Ярослав", "intro-letter", 0).forEach((el) => {
      line.appendChild(el);
    });

    nameEl.appendChild(line);
  }

  function notifyClosed() {
    document.dispatchEvent(new CustomEvent("docsrag:intro-closed"));
  }

  function closeIntro() {
    if (closing) return;
    closing = true;
    clearTimeout(autoTimer);

    sessionStorage.setItem(STORAGE_KEY, "1");
    root.classList.add("intro--closing");
    document.body.classList.remove("intro-active");

    window.setTimeout(() => {
      root.classList.add("hidden");
      root.setAttribute("aria-hidden", "true");
      notifyClosed();
    }, 700);
  }

  function openIntro() {
    buildName();
    root.classList.remove("hidden", "intro--closing");
    root.setAttribute("aria-hidden", "false");
    document.body.classList.add("intro-active");
    autoTimer = window.setTimeout(closeIntro, AUTO_CLOSE_MS);
  }

  continueBtn?.addEventListener("click", closeIntro);
  backdrop?.addEventListener("click", closeIntro);

  document.addEventListener("keydown", (event) => {
    if (root.classList.contains("hidden") || closing) return;
    if (event.key === "Enter" || event.key === " " || event.key === "Escape") {
      event.preventDefault();
      closeIntro();
    }
  });

  if (!shouldShow()) {
    root.classList.add("hidden");
    root.setAttribute("aria-hidden", "true");
    notifyClosed();
    return;
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", openIntro);
  } else {
    openIntro();
  }
})();
