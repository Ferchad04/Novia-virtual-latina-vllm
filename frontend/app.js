"use strict";

/* Cliente de Neto: JavaScript vanilla, sin frameworks.
   Habla con el backend FastAPI (SSE por fetch + ReadableStream). */

const API_BASE = (window.NETO_API_BASE || "http://127.0.0.1:8001").replace(/\/$/, "");
const SESSION_KEY = "neto.session_id";
const MOODS = {
  neutral: "Neutral",
  emocionado: "Emocionado",
  molesto: "Molesto",
  enojado: "Enojado",
  calmado: "Calmado",
};

const els = {
  face: document.getElementById("face"),
  moodName: document.getElementById("mood-name"),
  meter: document.getElementById("meter"),
  meterFill: document.getElementById("meter-fill"),
  conn: document.getElementById("conn"),
  log: document.getElementById("log"),
  form: document.getElementById("composer"),
  input: document.getElementById("input"),
  send: document.getElementById("send"),
  reset: document.getElementById("reset"),
};

let sessionId = null;
let currentController = null; // AbortController de la respuesta en curso

/* ---------- Estado visual ---------- */

function setMood(emotion, anger) {
  const key = Object.hasOwn(MOODS, emotion) ? emotion : "neutral";
  document.body.dataset.state = key;
  els.moodName.textContent = MOODS[key];
  els.face.setAttribute("aria-label", `Cara de Neto, ánimo ${MOODS[key].toLowerCase()}`);
  const level = Math.max(0, Math.min(100, Number(anger) || 0));
  els.meterFill.style.width = `${level}%`;
  els.meter.setAttribute("aria-valuenow", String(level));
  return key;
}

/* ---------- Transcripción ---------- */

function scrollToEnd() {
  els.log.scrollTop = els.log.scrollHeight;
}

function addMessage(role, text, emotion) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  if (role === "neto") el.dataset.state = emotion || "neutral";
  el.textContent = text;
  els.log.append(el);
  scrollToEnd();
  return el;
}

function addNotice(text, kind) {
  const el = document.createElement("div");
  el.className = kind === "info" ? "notice info" : "notice";
  el.setAttribute("role", kind === "info" ? "note" : "alert");
  el.textContent = text;
  els.log.append(el);
  scrollToEnd();
  return el;
}

function renderHistory(messages) {
  els.log.replaceChildren();
  if (!messages.length) {
    addNotice("Escribe un mensaje para empezar la charla.", "info");
    return;
  }
  for (const m of messages) {
    addMessage(m.role === "assistant" ? "neto" : "user", m.content, m.emotion);
  }
}

/* ---------- API ---------- */

async function api(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error(`No se pudo conectar con el backend en ${API_BASE}. ¿Está corriendo uvicorn?`);
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body.detail) detail = String(body.detail);
    } catch (_) { /* respuesta sin JSON */ }
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }
  return response;
}

function readStoredSession() {
  try { return localStorage.getItem(SESSION_KEY); } catch (_) { return null; }
}

function storeSession(id) {
  try { localStorage.setItem(SESSION_KEY, id); } catch (_) { /* modo privado: se pierde al recargar */ }
}

async function createSession() {
  const data = await (await api("/api/session", { method: "POST" })).json();
  sessionId = data.session_id;
  storeSession(sessionId);
  setMood(data.state.emotion, data.state.anger);
  renderHistory([]);
}

async function restoreOrCreateSession() {
  const saved = readStoredSession();
  if (saved) {
    try {
      const data = await (await api(`/api/session/${encodeURIComponent(saved)}`)).json();
      sessionId = data.session_id;
      setMood(data.state.emotion, data.state.anger);
      renderHistory(data.messages);
      return;
    } catch (err) {
      if (err.status !== 404 && err.status !== 400) throw err;
    }
  }
  await createSession();
}

async function checkHealth() {
  try {
    const data = await (await api("/health")).json();
    const ok = data.vllm === "ok";
    els.conn.textContent = ok ? `Modelo conectado (${data.model})` : "El backend no alcanza vLLM";
    els.conn.classList.toggle("bad", !ok);
  } catch (err) {
    els.conn.textContent = "Backend sin conexión";
    els.conn.classList.add("bad");
  }
}

/* ---------- Streaming SSE ---------- */

function parseSseBlock(block) {
  let event = "message";
  const dataLines = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  if (!dataLines.length) return null;
  try {
    return { event, data: JSON.parse(dataLines.join("\n")) };
  } catch (_) {
    return null;
  }
}

async function streamChat(text) {
  addMessage("user", text);
  const bubble = addMessage("neto", "", document.body.dataset.state);
  bubble.classList.add("streaming");
  setBusy(true);

  currentController = new AbortController();
  let failed = false;

  try {
    const response = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
      signal: currentController.signal,
    });
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handle = (message) => {
      if (!message) return;
      const { event, data } = message;
      if (event === "state") {
        const key = setMood(data.emotion, data.anger);
        bubble.dataset.state = key;
      } else if (event === "token") {
        bubble.append(document.createTextNode(data.text));
        scrollToEnd();
      } else if (event === "error") {
        failed = true;
        addNotice(data.message);
      } else if (event === "done") {
        setMood(data.state.emotion, data.state.anger);
      }
    };

    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        handle(parseSseBlock(buffer.slice(0, idx)));
        buffer = buffer.slice(idx + 2);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      failed = true;
      addNotice(err.status === 409 ? "Neto sigue respondiendo. Espera a que termine." : err.message);
    }
  } finally {
    bubble.classList.remove("streaming");
    if (!bubble.textContent) bubble.remove();
    currentController = null;
    setBusy(false);
    if (failed) await checkHealth();
    els.input.focus();
  }
}

/* ---------- Controles ---------- */

function setBusy(busy) {
  els.send.textContent = busy ? "Detener" : "Enviar";
  els.send.classList.toggle("stop", busy);
  els.send.type = busy ? "button" : "submit";
  els.input.disabled = busy;
  els.reset.disabled = busy;
}

function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 144)}px`;
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = els.input.value.trim();
  if (!text || !sessionId || currentController) return;
  els.input.value = "";
  autosize();
  streamChat(text);
});

els.send.addEventListener("click", () => {
  if (currentController) currentController.abort();
});

els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    els.form.requestSubmit();
  }
});
els.input.addEventListener("input", autosize);

els.reset.addEventListener("click", async () => {
  if (!sessionId) return;
  try {
    const data = await (await api(`/api/session/${encodeURIComponent(sessionId)}/reset`, { method: "POST" })).json();
    setMood(data.state.emotion, data.state.anger);
    renderHistory([]);
  } catch (err) {
    addNotice(err.message);
  }
});

/* ---------- Arranque ---------- */

(async function init() {
  setMood("neutral", 0);
  await checkHealth();
  try {
    await restoreOrCreateSession();
  } catch (err) {
    addNotice(err.message);
  }
  els.input.focus();
})();
