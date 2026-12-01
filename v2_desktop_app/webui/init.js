/* RAVAN power-up overlay. Renders ONLY what the backend publishes (SSE "init" events from startup.py). */
"use strict";
window.RavanInit = (() => {
  const $ = (id) => document.getElementById(id);
  const IDX = { link: "01", tilt: "02", pan: "03", trigger: "04", vision: "05", detect: "06", verify: "07" };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let S = null, gotAt = 0, shown = null, phase = "boot", active = true, finaleStarted = false, identT = 0;
  const needle = { v: null };
  const results = {};
  document.body.classList.add("initialising");

  // ------------------------------------------------ identity
  const word = $("iniWord"), letters = "RAVAN";
  word.innerHTML = [...letters].map(() => "<span>&nbsp;</span>").join("");
  const glyphs = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#/<>";
  function decode() {
    const spans = [...word.children], t0 = performance.now();
    const step = (now) => {
      let done = 0;
      spans.forEach((s, i) => {
        const end = 120 + i * 110 + 260;
        if (now - t0 >= end || reduced) { if (s.textContent !== letters[i]) { s.textContent = letters[i]; s.classList.add("lock"); } done++; }
        else if (now - t0 > i * 110) s.textContent = glyphs[(Math.random() * glyphs.length) | 0];
      });
      if (done < spans.length) requestAnimationFrame(step);
      else { $("iniIdent").classList.add("ruled"); setTimeout(unfold, 120); }
    };
    requestAnimationFrame(step);
  }
  function unfold() { [...document.querySelectorAll(".ini-exp .w")].forEach((w, i) => setTimeout(() => w.classList.add("open"), i * 90)); }
  decode();
  identT = performance.now();

  // ------------------------------------------------ background: grid + slow scan beam
  const fx = $("iniFx"), g = fx.getContext("2d");
  function bg(now) {
    if (!active) return;
    requestAnimationFrame(bg);
    const d = devicePixelRatio || 1, w = innerWidth, h = innerHeight;
    if (fx.width !== w * d) { fx.width = w * d; fx.height = h * d; }
    g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
    g.strokeStyle = "rgba(70,224,255,0.045)"; g.lineWidth = 1;
    for (let x = 0; x < w; x += 64) { g.beginPath(); g.moveTo(x + .5, 0); g.lineTo(x + .5, h); g.stroke(); }
    for (let y = 0; y < h; y += 64) { g.beginPath(); g.moveTo(0, y + .5); g.lineTo(w, y + .5); g.stroke(); }
    g.fillStyle = "rgba(70,224,255,0.25)";
    for (let x = 64; x < w; x += 256) for (let y = 64; y < h; y += 256) { g.fillRect(x - 4, y, 9, 1); g.fillRect(x, y - 4, 1, 9); }
    if (!reduced) {
      const y = ((now / 4200) % 1) * (h + 200) - 100, gr = g.createLinearGradient(0, y - 90, 0, y);
      gr.addColorStop(0, "rgba(70,224,255,0)"); gr.addColorStop(1, "rgba(70,224,255,0.07)");
      g.fillStyle = gr; g.fillRect(0, y - 90, w, 90); g.fillStyle = "rgba(70,224,255,0.25)"; g.fillRect(0, y, w, 1);
    }
    viz(now);
    clock();
  }
  requestAnimationFrame(bg);

  // ------------------------------------------------ stage visual (driven by real telemetry)
  const vc = $("iniViz"), vg = vc.getContext("2d");
  function dial(w, h, lo, hi, val, marks, startA, endA, label, readout) {
    const cx = w / 2, cy = h * 0.62, R = Math.min(w, h) * 0.38;
    const ang = (v) => startA + (endA - startA) * ((v - lo) / (hi - lo));
    vg.lineWidth = 1; vg.strokeStyle = "rgba(70,224,255,0.25)";
    vg.beginPath(); vg.arc(cx, cy, R, Math.min(startA, endA), Math.max(startA, endA)); vg.stroke();
    for (let v = Math.ceil(lo / 5) * 5; v <= hi; v += 5) {
      const a = ang(v), l = v % 15 === 0 ? 12 : 6;
      vg.strokeStyle = `rgba(70,224,255,${v % 15 === 0 ? 0.6 : 0.25})`;
      vg.beginPath(); vg.moveTo(cx + Math.cos(a) * R, cy + Math.sin(a) * R); vg.lineTo(cx + Math.cos(a) * (R - l), cy + Math.sin(a) * (R - l)); vg.stroke();
    }
    for (const [v, col, txt] of marks) {
      const a = ang(v);
      vg.strokeStyle = col; vg.lineWidth = 2; vg.beginPath(); vg.moveTo(cx + Math.cos(a) * (R + 4), cy + Math.sin(a) * (R + 4));
      vg.lineTo(cx + Math.cos(a) * (R + 16), cy + Math.sin(a) * (R + 16)); vg.stroke();
      vg.fillStyle = col; vg.font = "600 12px Rajdhani"; vg.textAlign = "center";
      vg.fillText(txt, cx + Math.cos(a) * (R + 30), cy + Math.sin(a) * (R + 30) + 4);
    }
    if (val != null) {
      needle.v = needle.v == null ? val : needle.v + (val - needle.v) * 0.25;
      const a = ang(needle.v);
      vg.strokeStyle = "#e8f4ff"; vg.lineWidth = 2.5; vg.shadowColor = "#46e0ff"; vg.shadowBlur = 14;
      vg.beginPath(); vg.moveTo(cx, cy); vg.lineTo(cx + Math.cos(a) * (R - 6), cy + Math.sin(a) * (R - 6)); vg.stroke(); vg.shadowBlur = 0;
      vg.fillStyle = "#46e0ff"; vg.beginPath(); vg.arc(cx, cy, 5, 0, 7); vg.fill();
    }
    vg.textAlign = "left"; vg.fillStyle = "#7f97a8"; vg.font = "500 12px 'JetBrains Mono'"; vg.fillText(label, 16, h - 18);
    vg.textAlign = "right"; vg.fillStyle = "#e8f4ff"; vg.font = "500 30px 'JetBrains Mono'"; vg.fillText(readout, w - 18, h - 14); vg.textAlign = "left";
  }
  function viz(now) {
    if (!S || !S.stage) return;
    const box = vc.getBoundingClientRect(), d = devicePixelRatio || 1, w = box.width, h = box.height;
    if (!w) return;
    if (vc.width !== Math.round(w * d)) { vc.width = Math.round(w * d); vc.height = Math.round(h * d); }
    vg.setTransform(d, 0, 0, d, 0, 0); vg.clearRect(0, 0, w, h);
    const st = S.stages.find((s) => s.key === S.stage) || {}, det = st.detail || {}, sv = S.servo, L = S.limits;
    const cam = S.stage === "vision" || S.stage === "detect";
    $("iniVizBox").classList.toggle("cam", cam);
    if (S.stage === "tilt" && L) {
      const v = sv ? sv.y1 : null;
      dial(w, h, L.y1[0], L.y1[1], v, [[L.y1[2], "#46e0ff", "LEVEL"], [det.up ?? L.y1[2], "#ffb547", "UP"], [det.down ?? L.y1[2], "#ffb547", "DOWN"]],
        Math.PI * 0.85, Math.PI * 1.15 + Math.PI * 0.3, `Y1 ${v != null ? v.toFixed(1) : "--"}°  Y2 ${sv ? sv.y2.toFixed(1) : "--"}°  · ARDUINO TELEMETRY`,
        v != null ? `${(L.y1[2] - v) >= 0 ? "+" : ""}${(L.y1[2] - v).toFixed(1)}°` : "--");
    } else if (S.stage === "pan" && L) {
      const v = sv ? sv.x : null;
      dial(w, h, L.x[0], L.x[1], v, [[L.x[2], "#46e0ff", "BORESIGHT"], [det.left ?? L.x[2], "#ffb547", "LEFT"], [det.right ?? L.x[2], "#ffb547", "RIGHT"]],
        det.dir === -1 ? Math.PI * 2 : Math.PI, det.dir === -1 ? Math.PI : Math.PI * 2, `X ${v != null ? v.toFixed(1) : "--"}° · ARDUINO TELEMETRY`,
        v != null ? `${(det.dir || 1) * (v - L.x[2]) >= 0 ? "+" : ""}${((det.dir || 1) * (v - L.x[2])).toFixed(1)}°` : "--");
    } else if (S.stage === "trigger" && L) {
      const v = sv && sv.trig != null ? sv.trig : null;
      dial(w, h, 20, 110, v, [[L.trig[2], "#46e0ff", "REST"], [L.trig[4], "#ffb547", "TEST"], [L.trig[3], "#ff4636", "LOCK"]],
        Math.PI, Math.PI * 2, "TRIGGER · ARDUINO CONFIRMED", v != null ? `${v.toFixed(0)}°` : "--");
    } else if (S.stage === "link") {
      const y = h / 2, x0 = w * 0.18, x1 = w * 0.82;
      vg.strokeStyle = "rgba(70,224,255,0.3)"; vg.strokeRect(x0 - 60, y - 34, 120, 68); vg.strokeRect(x1 - 60, y - 34, 120, 68);
      vg.fillStyle = "#e8f4ff"; vg.font = "600 14px Rajdhani"; vg.textAlign = "center";
      vg.fillText("RAVAN HOST", x0, y + 5); vg.fillText("ARDUINO", x1, y + 5);
      vg.strokeStyle = "rgba(70,224,255,0.2)"; vg.beginPath(); vg.moveTo(x0 + 60, y); vg.lineTo(x1 - 60, y); vg.stroke();
      (S.log || []).slice(-8).forEach((e) => {
        const age = (S.t - e.t) + (performance.now() - gotAt) / 1000; if (age > 1.2 || age < 0) return;
        const k = age / 1.2, rx = e.d === "RX", x = rx ? x1 - 60 - k * (x1 - x0 - 120) : x0 + 60 + k * (x1 - x0 - 120);
        vg.fillStyle = rx ? "#e8f4ff" : "#46e0ff"; vg.beginPath(); vg.arc(x, y + (rx ? 8 : -8), 4, 0, 7); vg.fill();
      });
      vg.textAlign = "left";
    } else if (S.stage === "detect" && S.preview_dets && det.w) {
      const sx = w / det.w, sy = h / det.h;
      for (const b of S.preview_dets) {
        const foe = b.k === det.foe; vg.strokeStyle = foe ? "#ff4636" : "#46e0ff"; vg.lineWidth = 2;
        vg.strokeRect(b.b[0] * sx, b.b[1] * sy, (b.b[2] - b.b[0]) * sx, (b.b[3] - b.b[1]) * sy);
        vg.fillStyle = foe ? "#ff4636" : "#46e0ff"; vg.font = "600 12px Rajdhani";
        vg.fillText(`${foe ? "FOE" : "FRIENDLY"} ${(b.c * 100).toFixed(0)}%`, b.b[0] * sx + 4, b.b[1] * sy - 6);
      }
    } else if (S.stage === "verify") {
      const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.32, done = S.stages.filter((s) => ["ok", "warn", "skip"].includes(s.status)).length;
      for (let i = 0; i < 7; i++) {
        const a0 = -Math.PI / 2 + i * (Math.PI * 2 / 7) + 0.04, a1 = a0 + Math.PI * 2 / 7 - 0.08;
        vg.strokeStyle = i < done ? "#46e0ff" : "rgba(70,224,255,0.15)"; vg.lineWidth = 8; vg.beginPath(); vg.arc(cx, cy, R, a0, a1); vg.stroke();
      }
    }
  }

  // ------------------------------------------------ DOM render
  function clock() {
    if (!S) return;
    const t = S.verdict ? S.verdict.t : S.t + (performance.now() - gotAt) / 1000;
    $("iniT").innerHTML = `T+${t.toFixed(2).padStart(5, "0")}<small>s</small>`;
    $("iniMicroT").textContent = `T+ ${t.toFixed(3)} s`;
    const span = Math.max(10.5, t + 0.3);
    $("iniHead").style.left = `${Math.min(100, (t / span) * 100)}%`; $("iniHeadT").textContent = `T+${t.toFixed(1)} s`;
    document.querySelectorAll(".ini-time .seg").forEach((el, i) => {
      const a = S.timeline[i].start, b = i + 1 < S.timeline.length ? S.timeline[i + 1].start : 10.0;
      el.style.left = `${(a / span) * 100}%`; el.style.width = `${((b - a) / span) * 100}%`;
    });
    $("iniGoal").style.left = `${(10 / span) * 100}%`;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function renderStage() {
    const st = S.stages.find((s) => s.key === S.stage);
    if (!st) return;
    if (shown !== st.key) {
      const card = $("iniCard"); card.classList.add("swap"); needle.v = null;
      setTimeout(() => {
        shown = st.key; $("iniIx").textContent = IDX[st.key]; $("iniH").textContent = st.title; $("iniSub").textContent = st.sub;
        $("iniLines").innerHTML = ""; card.classList.remove("swap"); lines(st);
      }, reduced ? 0 : 200);
      return;
    }
    lines(st);
  }
  function lines(st) {
    const ul = $("iniLines");
    for (const ln of st.lines) {
      let li = ul.querySelector(`[data-id="${ln.id}"]`);
      if (!li) { li = document.createElement("li"); li.dataset.id = ln.id; li.innerHTML = '<span class="l"></span><span class="dl"></span><span class="v"></span>'; ul.appendChild(li); }
      if (ln.check) li.classList.add("chk");
      const prev = li.dataset.s;
      li.dataset.s = ln.state;
      li.querySelector(".l").textContent = ln.label;
      li.querySelector(".v").textContent = ln.value;
      li.querySelector(".v").title = ln.value;
      if (prev && prev !== ln.state && ln.state === "ok") { li.classList.remove("flash"); void li.offsetWidth; li.classList.add("flash"); }
      let ms = li.querySelector(".ms");
      if (ln.done_ms != null) { if (!ms) { ms = document.createElement("span"); ms.className = "ms"; li.appendChild(ms); } ms.textContent = `ACK ${ln.ack_ms} ms · SETTLED ${ln.done_ms} ms · CONFIRMED BY ARDUINO`; }
    }
  }
  function renderRail() {
    $("iniRail").innerHTML = S.stages.map((s) => `<li data-s="${s.status}"><span class="n">${IDX[s.key]}</span><span class="t">${esc(s.title)}</span>` +
      `<span class="d">${s.t_end != null && s.t_start != null ? (s.t_end - s.t_start).toFixed(2) + " s" : ""}</span></li>`).join("");
    document.querySelectorAll(".ini-time .seg").forEach((el, i) => { el.dataset.s = S.stages[i].status; });
    $("iniWire").innerHTML = (S.log || []).slice(-22).map((e) => `<li data-d="${e.d}"><span class="t">${e.t.toFixed(3)}</span><span class="d">${e.d}</span>${esc(e.m)}</li>`).join("");
    if (S.host && S.host.gpu) $("iniGpu").textContent = S.host.gpu.toUpperCase();
  }
  function renderFinal() {
    const v = S.verdict, tiles = $("iniTiles");
    if (!tiles.children.length) {
      tiles.innerHTML = S.summary.map((t) => `<div class="ini-tile" data-s="${t.state}"><span class="k">${esc(t.label)}</span><span class="v">${esc(t.value)}</span></div>`).join("");
      [...tiles.children].forEach((el, i) => setTimeout(() => el.classList.add("on"), 120 + i * 95));
      S.summary.forEach((t) => { results[t.key] = t.state; });
      setTimeout(() => { const el = $("iniVerdict"); el.textContent = v.title; el.dataset.s = v.ok ? (v.warnings.length ? "warn" : "ok") : "fail"; el.classList.add("on"); }, 950);
      $("iniFaults").innerHTML = v.faults.map((f) => `<li>${esc(f.toUpperCase())}</li>`).join("") + v.warnings.map((f) => `<li class="w">ADVISORY · ${esc(f.toUpperCase())}</li>`).join("");
      $("iniPrompt").innerHTML = v.fatal ? "<kbd>Q</kbd>SHUT DOWN" : v.continue ? "<kbd>ENTER</kbd>CONTINUE · MOTION + FIRE CONTROL INHIBITED <kbd>Q</kbd>SHUT DOWN" : "";
    }
  }

  // ------------------------------------------------ finale -> live HUD
  function finale(post) {
    if (finaleStarted) return; finaleStarted = true;
    const root = $("ini"), ident = $("iniIdent");
    setTimeout(() => {
      $("iniFinal").classList.add("fade");
      root.classList.remove("run");
      ident.style.transition = "none"; ident.style.opacity = "1"; ident.style.transform = "translate(-50%, -50%)";
    }, reduced ? 0 : 1900);
    setTimeout(() => {                                       // the title docks into the HUD header, the HUD powers up behind it
      const brand = document.querySelector("#app .brand").getBoundingClientRect(), r = ident.getBoundingClientRect();
      const k = brand.height / r.height * 1.6;
      ident.style.transition = "transform 800ms cubic-bezier(.7,0,.15,1), opacity 700ms 300ms";
      ident.style.transform = `translate(${brand.left - r.left - r.width * 0.0}px, ${brand.top - r.top}px) scale(${Math.max(0.12, k)})`;
      ident.style.opacity = "0";
      document.body.classList.remove("initialising"); $("app").classList.add("reveal");
      root.classList.add("see-through");
      setTimeout(() => { root.classList.add("gone"); active = false; if (post) post(); }, 900);
    }, reduced ? 50 : 3300);
  }

  function update(state) {
    S = state; gotAt = performance.now();
    if (!active) return;
    const root = $("ini");
    if (S.phase === "live" && !finaleStarted && !S.verdict) {                // page (re)loaded after the power-up: no replay
      root.classList.add("gone"); document.body.classList.remove("initialising"); active = false; return;
    }
    if (S.phase === "stages" && phase === "boot") {
      const wait = Math.max(0, 1100 - (performance.now() - identT));          // let the identity finish assembling
      setTimeout(() => root.classList.add("run"), wait);
      phase = "stages";
    }
    if (S.stage) renderStage();
    renderRail();
    if (S.verdict && phase !== "final") { phase = "final"; root.classList.add("final"); root.classList.remove("run"); }
    if (S.verdict) renderFinal();
    if (S.phase === "live" && S.verdict) finale(window.RavanInit.onLive);
  }
  return { update, results, get active() { return active; }, onLive: null };
})();
