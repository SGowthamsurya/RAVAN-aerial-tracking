/* RAVAN 1.0 HUD engine. Data: GET /stream.mjpg (raw feed), GET /events (SSE JSON per frame), POST /api/key. */
"use strict";

const C = { ion: "#46e0ff", arc: "#1f6fff", signal: "#e8f4ff", dim: "#7f97a8", dim2: "#4d6474", caution: "#ffb547", threat: "#ff4636" };
const rgba = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
const $ = (id) => document.getElementById(id);
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const easeOut = (t) => 1 - Math.pow(1 - clamp(t, 0, 1), 3);
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let S = null;                 // latest snapshot
let lastMsg = 0;
const hist = { fps: [], lat: [] };
const tgt = { id: null, t0: 0, box: null, lockT: 0, lostT: 0, prevShots: 0, fireT: -10, blips: [] };

/* ------------------------------------------------------------------ data */
function connect() {
  const es = new EventSource("/events");
  es.onmessage = (e) => { try { onSnap(JSON.parse(e.data)); } catch (_) {} };
  es.addEventListener("init", (e) => { try { RavanInit.update(JSON.parse(e.data)); } catch (err) { console.error(err); } });
  es.onerror = () => { es.close(); setTimeout(connect, 1000); };
}
connect();
const feed = $("feed");
function startFeed() { feed.src = "/stream.mjpg?" + Date.now(); }
feed.onload = () => $("nofeed").classList.add("hide");
feed.onerror = () => { $("nofeed").classList.remove("hide"); setTimeout(startFeed, 1200); };
startFeed();

function onSnap(s) {
  S = s; lastMsg = performance.now();
  push(hist.fps, s.sys.fps, 120); push(hist.lat, s.sys.e2e_ms, 120);
  const t = s.target;
  if (t) {
    if (t.id !== tgt.id) { tgt.id = t.id; tgt.t0 = performance.now(); tgt.box = t.b.slice(); tgt.lockT = 0; }
    if (t.m && !tgt.lockT && performance.now() - tgt.t0 > 650) tgt.lockT = performance.now();
    tgt.lostT = 0;
  } else if (tgt.id !== null && !tgt.lostT) { tgt.lostT = performance.now(); }
  if (s.shot && s.shot.shots > tgt.prevShots) { tgt.fireT = performance.now(); toast(`Round ${String(s.shot.shots).padStart(2, "0")} away`); }
  if (s.shot) tgt.prevShots = s.shot.shots;
  renderPanels(s);
}
const push = (a, v, n) => { a.push(v); if (a.length > n) a.shift(); };

/* ------------------------------------------------------------------ panels (DOM) */
function threatLevel(s) {
  const foes = s.dets.filter((d) => d.k === s.foe_id).length;
  const ph = s.shot ? s.shot.phase : "";
  if (ph === "AIMING" || ph === "FIRING") return [4, "Engaging"];
  if (ph === "STABILISING") return [3, "Target held"];
  if (s.state === "TRACKING") return [2, "Tracking"];
  if (foes) return [1, "Contact"];
  return [0, "Airspace clear"];
}
function renderPanels(s) {
  const [lvl, label] = threatLevel(s);
  const th = $("threat"); th.dataset.level = lvl; $("threatState").textContent = label;
  [...th.querySelectorAll(".t-bars i")].forEach((b, i) => {
    b.style.background = i < lvl + 1 ? (lvl >= 3 ? C.threat : lvl >= 1 ? C.caution : C.ion) : "rgba(70,224,255,0.12)"; });

  const rows = [
    ["Vision core", s.sys.fps > 1 ? ["ok", "online"] : ["bad", "offline"]],
    ["Camera", s.sys.cam_fps > 5 ? ["ok", `${s.sys.cam_fps.toFixed(0)} hz`] : ["bad", "no frames"]],
    ["Tracking", s.state === "TRACKING" ? ["ok", "locked"] : s.state === "SEARCHING" ? ["ok", "scanning"] : ["warn", s.state.toLowerCase().replace("_", " ")]],
    ["Arduino", s.sys.link === "READY" ? ["ok", s.sys.rtt ? `${s.sys.rtt.toFixed(1)} ms` : "online"] : ["bad", s.sys.link.toLowerCase()]],
    ["Servos", s.sys.safe.length ? ["bad", "safe idle"] : s.sys.motion ? ["ok", "ready"] : ["warn", "hold"]],
    ["Trigger", s.shot ? (s.shot.locked ? ["ok", "locked"] : ["warn", "open"]) : ["warn", "off"]],
  ];
  $("sys").innerHTML = rows.map(([n, [st, v]]) => `<li data-s="${st}"><i class="dot"></i><span class="name">${n}</span><span class="st">${v}</span></li>`).join("");

  $("fps").textContent = s.sys.fps.toFixed(1);
  $("infer").textContent = `${s.sys.infer_ms.toFixed(1)} ms`;
  $("e2e").textContent = `${s.sys.e2e_ms.toFixed(1)} ms`;
  $("model").textContent = s.sys.model;
  $("tracker").textContent = s.sys.tracker.toUpperCase();
  $("predictor").textContent = s.sys.predictor;
  $("confmin").textContent = s.sys.conf_min.toFixed(2);
  $("camera").textContent = s.sys.camera.replace(/^camera #\d+ /, "").replace(/'/g, "");
  $("metaRes").textContent = `${s.w}x${s.h}  ${s.sys.cam_fps.toFixed(0)} fps`;
  $("metaTrack").textContent = s.state.replace("_", " ").toLowerCase();
  const nf = s.dets.length; $("metaDets").textContent = `${nf} contact${nf === 1 ? "" : "s"}`;

  const t = s.target, sh = s.shot;
  if (t) {
    $("tgtId").textContent = `TGT-${String(t.id).padStart(3, "0")}`;
    const tag = $("tgtTag"); tag.className = "tag " + (t.m ? (t.friendly ? "friend" : "foe") : "lost"); tag.textContent = t.m ? "Hostile" : "Coasting";
    $("conf").textContent = `${(t.c * 100).toFixed(0)} %`; $("confBar").style.width = `${t.c * 100}%`;
  } else {
    $("tgtId").textContent = "No contact"; $("tgtTag").className = "tag"; $("tgtTag").textContent = "";
    $("conf").textContent = "--"; $("confBar").style.width = "0";
  }
  $("range").textContent = sh && sh.range ? sh.range.toFixed(0) : "--";
  $("rangeMethod").textContent = sh && sh.range && sh.method ? sh.method : "";
  $("orient").textContent = s.body ? `${s.body.ang.toFixed(0)}°  ${sh && sh.pose_txt ? sh.pose_txt : ""}` : "--";
  $("bearing").textContent = s.radar.az !== null ? `${s.radar.az >= 0 ? "+" : ""}${s.radar.az.toFixed(1)}°` : "--";
  $("drop").textContent = sh && sh.drop != null ? `${sh.drop.toFixed(1)} cm` : "--";
  $("elev").textContent = sh && sh.elev != null ? `${sh.elev >= 0 ? "+" : ""}${sh.elev.toFixed(1)}°` : "--";
  const ms = s.manual && s.manual.on ? s.manual.sol : null;
  $("solution").textContent = ms ? `${turnText(ms.turn[0], 0)}  ${turnText(ms.turn[1], 1)}`
    : sh && sh.goto ? `P ${sh.goto[0].toFixed(1)}°  T ${sh.goto[1].toFixed(1)}°` : sh && sh.impact ? `${sh.impact[1] >= 0 ? "+" : ""}${sh.impact[1].toFixed(0)} px` : "--";

  if (sh) {
    const tr = $("trig"); tr.dataset.s = sh.locked ? "locked" : "open";
    $("trigVal").textContent = `${sh.trigger.toFixed(0)}°`; $("trigState").textContent = sh.locked ? "locked" : sh.phase === "LOADING" ? "loading" : "released";
    const manual = s.manual && s.manual.on, md = $("mode");
    md.dataset.auto = manual ? "m" : sh.auto ? 1 : 0; $("modeVal").textContent = manual ? "Manual" : sh.auto ? "Auto" : "Auto fire off";
    $("shots").textContent = `${sh.shots} shot${sh.shots === 1 ? "" : "s"}`;
    $("fLabel").textContent = sh.locked ? "Fire" : "Fire (empty)";
    $("mLabel").textContent = manual ? "Exit manual" : "Manual";
    const step = { LOADING: 0, TRACK: 1, STABILISING: 2, AIMING: 3, FIRING: 4, EMPTY: 4 }[sh.phase];
    [...$("seq").children].forEach((li, i) => { li.classList.toggle("on", i === step); li.classList.toggle("done", step !== undefined && i < step); });
  }
  drawSpark($("sparkFps"), hist.fps, C.ion, 0, 40);
  drawSpark($("sparkLat"), hist.lat, C.caution, 0, 30);
  drawGauge($("gPan"), s.servo.x, s.servo.xmin, s.servo.xmax);
  $("svX").textContent = `${s.servo.x.toFixed(1)}°`;
  $("svY").textContent = `${s.servo.y1.toFixed(1)}° / ${s.servo.y2.toFixed(1)}°`;
  $("svT").textContent = sh ? `${sh.trigger.toFixed(0)}° ${sh.locked ? "LOCKED" : "OPEN"}` : "--";
  const r = RavanInit.results, k = ["tilt", "pan", "trigger"].map((n) => r[n]).filter(Boolean);
  $("svChk").textContent = !k.length ? "--" : k.every((v) => v === "ok") ? "VERIFIED BY ARDUINO" : k.map((v) => v.toUpperCase()).join(" / ");
  drawGauge($("gTilt"), s.servo.y1, s.servo.ymin, s.servo.ymax);
}

// camera turn needed for the shot -> the arrow key to press: axis 0 = pan (+ right), 1 = tilt (+ down)
function turnText(v, axis) {
  const a = Math.abs(v), arrow = axis ? (v > 0 ? "\u25BC" : "\u25B2") : (v > 0 ? "\u25B6" : "\u25C0");
  const word = axis ? (v > 0 ? "DOWN" : "UP") : (v > 0 ? "RIGHT" : "LEFT");
  return a < 0.05 ? (axis ? "TILT OK" : "PAN OK") : `${arrow} ${word} ${a.toFixed(1)}°`;
}

function drawSpark(cv, data, col, lo, hi) {
  const g = cv.getContext("2d"), w = cv.width, h = cv.height;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = rgba(C.ion, 0.08); g.lineWidth = 1;
  for (let y = 0; y <= h; y += h / 3) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
  if (data.length < 2) return;
  const mx = Math.max(hi, ...data);
  g.beginPath();
  data.forEach((v, i) => { const x = (i / 119) * w, y = h - ((v - lo) / (mx - lo)) * (h - 4) - 2; i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.strokeStyle = col; g.lineWidth = 1.5; g.stroke();
  g.lineTo(((data.length - 1) / 119) * w, h); g.lineTo(0, h); g.closePath();
  const gr = g.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, rgba(col, 0.25)); gr.addColorStop(1, rgba(col, 0)); g.fillStyle = gr; g.fill();
}

function drawGauge(cv, v, lo, hi) {
  const g = cv.getContext("2d"), w = cv.width, h = cv.height, cx = w / 2, cy = h - 18, r = 74;
  g.clearRect(0, 0, w, h);
  const a0 = Math.PI * 1.05, a1 = Math.PI * 1.95, f = clamp((v - lo) / (hi - lo), 0, 1), av = a0 + (a1 - a0) * f;
  g.lineCap = "butt";
  g.strokeStyle = rgba(C.ion, 0.12); g.lineWidth = 6; g.beginPath(); g.arc(cx, cy, r, a0, a1); g.stroke();
  for (let i = 0; i <= 12; i++) {
    const a = a0 + (a1 - a0) * (i / 12), l = i % 3 === 0 ? 10 : 5;
    g.strokeStyle = rgba(C.ion, i % 3 === 0 ? 0.6 : 0.3); g.lineWidth = 1;
    g.beginPath(); g.moveTo(cx + Math.cos(a) * (r - 12), cy + Math.sin(a) * (r - 12)); g.lineTo(cx + Math.cos(a) * (r - 12 - l), cy + Math.sin(a) * (r - 12 - l)); g.stroke();
  }
  const mid = a0 + (a1 - a0) * ((90 - lo) / (hi - lo));
  g.strokeStyle = C.ion; g.lineWidth = 6; g.beginPath(); g.arc(cx, cy, r, Math.min(mid, av), Math.max(mid, av)); g.stroke();
  g.strokeStyle = C.signal; g.lineWidth = 2; g.beginPath(); g.moveTo(cx + Math.cos(av) * (r - 22), cy + Math.sin(av) * (r - 22)); g.lineTo(cx + Math.cos(av) * (r + 5), cy + Math.sin(av) * (r + 5)); g.stroke();
  g.fillStyle = C.signal; g.font = "500 20px 'JetBrains Mono', monospace"; g.textAlign = "center"; g.fillText(`${v.toFixed(1)}°`, cx, cy - 18);
}

/* ------------------------------------------------------------------ feed overlay (the centrepiece) */
const ov = $("ov"), og = ov.getContext("2d");
function fitOverlay() {
  const r = ov.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  if (ov.width !== Math.round(r.width * d) || ov.height !== Math.round(r.height * d)) { ov.width = Math.round(r.width * d); ov.height = Math.round(r.height * d); }
  return { w: r.width, h: r.height, d };
}

function brackets(g, x0, y0, x1, y1, len, col, lw, alpha = 1) {
  const L = Math.min(len, (x1 - x0) / 2.2, (y1 - y0) / 2.2);
  for (const [c, w] of [[`rgba(0,0,0,${0.55 * alpha})`, lw + 2.5], [rgba(col, alpha), lw]]) {
  g.strokeStyle = c; g.lineWidth = w;
  g.beginPath();
  g.moveTo(x0, y0 + L); g.lineTo(x0, y0); g.lineTo(x0 + L, y0);
  g.moveTo(x1 - L, y0); g.lineTo(x1, y0); g.lineTo(x1, y0 + L);
  g.moveTo(x1, y1 - L); g.lineTo(x1, y1); g.lineTo(x1 - L, y1);
  g.moveTo(x0 + L, y1); g.lineTo(x0, y1); g.lineTo(x0, y1 - L);
  g.stroke();
  }
}
function pill(g, x, y, text, col, size = 12) {          // centred tag on a dark plate: legible over any target colour
  g.font = `600 ${size}px Rajdhani, sans-serif`;
  const w = g.measureText(text).width + 16;
  g.fillStyle = "rgba(3,7,11,0.78)"; g.fillRect(x - w / 2, y - size - 4, w, size + 8);
  g.strokeStyle = rgba(col, 0.8); g.lineWidth = 1; g.strokeRect(x - w / 2 + 0.5, y - size - 3.5, w - 1, size + 7);
  g.fillStyle = col; g.textAlign = "center"; g.fillText(text, x, y + 1); g.textAlign = "left";
}
function label(g, x, y, text, col, size = 12, alpha = 1) {
  g.font = `600 ${size}px Rajdhani, sans-serif`;
  const w = g.measureText(text).width + 14;
  g.fillStyle = `rgba(3,7,11,${0.72 * alpha})`; g.fillRect(x, y - size - 7, w, size + 9);
  g.fillStyle = rgba(col, alpha); g.fillRect(x, y - size - 7, 2, size + 9);
  g.fillText(text, x + 8, y - 5);
  return w;
}
function mono(g, x, y, text, col, size = 11, align = "left", alpha = 1) {
  g.font = `500 ${size}px 'JetBrains Mono', monospace`; g.textAlign = align;
  g.shadowColor = `rgba(0,0,0,${0.9 * alpha})`; g.shadowBlur = 4; g.fillStyle = rgba(col, alpha); g.fillText(text, x, y);
  g.shadowBlur = 0; g.textAlign = "left";
}

function frame(now) {
  requestAnimationFrame(frame);
  const { w, h, d } = fitOverlay();
  const g = og;
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, w, h);
  if (!S) return;
  const sx = w / S.w, sy = h / S.h, cx = w / 2, cy = h / 2, t = now / 1000;
  const sh = S.shot || {}, phase = sh.phase || "";
  const stale = now - lastMsg > 1500;

  /* heading tape (pan) along the top edge */
  const az = S.radar.cam_az, fovH = S.radar.fov / 2, pxDeg = (w / 2) / Math.tan((fovH * Math.PI) / 180);
  g.strokeStyle = rgba(C.ion, 0.35); g.lineWidth = 1;
  for (let a = Math.ceil((az - fovH) / 5) * 5; a <= az + fovH; a += 5) {
    const x = cx + Math.tan(((a - az) * Math.PI) / 180) * pxDeg; const big = a % 15 === 0;
    g.beginPath(); g.moveTo(x, 18); g.lineTo(x, big ? 30 : 25); g.stroke();
    if (big) mono(g, x, 44, `${a > 0 ? "+" : ""}${a}`, C.ion, 10, "center", 0.6);
  }
  g.fillStyle = C.ion; g.beginPath(); g.moveTo(cx, 33); g.lineTo(cx - 5, 39); g.lineTo(cx + 5, 39); g.fill();
  mono(g, cx, 14, `BRG ${az >= 0 ? "+" : ""}${az.toFixed(1)}°`, C.signal, 11, "center", 0.85);

  /* pitch ladder on the right edge (tilt) */
  const pitch = -(S.servo.y1 - 90);
  for (let p = Math.ceil((pitch - 18) / 5) * 5; p <= pitch + 18; p += 5) {
    const y = cy - (p - pitch) * (pxDeg * Math.PI / 180) * 1.0;
    if (y < 50 || y > h - 30) continue;
    g.strokeStyle = rgba(C.ion, p === 0 ? 0.7 : 0.3); g.beginPath(); g.moveTo(w - 46, y); g.lineTo(w - (p % 10 === 0 ? 30 : 36), y); g.stroke();
    if (p % 10 === 0) mono(g, w - 52, y + 4, `${p > 0 ? "+" : ""}${p}`, C.ion, 10, "right", 0.55);
  }
  mono(g, w - 30, cy - 70, `ELV`, C.dim, 10, "right", 0.8);
  mono(g, w - 30, cy - 56, `${pitch >= 0 ? "+" : ""}${pitch.toFixed(1)}°`, C.signal, 11, "right", 0.9);

  /* other detections: thin brackets */
  const T = S.target;
  for (const det of S.dets) {
    const [x0, y0, x1, y1] = det.b;
    if (T && Math.abs(x0 - T.b[0]) < 6 && Math.abs(y0 - T.b[1]) < 6) continue;
    const foe = det.k === S.foe_id, col = foe ? C.caution : C.ion;
    brackets(g, x0 * sx, y0 * sy, x1 * sx, y1 * sy, 14, col, 1, 0.75);
    label(g, x0 * sx, y0 * sy - 4, `${foe ? "UNVERIFIED" : "FRIENDLY"}  ${(det.c * 100).toFixed(0)}%`, col, 11, 0.85);
  }

  /* the target: acquisition -> lock */
  if (T && !stale) {
    if (!tgt.box) tgt.box = T.b.slice();
    for (let i = 0; i < 4; i++) tgt.box[i] = lerp(tgt.box[i], T.b[i], 0.45);
    const [bx0, by0, bx1, by1] = tgt.box.map((v, i) => v * (i % 2 ? sy : sx));
    const bcx = (bx0 + bx1) / 2, bcy = (by0 + by1) / 2, bw = bx1 - bx0, bh = by1 - by0;
    const age = (now - tgt.t0) / 1000, conv = easeOut(age / 0.45);
    const locked = tgt.lockT && T.m, lockAge = locked ? (now - tgt.lockT) / 1000 : 0;
    const engaged = phase === "AIMING" || phase === "STABILISING";
    const col = !T.m ? C.caution : engaged || phase === "EMPTY" ? C.threat : locked ? C.ion : C.caution;
    // scan pulse on first sight
    if (age < 0.7) { g.strokeStyle = rgba(col, 0.6 * (1 - age / 0.7)); g.lineWidth = 1.5; g.beginPath(); g.arc(bcx, bcy, Math.max(bw, bh) * (0.4 + age * 1.6), 0, Math.PI * 2); g.stroke(); }
    // converging brackets
    const k = lerp(1.9, 1.0, conv), pad = 8;
    const ex0 = bcx - (bw / 2 + pad) * k, ex1 = bcx + (bw / 2 + pad) * k, ey0 = bcy - (bh / 2 + pad) * k, ey1 = bcy + (bh / 2 + pad) * k;
    if (locked) { g.shadowColor = rgba(col, 0.8); g.shadowBlur = 10; }
    brackets(g, ex0, ey0, ex1, ey1, 22, col, 2, conv);
    g.shadowBlur = 0;
    if (!T.m) { g.setLineDash([4, 6]); g.strokeStyle = rgba(C.caution, 0.6); g.strokeRect(ex0, ey0, ex1 - ex0, ey1 - ey0); g.setLineDash([]); }
    // side ticks + centre mark
    g.strokeStyle = rgba(col, 0.7 * conv); g.lineWidth = 1;
    g.beginPath(); g.moveTo(ex0 - 10, bcy); g.lineTo(ex0 - 2, bcy); g.moveTo(ex1 + 2, bcy); g.lineTo(ex1 + 10, bcy); g.stroke();
    // ID tag types itself in
    if (conv > 0.95) {
      const full = `TGT-${String(T.id).padStart(3, "0")}  HOSTILE  ${(T.c * 100).toFixed(0)}%`;
      const n = Math.floor(clamp((age - 0.45) / 0.35, 0, 1) * full.length);
      label(g, ex0, ey0 - 6, full.slice(0, n) + (n < full.length ? "_" : ""), col, 12);
      if (sh.range) mono(g, ex0, ey1 + 16, `RNG ${sh.range.toFixed(0)} cm`, C.signal, 11, "left", 0.85);
      if (S.body) mono(g, ex1, ey1 + 16, `ORI ${S.body.ang.toFixed(0)}°`, C.signal, 11, "right", 0.7);
    }
    // lock ring
    if (locked) {
      const R = clamp(Math.min(bw, bh) * 0.55 + 22, 34, 90), spin = reduced ? 0 : t * 0.9, grow = easeOut(lockAge / 0.35);
      for (const [c, lw] of [[`rgba(0,0,0,${0.5 * grow})`, 4.5], [rgba(col, 0.95 * grow), 2]]) {
        g.strokeStyle = c; g.lineWidth = lw;
        for (let i = 0; i < 3; i++) { const a = spin + (i * Math.PI * 2) / 3; g.beginPath(); g.arc(bcx, bcy, R * lerp(1.4, 1, grow), a, a + 0.75); g.stroke(); }
      }
      g.strokeStyle = rgba(col, 0.35 * grow); g.setLineDash([2, 5]); g.beginPath(); g.arc(bcx, bcy, R + 8, 0, Math.PI * 2); g.stroke(); g.setLineDash([]);
      if (lockAge < 1.4 && phase !== "STABILISING") mono(g, bcx, ey1 + 34, "LOCK", col, 13, "center", 1 - lockAge / 1.4);
    }
    // hold timer arc (target still -> 3 s)
    if (phase === "STABILISING") {
      const R = clamp(Math.min(bw, bh) * 0.55 + 22, 34, 90) + 16;
      g.strokeStyle = "rgba(0,0,0,0.55)"; g.lineWidth = 6; g.beginPath(); g.arc(bcx, bcy, R, 0, Math.PI * 2); g.stroke();
      g.strokeStyle = C.threat; g.lineWidth = 3; g.beginPath(); g.arc(bcx, bcy, R, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * sh.progress); g.stroke();
      pill(g, bcx, ey1 + 36, `HOLD STEADY  ${(sh.stable_s * (1 - sh.progress)).toFixed(1)} s`, C.threat, 13);
    }
    // body centroid + orientation axis
    if (S.body) {
      const px = S.body.cx * sx, py = S.body.cy * sy, a = (S.body.ang * Math.PI) / 180, L = Math.min(40, S.body.len * sy * 0.25);
      g.strokeStyle = rgba(C.signal, 0.55); g.lineWidth = 1;
      g.beginPath(); g.moveTo(px - Math.cos(a) * L, py + Math.sin(a) * L); g.lineTo(px + Math.cos(a) * L, py - Math.sin(a) * L); g.stroke();
      g.fillStyle = C.signal; g.beginPath(); g.moveTo(px, py - 4); g.lineTo(px + 4, py); g.lineTo(px, py + 4); g.lineTo(px - 4, py); g.fill();
    }
    // line from boresight to target
    g.strokeStyle = rgba(col, 0.25); g.setLineDash([3, 6]); g.beginPath(); g.moveTo(cx, cy); g.lineTo(bcx, bcy); g.stroke(); g.setLineDash([]);
  } else if (tgt.lostT && tgt.box && now - tgt.lostT < 1500) {
    const a = 1 - (now - tgt.lostT) / 1500, [x0, y0, x1, y1] = tgt.box.map((v, i) => v * (i % 2 ? sy : sx));
    g.setLineDash([5, 6]); brackets(g, x0, y0, x1, y1, 18, C.caution, 1.5, a); g.setLineDash([]);
    label(g, x0, y0 - 6, "SIGNAL LOST", C.caution, 12, a);
  } else if (!T) { tgt.box = null; }

  /* manual control: where to aim */
  const M = S.manual && S.manual.on ? S.manual : null;
  if (M) drawManual(g, M, sh, T, w, h, cx, cy, sx, sy, t, stale);

  /* impact point (firing solution) */
  if (!M && sh.impact && (phase === "STABILISING" || phase === "AIMING")) {
    const ix = cx + sh.impact[0] * sx, iy = cy + sh.impact[1] * sy, pulse = 1 + 0.15 * Math.sin(t * 6);
    for (const [c, lw] of [["rgba(0,0,0,0.6)", 4], [C.signal, 1.5]]) {
      g.strokeStyle = c; g.lineWidth = lw;
      g.beginPath(); g.arc(ix, iy, 9 * pulse, 0, Math.PI * 2); g.stroke();
      g.beginPath(); g.moveTo(ix - 16, iy); g.lineTo(ix - 6, iy); g.moveTo(ix + 6, iy); g.lineTo(ix + 16, iy); g.moveTo(ix, iy - 16); g.lineTo(ix, iy - 6); g.moveTo(ix, iy + 6); g.lineTo(ix, iy + 16); g.stroke();
    }
    g.fillStyle = C.threat; g.beginPath(); g.arc(ix, iy, 2.5, 0, Math.PI * 2); g.fill();
    label(g, ix + 22, iy + 8, "IMPACT", C.threat, 11);
  }

  /* boresight reticle */
  const rc = phase === "AIMING" || phase === "STABILISING" ? C.threat : phase === "LOADING" ? C.arc : C.ion;
  const spin = reduced ? 0 : t * 0.35;
  g.strokeStyle = rgba(rc, 0.85); g.lineWidth = 1.2;
  g.beginPath(); g.moveTo(cx - 34, cy); g.lineTo(cx - 10, cy); g.moveTo(cx + 10, cy); g.lineTo(cx + 34, cy); g.moveTo(cx, cy - 34); g.lineTo(cx, cy - 10); g.moveTo(cx, cy + 10); g.lineTo(cx, cy + 34); g.stroke();
  g.fillStyle = rc; g.fillRect(cx - 1, cy - 1, 2, 2);
  for (let i = 0; i < 4; i++) { const a = spin + i * Math.PI / 2; g.strokeStyle = rgba(rc, 0.55); g.beginPath(); g.arc(cx, cy, 46, a + 0.25, a + 1.2); g.stroke(); }
  g.strokeStyle = rgba(rc, 0.18); g.beginPath(); g.arc(cx, cy, 60, 0, Math.PI * 2); g.stroke();
  for (let i = 0; i < 36; i++) { const a = (i * Math.PI) / 18, l = i % 9 === 0 ? 8 : 3; g.strokeStyle = rgba(rc, i % 9 === 0 ? 0.6 : 0.25); g.beginPath(); g.moveTo(cx + Math.cos(a) * 60, cy + Math.sin(a) * 60); g.lineTo(cx + Math.cos(a) * (60 + l), cy + Math.sin(a) * (60 + l)); g.stroke(); }

  /* aiming: converging chevrons */
  if (phase === "AIMING") {
    const p = (t * 2) % 1;
    g.strokeStyle = rgba(C.threat, 1 - p); g.lineWidth = 2;
    const r = lerp(120, 64, p);
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      g.beginPath(); g.moveTo(cx + dx * r + dy * 10, cy + dy * r + dx * 10); g.lineTo(cx + dx * (r - 10), cy + dy * (r - 10)); g.lineTo(cx + dx * r - dy * 10, cy + dy * r - dx * 10); g.stroke();
    }
    pill(g, cx, T && (T.b[1] + T.b[3]) * sy / 2 < h * 0.55 ? h - 44 : 74, "COMPUTING FIRING SOLUTION", C.threat, 13);
  }

  /* loading countdown */
  if (phase === "LOADING") {
    const left = Math.max(0, sh.hold_s * (1 - sh.progress));
    g.fillStyle = "rgba(3,7,11,0.45)"; g.fillRect(0, 0, w, h);
    g.strokeStyle = rgba(C.arc, 0.25); g.lineWidth = 3; g.beginPath(); g.arc(cx, cy, 84, 0, Math.PI * 2); g.stroke();
    g.strokeStyle = C.ion; g.lineWidth = 3; g.beginPath(); g.arc(cx, cy, 84, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * (1 - sh.progress)); g.stroke();
    g.font = "800 76px Orbitron, sans-serif"; g.textAlign = "center"; g.fillStyle = C.signal; g.fillText(String(Math.ceil(left - 1e-3) || 0), cx, cy + 27);
    g.textAlign = "left"; pill(g, cx, cy + 124, "LOADING  TRIGGER OPEN", C.ion, 13);
    if (S.manual && S.manual.ret) pill(g, cx, cy + 154, "THEN BACK TO THE LAST TARGET", C.signal, 12);
  }
  if (sh.confirm) pill(g, cx, h - 76, "TRIGGER LOADED  PRESS R AGAIN TO RELEASE IT AND RELOAD", C.caution, 14);
  /* round expended */
  if (phase === "EMPTY") {
    const blink = Math.sin(t * 4) > 0 ? 1 : 0.6;
    g.globalAlpha = blink; pill(g, cx, h - 44, "ROUND EXPENDED  PRESS R TO RELOAD", C.caution, 15); g.globalAlpha = 1;
  }
  /* fire flash */
  const fa = (now - tgt.fireT) / 1000;
  if (fa < 1.4) {
    const k = 1 - fa / 1.4;
    g.fillStyle = rgba(C.threat, 0.3 * k * k); g.fillRect(0, 0, w, h);
    for (let i = 0; i < 3; i++) { const r = 60 + Math.max(0, fa - i * 0.12) * 420; g.strokeStyle = rgba(C.threat, k * (1 - i * 0.3)); g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.stroke(); }
    g.font = "800 34px Orbitron, sans-serif"; g.textAlign = "center"; g.shadowColor = "rgba(0,0,0,0.8)"; g.shadowBlur = 8;
    g.fillStyle = rgba(C.signal, Math.min(1, k * 1.6)); g.fillText(`ROUND ${String(sh.shots || 1).padStart(2, "0")} AWAY`, cx, cy - 104);
    g.shadowBlur = 0; g.textAlign = "left";
  }
  if (stale) { g.font = "600 14px Rajdhani, sans-serif"; g.textAlign = "center"; g.fillStyle = C.caution; g.fillText("TELEMETRY LINK LOST  RECONNECTING", cx, h / 2 - 140); g.textAlign = "left"; }

}
requestAnimationFrame(frame);

/* manual control overlay: the detection is drawn as usual; this adds the impact point (where a shot would land at the target's range),
   a line from it to the target, a D-pad around the reticle lit in the direction to press, and the turn in words + degrees. */
function drawManual(g, M, sh, T, w, h, cx, cy, sx, sy, t, stale) {
  const sol = stale ? null : M.sol, imp = sol ? sol.impact : sh.impact;
  pill(g, cx, 74, "MANUAL CONTROL   \u2190 \u2191 \u2193 \u2192 AIM   SHIFT FINE   F FIRE   R RELOAD   M EXIT", C.signal, 13);
  if (sh.phase === "LOADING") return;
  const yI = sh.phase === "EMPTY" ? h - 84 : h - 44;       // above the "round expended" prompt
  if (!imp) { pill(g, cx, yI, T ? "TARGET NOT MEASURED  HOLD STEADY" : "NO TARGET  SEARCH WITH THE ARROW KEYS", C.dim, 15); return; }
  const on = sol && sol.on, col = on ? "#5dff9c" : sol ? C.caution : C.dim;
  const ix = clamp(cx + imp[0] * sx, 12, w - 12), iy = clamp(cy + imp[1] * sy, 12, h - 12), pulse = on ? 1 + 0.2 * Math.sin(t * 10) : 1;
  // impact marker
  for (const [c, lw] of [["rgba(0,0,0,0.6)", 4], [col, 1.6]]) {
    g.strokeStyle = c; g.lineWidth = lw;
    g.beginPath(); g.arc(ix, iy, 10 * pulse, 0, Math.PI * 2); g.stroke();
    g.beginPath(); g.moveTo(ix - 20, iy); g.lineTo(ix - 7, iy); g.moveTo(ix + 7, iy); g.lineTo(ix + 20, iy); g.moveTo(ix, iy - 20); g.lineTo(ix, iy - 7); g.moveTo(ix, iy + 7); g.lineTo(ix, iy + 20); g.stroke();
  }
  g.fillStyle = col; g.beginPath(); g.arc(ix, iy, 2.5, 0, Math.PI * 2); g.fill();
  label(g, ix + 24, iy + 8, sol ? `SHOT LANDS HERE  ${sol.range.toFixed(0)} cm` : "SHOT LANDS HERE", col, 11);
  if (!sol) {
    pill(g, cx, yI, T ? "TARGET NOT MEASURED  HOLD STEADY" : "NO TARGET  SEARCH WITH THE ARROW KEYS", C.dim, 15);
    return;
  }
  // line from the impact point to the target's aim point (body centroid): move the aim along it
  const ax = S.body ? S.body.cx * sx : T ? (T.b[0] + T.b[2]) / 2 * sx : null, ay = S.body ? S.body.cy * sy : T ? (T.b[1] + T.b[3]) / 2 * sy : null;
  if (ax !== null && !on) {
    const L = Math.hypot(ax - ix, ay - iy);
    if (L > 24) {
      const ux = (ax - ix) / L, uy = (ay - iy) / L, ex = ax - ux * 12, ey = ay - uy * 12;
      g.strokeStyle = rgba(C.caution, 0.85); g.lineWidth = 2; g.setLineDash([6, 5]);
      g.beginPath(); g.moveTo(ix + ux * 14, iy + uy * 14); g.lineTo(ex, ey); g.stroke(); g.setLineDash([]);
      g.fillStyle = C.caution; g.beginPath(); g.moveTo(ex + ux * 2, ey + uy * 2); g.lineTo(ex - ux * 12 - uy * 7, ey - uy * 12 + ux * 7); g.lineTo(ex - ux * 12 + uy * 7, ey - uy * 12 - ux * 7); g.fill();
    }
  }
  // D-pad around the reticle: the arrow to press lights up, brighter the further there is to go
  const tol = M.tol || 0.75;
  const pads = [[1, 0, sol.turn[0]], [-1, 0, -sol.turn[0]], [0, 1, sol.turn[1]], [0, -1, -sol.turn[1]]];
  for (const [dx, dy, need] of pads) {
    const lit = need > tol, a = lit ? clamp(0.45 + need / 10, 0.45, 1) : 0.12, r = 84;
    const px = cx + dx * r, py = cy + dy * r;
    g.fillStyle = lit ? rgba(C.caution, a) : rgba(C.ion, a);
    g.beginPath(); g.moveTo(px + dx * 12, py + dy * 12); g.lineTo(px - dy * 11, py + dx * 11); g.lineTo(px + dy * 11, py - dx * 11); g.closePath(); g.fill();
  }
  // the instruction
  if (!sol.reach) pill(g, cx, yI, "OUT OF REACH  SERVO LIMIT", C.threat, 16);
  else if (on) {
    g.globalAlpha = Math.sin(t * 8) > -0.3 ? 1 : 0.55;
    pill(g, cx, yI, sh.locked ? "ON TARGET  PRESS F TO FIRE" : "ON TARGET  NOT LOADED  PRESS R", sh.locked ? "#5dff9c" : C.caution, 18);
    g.globalAlpha = 1;
  } else {
    pill(g, cx, yI, `${turnText(sol.turn[0], 0)}     ${turnText(sol.turn[1], 1)}`, C.caution, 18);
  }
}

/* ------------------------------------------------------------------ clock / uptime */
const t0 = Date.now();
setInterval(() => {
  const d = new Date(); $("clock").textContent = d.toTimeString().slice(0, 8);
  const s = Math.floor((Date.now() - t0) / 1000); $("uptime").textContent = `T+${String(Math.floor(s / 3600)).padStart(2, "0")}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}, 500);

/* ------------------------------------------------------------------ keys */
const keyNames = { a: "Automatic fire toggled", f: "Fire", r: "Reloading", m: "Manual control", enter: "Trigger toggled", h: "Returning to centre", q: "Shutting down", e: "Servo motion toggled" };
const TOKEN = (window.ravanShell && window.ravanShell.token) || new URLSearchParams(location.hash.slice(1)).get("token") || "";
function post(path, body) {
  return fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-RAVAN-Token": TOKEN }, body: JSON.stringify(body || {}) });
}
RavanInit.onLive = () => post("/api/live").catch(() => {});
function sendKey(k) {
  if (RavanInit.active && k !== "q" && k !== "enter") return;      // during the power-up only Q / ENTER mean anything
  post("/api/key", { key: k }).then((r) => { if (!r.ok) toast("Command refused"); }).catch(() => toast("Command not delivered"));
  if (RavanInit.active) return;
  let msg = keyNames[k];
  if (k === "f" && S && S.shot) msg = S.shot.locked ? "Fire" : "Not loaded  press R to reload";
  if (k === "r" && S && S.shot) msg = S.shot.locked && !S.shot.confirm ? "Trigger loaded  press R again to release and reload"
    : S.manual && S.manual.ret === false && S.target ? "Reloading  then back to this target" : "Reloading";
  if (k === "m" && S && S.manual) msg = S.manual.on ? "Automatic tracking" : "Manual control  arrow keys aim";
  if (msg) toast(msg);
}
document.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (ARROWS[k]) { e.preventDefault(); jogDown(k); return; }
  if (k === "shift") { jogShift(true); return; }
  if (e.repeat) return;
  if (["a", "f", "r", "m", "h", "q", "e"].includes(k)) { sendKey(k); e.preventDefault(); }
  else if (k === "enter") { sendKey("enter"); e.preventDefault(); }
});
document.addEventListener("keyup", (e) => {
  const k = e.key.toLowerCase();
  if (ARROWS[k]) { e.preventDefault(); jogUp(k); }
  else if (k === "shift") jogShift(false);
});

/* arrow keys (manual control): sent on press, repeated every 60 ms while held, released on key up / focus loss. The backend stops
   on its own if the repeats stop (a key-up lost with the focus never leaves the gimbal turning). */
const ARROWS = { arrowleft: "left", arrowright: "right", arrowup: "up", arrowdown: "down" };
const jogs = new Map();
let shiftHeld = false;
function jogSend(k) { post("/api/key", { key: ARROWS[k] + (shiftHeld ? "_fine" : "") }).catch(() => {}); }
function jogDown(k) {
  if (RavanInit.active || jogs.has(k)) return;
  if (!S || !S.manual || !S.manual.on) { toast("Press M for manual control"); return; }
  jogSend(k);
  jogs.set(k, setInterval(() => jogSend(k), 60));
}
function jogUp(k) {
  if (!jogs.has(k)) return;
  clearInterval(jogs.get(k)); jogs.delete(k);
  post("/api/key", { key: ARROWS[k] + "_release" }).catch(() => {});
}
function jogShift(on) { shiftHeld = on; }
window.addEventListener("blur", () => { [...jogs.keys()].forEach(jogUp); shiftHeld = false; });
document.addEventListener("visibilitychange", () => { if (document.hidden) { [...jogs.keys()].forEach(jogUp); shiftHeld = false; } });
document.querySelectorAll(".keys button").forEach((b) => b.addEventListener("click", () => sendKey(b.dataset.key)));
let toastTimer = 0;
function toast(msg) { const el = $("toast"); el.textContent = msg; el.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove("show"), 1600); }
