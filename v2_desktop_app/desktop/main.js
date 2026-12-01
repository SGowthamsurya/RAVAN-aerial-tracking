// RAVAN desktop shell (Electron). The interface is the web HUD served by the Python backend on 127.0.0.1; this shell owns
// the screen: fullscreen from the first frame, no title bar / menu / browser chrome, taskbar covered.
//
//   ESC  leaves fullscreen (normal window with title bar + controls); it never quits.   F11 toggles fullscreen.
//   Q    quits RAVAN: the backend parks the servos and exits, then this window closes.
//
// Two ways to start:
//   1. Launcher (RAVAN.cmd / `npm start`): this shell starts the backend itself (desktop/ravan.config.json) and loads the HUD
//      as soon as the backend prints RAVAN_HUD_URL=...
//   2. `python main.py ...`: the backend starts this shell with --url=... --backend-pid=... (and the token in the environment).
"use strict";
const { app, BrowserWindow, Menu, dialog, ipcMain, screen } = require("electron");
const { spawn } = require("child_process");
const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const argv = process.argv.slice(1);
const arg = (name) => { const a = argv.find((x) => x.startsWith(`--${name}=`)); return a ? a.slice(name.length + 3) : null; };

// Default: the app's own venv (created by setup.bat next to this repo), Model A (works on CPU or GPU; Model B needs
// CUDA unconditionally, so it is never the default - pass --model b explicitly on a machine that has it).
const config = { python: path.join(ROOT, ".venv", "Scripts", "python.exe"), args: ["main.py", "--enable-motion"] };
try { Object.assign(config, JSON.parse(fs.readFileSync(path.join(__dirname, "ravan.config.json"), "utf8"))); } catch (_) { /* defaults */ }
// RAVAN.bat's preflight (preflight.py) puts the port / camera backend it verified in RAVAN_EXTRA_ARGS (e.g. "--set SERIAL_PORT=COM3 --set CAMERA_BACKEND=dshow").
// Only plain tokens are accepted, so nothing in the environment can smuggle in shell syntax; the backend is spawned without a shell anyway.
config.args = config.args.concat((process.env.RAVAN_EXTRA_ARGS || "").split(/\s+/).filter((t) => /^[A-Za-z0-9_.:=\-]+$/.test(t)));

const attachUrl = arg("url");
const backendPid = Number(arg("backend-pid")) || 0;
const token = process.env.RAVAN_HUD_TOKEN || crypto.randomBytes(24).toString("base64url");

let win = null;
let backend = null;
let hudUrl = attachUrl;
let backendGone = false;
let quitting = false;
const tail = [];

app.setAppUserModelId("RAVAN");
app.commandLine.appendSwitch("disable-features", "Translate,HardwareMediaKeyHandling");
if (!app.requestSingleInstanceLock()) { app.quit(); }
app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });

function remember(line) {
  if (!line.trim()) return;
  tail.push(line);
  if (tail.length > 30) tail.shift();
}

// ---------------------------------------------------------------- backend
function startBackend() {
  const env = { ...process.env, RAVAN_SHELL: "1", RAVAN_HUD_TOKEN: token, PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8" };
  try {
    backend = spawn(config.python, config.args, { cwd: ROOT, env, windowsHide: true });
  } catch (err) {
    fail(`Cannot start the RAVAN backend:\n${config.python}\n\n${err.message}`);
    return;
  }
  backend.on("error", (err) => fail(`Cannot start the RAVAN backend:\n${config.python}\n\n${err.message}`));
  let buf = "";
  backend.stdout.on("data", (d) => {
    buf += d.toString();
    const lines = buf.split(/\r?\n/);
    buf = lines.pop();
    for (const line of lines) {
      const m = line.match(/^RAVAN_HUD_URL=(\S+)/);
      if (m && !hudUrl) { hudUrl = m[1]; if (win) win.loadURL(hudUrl); }
      remember(line);
    }
  });
  backend.stderr.on("data", (d) => d.toString().split(/\r?\n/).forEach(remember));
  backend.on("exit", (code) => {
    backendGone = true;
    if (quitting || code === 0) { app.quit(); return; }
    fail(`The RAVAN backend stopped (exit code ${code}).\n\n${tail.slice(-14).join("\n")}`);
  });
}

function watchBackendPid() {
  const timer = setInterval(() => {
    try { process.kill(backendPid, 0); } catch (_) { clearInterval(timer); backendGone = true; app.quit(); }
  }, 400);
}

function fail(message) {
  backendGone = true;
  if (win) win.setFullScreen(false);
  dialog.showErrorBox("RAVAN", message);
  app.quit();
}

// Ask the backend to quit (it parks the servos first). Same authenticated command the HUD's Q key sends.
function requestBackendQuit() {
  if (!hudUrl) { if (backend && !backendGone) backend.kill(); return; }
  try {
    const u = new URL("api/key", hudUrl);
    const req = http.request({ host: u.hostname, port: u.port, path: u.pathname, method: "POST", timeout: 1500,
      headers: { "Content-Type": "application/json", "X-RAVAN-Token": token } });
    req.on("error", () => {});
    req.end(JSON.stringify({ key: "q" }));
  } catch (_) { /* backend already gone */ }
}

function beginQuit() {
  if (quitting) return;
  quitting = true;
  requestBackendQuit();
  setTimeout(() => {                                 // the backend parks the servos (~1-2 s); never hang the desktop
    if (!backendGone && backend) backend.kill();
    backendGone = true;
    app.quit();
  }, 12000);
}

// ---------------------------------------------------------------- window
function createWindow() {
  const { bounds } = screen.getPrimaryDisplay();
  win = new BrowserWindow({
    x: bounds.x, y: bounds.y, width: bounds.width, height: bounds.height,
    fullscreen: true, frame: true, show: false, title: "RAVAN", backgroundColor: "#03070b", autoHideMenuBar: true,
    icon: path.join(__dirname, "icon.png"),
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, nodeIntegration: false, sandbox: true,
      backgroundThrottling: false, spellcheck: false },
  });
  Menu.setApplicationMenu(null);
  win.once("ready-to-show", () => { win.setFullScreen(true); win.show(); win.focus(); });
  win.on("leave-full-screen", () => { if (!win.isMaximized()) win.maximize(); });
  win.on("page-title-updated", (e) => e.preventDefault());

  win.webContents.on("before-input-event", (e, input) => {
    if (input.type !== "keyDown" || input.control || input.alt || input.meta) return;
    if (input.key === "Escape") { e.preventDefault(); if (win.isFullScreen()) win.setFullScreen(false); }
    else if (input.key === "F11") { e.preventDefault(); win.setFullScreen(!win.isFullScreen()); }
    else if (input.key.toLowerCase() === "q" && !input.isAutoRepeat) { beginQuit(); }      // the page also sends Q itself
  });
  win.on("close", (e) => {                            // Alt+F4 / the X button (after ESC): park the servos first
    if (backendGone) return;
    e.preventDefault();
    beginQuit();
  });
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (e, url) => { if (!hudUrl || !url.startsWith(hudUrl)) e.preventDefault(); });

  if (hudUrl) win.loadURL(hudUrl);
  else win.loadFile(path.join(__dirname, "standby.html"));       // the void, until the backend answers
}

ipcMain.on("ravan:token", (e) => { e.returnValue = win && e.sender === win.webContents ? token : ""; });
ipcMain.on("ravan:fullscreen", (e, on) => { if (win && e.sender === win.webContents) win.setFullScreen(Boolean(on)); });

app.whenReady().then(() => {
  createWindow();
  if (attachUrl) { if (backendPid) watchBackendPid(); }
  else startBackend();
});
app.on("window-all-closed", () => app.quit());
app.on("before-quit", () => { if (backend && !backendGone) { quitting = true; requestBackendQuit(); } });
