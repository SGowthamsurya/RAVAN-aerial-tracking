// Exposes only what the HUD needs: the session token for its authenticated commands, and a fullscreen toggle.
"use strict";
const { contextBridge, ipcRenderer } = require("electron");

const token = ipcRenderer.sendSync("ravan:token");
contextBridge.exposeInMainWorld("ravanShell", {
  isShell: true,
  token,
  setFullScreen: (on) => ipcRenderer.send("ravan:fullscreen", Boolean(on)),
});
