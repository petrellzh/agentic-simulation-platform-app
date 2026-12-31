// 只把这几个系统功能交给界面，别的都不开放
const { contextBridge, ipcRenderer } = require("electron");
const ask = (k) => (...a) => ipcRenderer.invoke(k, ...a).catch((e) => { throw new Error(String(e.message).replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); });
if (location.hostname === "127.0.0.1") contextBridge.exposeInMainWorld("desktop", { mac: process.platform === "darwin", pick: ask("pick"), folder: ask("folder"), reveal: ask("reveal"), pdf: ask("pdf"), theme: ask("theme"), moveData: ask("moveData"), mic: ask("mic"), window: ask("window"), on: (f) => { ipcRenderer.on("menu", (_e, k) => f(k)); } });
