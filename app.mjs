import {makePredictor, sampleDDIM, seededNoise} from "./ddim.mjs";

const $ = id => document.getElementById(id);
const sessions = new Map();
const fixture = new URLSearchParams(location.search).has("fixture");
let runtime;
let busy = false;
let trajectory = [];
let liveFrame = 0;
let replayFrame = 0;
for (let i = 0; i < 10; i++) $("digit").add(new Option(i, i, false, i === 7));

// Keep the selects as the sampling form's value source.
for (const id of ["mode", "digit", "steps"]) {
  const select = $(id);
  const group = $(id + "-choices");
  for (const option of select.options) {
    const label = document.createElement("label");
    label.className = "choice";
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = id + "-choice";
    radio.value = option.value;
    radio.checked = option.selected;
    radio.addEventListener("change", () => {
      select.value = radio.value;
      select.dispatchEvent(new Event("change", {bubbles: true}));
    });
    label.append(radio, option.text);
    group.append(label);
  }
  select.addEventListener("change", () => {
    for (const radio of group.querySelectorAll("input")) radio.checked = radio.value === select.value;
  });
  select.hidden = true;
}

function setModelStatus(text, ready = false) {
  $("model-status").textContent = text;
  $("model-status").toggleAttribute("data-ready", ready);
}

function setReading(id, value) {
  $(id).textContent = value;
  $(id).classList.toggle("measured", value !== "—");
}

const frames = ["初始噪声", "噪声减弱", "接近完成", "最终结果"].map(title => {
  const box = document.createElement("figure");
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 28;
  canvas.setAttribute("aria-label", title);
  const label = document.createElement("figcaption");
  const count = document.createElement("span");
  count.textContent = "待生成";
  label.append(title, count);
  box.append(canvas, label);
  $("frames").append(box);
  return {canvas, count};
});
function syncControls() {
  $("digit").disabled = $("mode").value === "unconditional";
  $("digit-field").disabled = $("digit").disabled;
  $("seed").disabled = fixture;
}
syncControls();
$("mode").addEventListener("change", () => {
  syncControls();
  const mode = $("mode").value;
  const model = sessions.get(mode);
  setModelStatus(modelLabel(mode) + (model ? "已就绪" : "未加载"), Boolean(model));
  setReading("load", model ? formatMs(model.loadMs) : "—");
});
if (fixture) $("seed-note").textContent = "对齐测试使用 Python 共享的初始噪声。";

function toGrayscale(values) {
  return Uint8ClampedArray.from(values, value => Math.round((value + 1) * 127.5));
}

function paint(canvas, grays, next = grays, mix = 0) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(28, 28);
  grays.forEach((value, i) => {
    const offset = 4 * i;
    const gray = value + (next[i] - value) * mix;
    img.data[offset] = img.data[offset + 1] = img.data[offset + 2] = gray;
    img.data[offset + 3] = 255;
  });
  ctx.putImageData(img, 0, 0);
}

function snapshotSteps(schedule) {
  return [0, ...[0.65, 0.20].map(limit =>
    schedule.findIndex(step => step.sqrt_one_minus_bar_s <= limit) + 1), schedule.length];
}

function paintSnapshot(slot, step) {
  paint(frames[slot].canvas, trajectory[step]);
  frames[slot].count.textContent = "第 " + step + " 步";
}

function paintLive(step, total) {
  paint($("result"), trajectory[step]);
  $("progress").value = step;
  $("status").textContent = step === total ? "生成完成 · " + total + " / " + total + " 步"
    : "正在生成 " + step + " / " + total + " 步";
}

function showReplay(position) {
  const total = trajectory.length - 1;
  const step = Math.floor(position);
  paint($("result"), trajectory[step], trajectory[Math.min(step + 1, total)], position - step);
  $("replay-step").value = step;
  $("replay-step").style.setProperty("--played", (100 * position / total) + "%");
  $("replay-count").textContent = step + " / " + total;
  $("result-title").textContent = "回放预览";
}

function stopReplay(restoreFinal = false) {
  cancelAnimationFrame(replayFrame);
  replayFrame = 0;
  $("replay").textContent = "回放去噪过程";
  $("replay").removeAttribute("data-playing");
  if (restoreFinal) {
    showReplay(trajectory.length - 1);
    $("result-title").textContent = "生成结果";
  }
}

$("replay").addEventListener("click", () => {
  if (replayFrame) {
    stopReplay(true);
    return;
  }
  const total = trajectory.length - 1;
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const duration = 2500;
  const midpoint = 0.35;
  let start;
  showReplay(0);
  $("replay").textContent = "停止回放";
  $("replay").setAttribute("data-playing", "");
  function tick(now) {
    start ??= now;
    const fraction = (now - start) / duration;
    if (fraction >= 1) {
      stopReplay(true);
      return;
    }
    const pathFraction = fraction < midpoint ? 0.5 * fraction / midpoint
      : 0.5 + 0.5 * (fraction - midpoint) / (1 - midpoint);
    const position = pathFraction * total;
    showReplay(reduceMotion ? Math.floor(position) : position);
    replayFrame = requestAnimationFrame(tick);
  }
  replayFrame = requestAnimationFrame(tick);
});
$("replay-step").addEventListener("input", event => {
  stopReplay();
  const step = event.target.valueAsNumber;
  showReplay(step);
  if (step === trajectory.length - 1) $("result-title").textContent = "生成结果";
});

const modelLabel = mode => mode === "conditional" ? "条件模型" : "无条件模型";
const formatMs = ms => ms.toFixed(1) + " ms";

async function read(path) {
  try {
    const res = await fetch(path);
    if (!res.ok) throw new Error("HTTP " + res.status);
    return res;
  } catch (err) { throw new Error("无法读取 " + path + "，请核对部署路径并重试。" + err.message); }
}
async function initialize(setStage) {
  setStage("检查 WebGPU");
  if (!isSecureContext) throw new Error("请通过 HTTPS 或 localhost 打开网页。");
  if (!navigator.gpu) throw new Error("浏览器未提供 WebGPU API，请使用支持 WebGPU 的浏览器并检查硬件加速。");
  const adapter = await navigator.gpu.requestAdapter().catch(() => null);
  if (!adapter) throw new Error("无法取得 WebGPU 适配器，请检查硬件加速和显卡驱动。");
  setStage("加载运行库");
  const ort = await import("./ort/ort.webgpu.min.mjs").catch(err => {
    throw new Error("无法加载 ./ort/ort.webgpu.min.mjs，请核对 ort 目录。" + err.message);
  });
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
  ort.env.webgpu.adapter = adapter;
  const manifest = await (await read("./assets/manifest.json")).json();
  return {ort, manifest};
}
async function getModel(mode) {
  const name = modelLabel(mode);
  if (sessions.has(mode)) {
    setModelStatus(name + "已就绪 · 复用", true);
    return sessions.get(mode);
  }
  const waiting = $("load-wait");
  const waitStart = performance.now();
  const updateWait = () => {
    waiting.textContent = "已等待 " + ((performance.now() - waitStart) / 1000).toFixed(1) + " 秒";
  };
  const setStage = stage => setModelStatus(stage);
  updateWait();
  waiting.hidden = false;
  const waitTimer = setInterval(updateWait, 100);
  try {
    runtime ??= await initialize(setStage);
    setStage("下载" + name);
    const start = performance.now();
    const path = "./assets/" + runtime.manifest.models[mode].onnx;
    const data = await (await read(path)).arrayBuffer();
    setStage("初始化推理会话");
    let session;
    try { session = await runtime.ort.InferenceSession.create(data, {executionProviders:["webgpu"]}); }
    catch (err) { throw new Error("模型初始化失败，请检查 " + path + "、ort/ 配套文件及显卡驱动。" + err.message); }
    const loadMs = performance.now() - start;
    const forward = makePredictor(runtime.ort, session);
    const predict = async (...args) => {
      try { return await forward(...args); }
      catch (err) {
        sessions.delete(mode);
        setModelStatus(name + "推理失败");
        await session.release().catch(() => {});
        throw new Error("U-Net 推理失败，请重试；若设备已断开，请刷新网页并检查显卡驱动。" + err.message);
      }
    };
    const model = {predict, loadMs};
    sessions.set(mode, model);
    setModelStatus(name + "已就绪", true);
    return model;
  } catch (err) {
    setModelStatus(name + "加载失败");
    throw err;
  } finally {
    clearInterval(waitTimer);
    waiting.hidden = true;
  }
}
async function initialNoise() {
  if (fixture) {
    const data = await (await read("./assets/" + runtime.manifest.noise)).arrayBuffer();
    const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
    const hash = Array.from(bytes, b => b.toString(16).padStart(2,"0")).join("");
    if (hash !== runtime.manifest.noise_sha256) throw new Error("共享噪声校验失败。");
    const view = new DataView(data);
    return Float32Array.from({length:784}, (_,i) => view.getFloat32(i*4,true));
  }
  if ($("seed").value === "") $("seed").value = crypto.getRandomValues(new Uint32Array(1))[0];
  return seededNoise($("seed").valueAsNumber, 784);
}
$("controls").addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) return;
  busy = true;
  $("inputs").disabled = true;
  const mode = $("mode").value;
  const steps = Number($("steps").value);
  const target = mode === "conditional" ? Number($("digit").value) : null;
  stopReplay();
  trajectory = [];
  $("replay-controls").hidden = true;
  $("result-title").textContent = "生成结果";
  $("progress").max = steps;
  $("progress").value = 0;
  setReading("load", "—");
  setReading("time", "—");
  $("status").className = "";
  $("status").textContent = "等待模型就绪";
  $("empty").hidden = false;
  $("empty").textContent = "准备中";
  $("result").getContext("2d").clearRect(0,0,28,28);
  for (const frame of frames) {
    frame.canvas.getContext("2d").clearRect(0,0,28,28);
    frame.count.textContent = "待生成";
  }
  try {
    const {predict,loadMs} = await getModel(mode);
    setReading("load", formatMs(loadMs));
    const noise = await initialNoise();
    const schedule = runtime.manifest.schedules[steps];
    const checkpoints = snapshotSteps(schedule);
    $("empty").hidden = true;
    trajectory.push(toGrayscale(noise));
    paintSnapshot(0, 0);
    paintLive(0, steps);
    const start = performance.now();
    await sampleDDIM({noise, schedule, target,
      scale:runtime.manifest.guidance_scale, predict, onStep(index, x) {
        trajectory.push(toGrayscale(x));
        const slot = checkpoints.indexOf(index);
        if (slot > 0) paintSnapshot(slot, index);
        if (!liveFrame && index < steps) {
          liveFrame = requestAnimationFrame(() => {
            liveFrame = 0;
            paintLive(trajectory.length - 1, steps);
          });
        }
      }});
    cancelAnimationFrame(liveFrame);
    liveFrame = 0;
    paintLive(steps, steps);
    setReading("time", formatMs(performance.now() - start));
    $("replay-step").max = steps;
    $("replay-step").value = steps;
    $("replay-step").style.setProperty("--played", "100%");
    $("replay-count").textContent = steps + " / " + steps;
    $("replay-controls").hidden = false;
  } catch (err) {
    $("empty").hidden = true;
    $("status").className = "error";
    $("status").textContent = "生成失败 · " + err.message;
  } finally {
    cancelAnimationFrame(liveFrame);
    liveFrame = 0;
    busy = false;
    $("inputs").disabled = false;
    syncControls();
  }
});
