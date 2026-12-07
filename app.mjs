import {makePredictor, sampleDDIM, seededNoise} from "./ddim.mjs";

const $ = id => document.getElementById(id);
const sessions = new Map();
const fixture = new URLSearchParams(location.search).has("fixture");
let runtime;
let busy = false;
for (let i = 0; i < 10; i++) $("digit").add(new Option(i, i, false, i === 7));

const frames = ["初始噪声", "完成一半", "最终结果"].map(title => {
  const box = document.createElement("figure");
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 28;
  canvas.setAttribute("aria-label", title);
  const label = document.createElement("figcaption");
  const count = document.createElement("span");
  label.append(title, count);
  box.append(canvas, label);
  $("frames").append(box);
  return {canvas, count};
});
function syncControls() {
  $("digit").disabled = $("mode").value === "unconditional";
  $("seed").disabled = fixture;
}
syncControls();
$("mode").addEventListener("change", syncControls);
if (fixture) $("seed-note").textContent = "对齐测试使用 Python 共享的初始噪声。";

function paint(canvas, values) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(28, 28);
  values.forEach((value, i) => {
    const gray = Math.round((value + 1) * 127.5);
    img.data.set([gray, gray, gray, 255], 4 * i);
  });
  ctx.putImageData(img, 0, 0);
}
async function read(path) {
  try {
    const res = await fetch(path);
    if (!res.ok) throw new Error("HTTP " + res.status);
    return res;
  } catch (err) { throw new Error("无法读取 " + path + "，请核对部署路径并重试。" + err.message); }
}
async function initialize() {
  if (!isSecureContext) throw new Error("请通过 HTTPS 或 localhost 打开网页。");
  if (!navigator.gpu) throw new Error("浏览器未提供 WebGPU API，请使用支持 WebGPU 的浏览器并检查硬件加速。");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("无法取得 WebGPU 适配器，请检查硬件加速和显卡驱动。");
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
  runtime ??= await initialize();
  if (!sessions.has(mode)) {
    const start = performance.now();
    const path = "./assets/" + runtime.manifest.models[mode].onnx;
    const data = await (await read(path)).arrayBuffer();
    let session;
    try { session = await runtime.ort.InferenceSession.create(data, {executionProviders:["webgpu"]}); }
    catch (err) { throw new Error("模型初始化失败，请检查 " + path + "、ort/ 配套文件及显卡驱动。" + err.message); }
    const loadMs = performance.now() - start;
    const forward = makePredictor(runtime.ort, session);
    const predict = async (...args) => {
      try { return await forward(...args); }
      catch (err) {
        sessions.delete(mode);
        await session.release().catch(() => {});
        throw new Error("U-Net 推理失败，请重试；若设备已断开，请刷新网页并检查显卡驱动。" + err.message);
      }
    };
    sessions.set(mode, {predict, loadMs});
  }
  return sessions.get(mode);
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
  $("progress").max = steps;
  $("progress").value = 0;
  $("load").textContent = $("time").textContent = "—";
  $("status").className = "";
  $("empty").hidden = false;
  $("empty").textContent = "准备中";
  $("result").getContext("2d").clearRect(0,0,28,28);
  for (const frame of frames) {
    frame.canvas.getContext("2d").clearRect(0,0,28,28);
    frame.count.textContent = "待生成";
  }
  try {
    $("status").textContent = sessions.has(mode) ? "模型已就绪" : "正在加载" + (target === null ? "无条件" : "条件") + "模型";
    const {predict,loadMs} = await getModel(mode);
    $("load").textContent = loadMs.toFixed(1) + " ms";
    const noise = await initialNoise();
    $("empty").hidden = true;
    paint(frames[0].canvas,noise);
    frames[0].count.textContent = "第 0 步";
    paint($("result"),noise);
    let lastPaint = 0;
    const start = performance.now();
    await sampleDDIM({noise, schedule:runtime.manifest.schedules[steps], target,
      scale:runtime.manifest.guidance_scale, predict, onStep(index, x) {
        $("status").textContent = "正在生成 " + index + "/" + steps;
        $("progress").value = index;
        const now = performance.now();
        if (now - lastPaint > 75 || index === steps) { paint($("result"),x); lastPaint = now; }
        if (index === steps/2 || index === steps) {
          const frame = frames[index === steps ? 2 : 1];
          paint(frame.canvas,x);
          frame.count.textContent = "第 " + index + " 步";
        }
      }});
    $("time").textContent = (performance.now()-start).toFixed(1) + " ms";
    $("status").textContent = "生成完成";
  } catch (err) {
    $("empty").hidden = true;
    $("status").className = "error";
    $("status").textContent = "生成失败 · " + err.message;
  } finally { busy = false; $("inputs").disabled = false; syncControls(); }
});
