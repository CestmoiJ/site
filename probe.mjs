import {ddimUpdate, errorMetrics, guideNoise, seededNoise, makePredictor, sampleDDIM} from "./ddim.mjs";

const config = new URLSearchParams(location.search);
const provider = config.get("provider") === "wasm" ? "wasm" : "webgpu";
const profile = config.has("profile");
const counts = config.has("all") ? [10, 20, 50, 200] : [10];
const status = document.querySelector("#status");
const report = {provider, profile, userAgent: navigator.userAgent, secureContext: isSecureContext, models: {}};
const sampled = {};
let stage = "WebGPU adapter";

async function get(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${path} 返回 HTTP ${response.status}`);
  return response;
}

function decodeFloat(buffer, file) {
  const data = new DataView(buffer);
  if (data.byteLength !== 28 * 28 * 4) throw new Error(`张量尺寸错误 ${file}`);
  return Float32Array.from({length: 28 * 28}, (_, index) => data.getFloat32(index * 4, true));
}

async function readFloat(file) {
  return decodeFloat(await (await get(`./assets/${file}`)).arrayBuffer(), file);
}

function display(mode, k, reference, actual) {
  const slot = document.querySelector("#images");
  for (const label of ["Python", "浏览器"]) {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.textContent = `${mode} ${k} 步 · ${label}`;
    if (label === "Python") {
      const image = new Image(28, 28);
      image.src = `./assets/${reference}`;
      image.alt = `${mode} ${k} 步的 Python 参考图`;
      figure.append(image);
    } else {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 28;
      canvas.dataset.result = `${mode}_K${k}`;
      const ctx = canvas.getContext("2d");
      const image = ctx.createImageData(28, 28);
      actual.forEach((pixel, i) => {
        const gray = Math.round(127.5 * (pixel + 1));
        image.data.set([gray, gray, gray, 255], 4 * i);
      });
      ctx.putImageData(image, 0, 0);
      figure.append(canvas);
    }
    figure.append(caption);
    slot.append(figure);
  }
}

async function run() {
  let adapter;
  const gpuCalls = {dispatchWorkgroups: 0, dispatchWorkgroupsIndirect: 0, submit: 0};
  if (provider === "webgpu") {
    if (!navigator.gpu) throw new Error("浏览器未提供 WebGPU API。");
    adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("无法获取 WebGPU 适配器，请检查浏览器硬件加速与显卡驱动。");
    const info = adapter.info;
    report.adapter = {vendor: info?.vendor, architecture: info?.architecture, device: info?.device,
                      description: info?.description, fallback: info?.isFallbackAdapter,
                      timestampQuery: adapter.features.has("timestamp-query")};
    if (profile) {
      for (const [prototype, method] of [
        [GPUComputePassEncoder.prototype, "dispatchWorkgroups"],
        [GPUComputePassEncoder.prototype, "dispatchWorkgroupsIndirect"],
        [GPUQueue.prototype, "submit"],
      ]) {
        const nativeCall = prototype[method];
        if (typeof nativeCall !== "function") continue;
        prototype[method] = function (...args) {
          gpuCalls[method]++;
          return Reflect.apply(nativeCall, this, args);
        };
      }
    }
  }
  stage = "runtime and fixtures";
  const ort = await import("./ort/ort.webgpu.min.mjs");
  report.runtime = ort.env.versions.web;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("./ort/", location.href).href;
  const kernels = new Set();
  let dispatches = 0;
  if (provider === "webgpu") {
    ort.env.webgpu.adapter = adapter;
    if (profile) {
      ort.env.webgpu.profiling = {mode: "default", ondata: record => {
        dispatches++;
        for (const kernel of record.kernels ?? []) kernels.add(kernel.kernelType ?? kernel.name ?? "kernel");
        if (record.kernelType) kernels.add(record.kernelType);
      }};
    }
  }
  const manifest = await (await get("./assets/manifest.json")).json();
  const initialHash = await (await get(`./assets/${manifest.noise}`)).arrayBuffer();
  const noise = decodeFloat(initialHash, manifest.noise);
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", initialHash));
  report.noise_sha256 = Array.from(bytes, value => value.toString(16).padStart(2, "0")).join("");
  if (report.noise_sha256 !== manifest.noise_sha256) throw new Error("初始噪声校验失败。");

  const median = values => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
  const modes = config.get("mode") ? [config.get("mode")] : Object.keys(manifest.models);
  for (const mode of modes) {
    const model = manifest.models[mode];
    if (!model) throw new Error(`未知模型 ${mode}`);
    const result = {single: [], trajectories: {}};
    report.models[mode] = result;
    stage = `${mode} session load`;
    status.textContent = `正在加载 ${mode} 模型。`;
    const loadStart = performance.now();
    const modelData = await (await get(`./assets/${model.onnx}`, {cache: "no-store"})).arrayBuffer();
    const session = await ort.InferenceSession.create(modelData, {executionProviders: [provider]});
    result.firstLoadMs = performance.now() - loadStart;
    let calls = 0;
    const forward = makePredictor(ort, session);
    const predict = (values, t, y) => {
      calls++;
      return forward(values, t, y);
    };
    const dispatchStart = dispatches;
    const gpuBefore = {...gpuCalls};
    stage = `${mode} single-step`;
    for (const probe of model.probes) {
      const reference = await readFloat(probe.reference);
      const actual = await predict(noise, probe.t, probe.y);
      const error = errorMetrics(actual, reference);
      result.single.push({t: probe.t, y: probe.y, ...error});
      if (error.max_abs > 0.001) throw new Error(`单步最大误差超出 0.001 (${mode})`);
    }
    const guided = mode === "conditional";
    const firstT = manifest.schedules["10"][0].t;
    const probe = y => model.probes.find(step => step.t === firstT && step.y === y).reference;
    const boundary = await readFloat(probe(guided ? manifest.target : null));
    const epsilon = guided ? guideNoise(boundary, await readFloat(probe(10)), manifest.guidance_scale) : boundary;
    const firstExpected = await readFloat(model.trajectories["10"].first_update);
    result.schedulerOnly = errorMetrics(ddimUpdate(noise, epsilon, manifest.schedules["10"][0]), firstExpected);
    if (result.schedulerOnly.max_abs > 1e-6) throw new Error("JavaScript DDIM 更新与 Python 不一致。");

    async function generate(startNoise, k, target) {
      return sampleDDIM({noise: startNoise, schedule: manifest.schedules[String(k)], target,
        scale: manifest.guidance_scale, predict});
    }
    for (const k of counts) {
      stage = `${mode} DDIM ${k}`;
      status.textContent = `正在验证 ${mode} 的 ${k} 步采样。`;
      const target = guided ? manifest.target : null;
      const reference = await readFloat(model.trajectories[String(k)].final);
      const trialMs = [];
      calls = 0;
      let image;
      for (let attempt = 0; attempt < (profile ? 1 : 3); attempt++) {
        const start = performance.now();
        const current = await generate(noise, k, target);
        trialMs.push(performance.now() - start);
        image ??= current;
        if (errorMetrics(current, image).max_abs > 1e-5) throw new Error("采样重复性检查失败。");
      }
      const error = errorMetrics(image, reference);
      if (calls !== trialMs.length * model.trajectories[String(k)].forwards) {
        throw new Error("U-Net 调用次数与 Python 参考值不一致。");
      }
      result.trajectories[k] = {...error, trialMs, medianMs: median(trialMs), calls: calls / trialMs.length};
      if (error.max_abs > 0.02) throw new Error(`最终张量最大误差超出 0.02 (${mode})`);
      sampled[`${mode}_K${k}`] = Array.from(image);
      display(mode, k, model.trajectories[String(k)].image, image);
    }
    if (!profile) {
      const seed = 1234;
      const target = guided ? manifest.target : null;
      const make = value => generate(seededNoise(value, noise.length), 10, target);
      const seeded = await make(seed);
      result.browserSeed = {seed, same: errorMetrics(seeded, await make(seed)),
                            changed: errorMetrics(seeded, await make(seed + 1))};
      if (result.browserSeed.same.max_abs > 1e-5 || result.browserSeed.changed.max_abs === 0) {
        throw new Error("浏览器种子验证失败。");
      }
    }
    result.profileEvents = dispatches - dispatchStart;
    if (profile && provider === "webgpu") {
      result.webgpuCalls = Object.fromEntries(Object.entries(gpuCalls).map(([name, n]) => [name, n - gpuBefore[name]]));
    }
    await session.release();
  }
  report.profileEvents = dispatches;
  report.profileKernelTypes = [...kernels].sort();
  report.passed = true;
  status.textContent = `${provider} 验证完成。`;
}

try {
  await run();
} catch (error) {
  report.passed = false;
  report.failure = {stage, message: String(error)};
  status.textContent = `${stage} · ${String(error)}`;
}
document.querySelector("#record").textContent = JSON.stringify(report, null, 2);
window.task3Tensors = sampled;
window.task3Report = report;
