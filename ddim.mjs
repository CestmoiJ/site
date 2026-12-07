const f32 = Math.fround;

export function guideNoise(conditional, empty, scale) {
  return conditional.map((v, i) => f32(empty[i] + f32(scale * f32(v - empty[i]))));
}

export function ddimUpdate(x, epsilon, tr) {
  const a = f32(tr.sqrt_bar_t);
  const b = f32(tr.sqrt_one_minus_bar_t);
  const nextA = f32(tr.sqrt_bar_s);
  const nextB = f32(tr.sqrt_one_minus_bar_s);
  return x.map((value, i) => {
    const clean = Math.min(1, Math.max(-1, f32(f32(value - f32(b * epsilon[i])) / a)));
    const consistent = f32(f32(value - f32(a * clean)) / b);
    return f32(f32(nextA * clean) + f32(nextB * consistent));
  });
}

export function seededNoise(seed, count) {
  let state = (seed >>> 0) || 0x6d2b79f5;
  const uniform = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return ((state >>> 0) + 1) / 4294967297;
  };
  const noise = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(uniform()));
    const angle = 2 * Math.PI * uniform();
    noise[i] = radius * Math.cos(angle);
    if (i + 1 < count) noise[i + 1] = radius * Math.sin(angle);
  }
  return noise;
}

export function errorMetrics(actual, expected) {
  if (actual.length !== expected.length) throw new Error("张量长度不一致。");
  let sum = 0;
  let max = 0;
  for (let i = 0; i < actual.length; i++) {
    const delta = Math.abs(actual[i] - expected[i]);
    if (!Number.isFinite(delta)) throw new Error("出现非有限数。");
    sum += delta;
    max = Math.max(max, delta);
  }
  return {mae: sum / actual.length, max_abs: max};
}

export function makePredictor(ort, session) {
  const integer = value => new ort.Tensor("int32", Int32Array.of(value), [1]);
  return async (values, t, target) => {
    const input = {x_t: new ort.Tensor("float32", values, [1, 1, 28, 28]), t: integer(t)};
    if (target !== null) input.y = integer(target);
    return (await session.run(input)).pred_noise.data;
  };
}

export async function sampleDDIM({noise, schedule, target, scale, predict, onStep}) {
  let x = noise.slice();
  for (const [index, step] of schedule.entries()) {
    const raw = await predict(x, step.t, target);
    const epsilon = target === null ? raw : guideNoise(raw, await predict(x, step.t, 10), scale);
    x = ddimUpdate(x, epsilon, step);
    onStep?.(index + 1, x);
  }
  return x;
}
