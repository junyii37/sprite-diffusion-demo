// Single-sprite CPU implementation of diffusion.py and sample.py.
// All tensors use flat, channel-last storage. A linear layer acts on each patch.
const F32 = Float32Array;
function decodeModel(encoded) {
  return Object.fromEntries(Object.entries(encoded).map(([name, data]) => {
    const bytes = Uint8Array.from(atob(data), ch => ch.charCodeAt(0));
    return [name, new F32(bytes.buffer)];
  }));
}

function dense(model, name, x) {
  const weight = model[name + ".weight"], bias = model[name + ".bias"];
  const width = weight.length / bias.length;
  const out = new F32(x.length / width * bias.length);
  let pos = 0;
  for (let start = 0; start < x.length; start += width) {
    let p = 0;
    for (let row = 0; row < bias.length; row++) {
      let sum = bias[row];
      for (let i = 0; i < width; i++) sum += x[start + i] * weight[p++];
      out[pos++] = sum;
    }
  }
  return out;
}

function silu(v) {
  return v / (1 + Math.exp(-v));
}

function block(model, name, x, embedding) {
  const u = dense(model, name + ".proj", x);
  const c = dense(model, name + ".cond", embedding);
  const gamma = model[name + ".post.0.weight"], beta = model[name + ".post.0.bias"];
  const h = new F32(u.length);
  for (let start = 0; start < u.length; start += c.length) {
    let mean = 0, variance = 0;
    for (let i = 0; i < c.length; i++) mean += (u[start+i] += c[i]);
    mean /= c.length;
    for (let i = 0; i < c.length; i++) variance += (u[start+i] - mean) ** 2;
    const inv = 1 / Math.sqrt(variance / c.length + 1e-5);
    for (let i = 0; i < c.length; i++) {
      h[start+i] = silu((u[start+i] - mean) * inv * gamma[i] + beta[i]);
    }
  }
  const result = dense(model, name + ".post.2", h);
  for (let i = 0; i < u.length; i++) result[i] += u[i];
  return result;
}

// Reorder 2 x 2 neighborhoods. The decoder appends the encoder skip per pixel.
function patches(x, side, inverse=false, skip=null) {
  const pixels = side * side, channels = x.length / pixels;
  const stride = channels + (skip ? skip.length / pixels : 0);
  const out = new F32(pixels * stride);
  for (let p = 0; p < pixels; p++) {
    const r = Math.floor(p / side), c = p % side;
    const q = ((r >> 1) * (side >> 1) + (c >> 1)) * 4 + (r % 2) * 2 + c % 2;
    const start = (inverse ? q : p) * channels;
    const dest = (inverse ? p : q) * stride;
    out.set(x.subarray(start, start + channels), dest);
    if (skip) out.set(skip.subarray(p*(stride-channels), (p+1)*(stride-channels)), dest+channels);
  }
  return out;
}

function predict(m, x, t, context) {
  const e = new F32(37);
  for (let i = 0; i < 16; i++) {
    const angle = Math.fround(Math.fround(t) * m.freq[i]);
    e[i] = Math.cos(angle);
    e[16+i] = Math.sin(angle);
  }
  e.set(context, 32);
  const embedding = dense(m, "emb.2", dense(m, "emb.0", e).map(silu)).map(silu);
  const apply = (name, input) => block(m, name, input, embedding);
  const a = apply("e1", patches(x, 16));
  const b = apply("e2", patches(a, 8));
  const d = apply("e3", patches(b, 4));
  let h = apply("mid", patches(d, 2));
  h = apply("d3", patches(h, 2, true, d));
  h = apply("d2", patches(h, 4, true, b));
  h = apply("d1", patches(h, 8, true, a));
  return patches(dense(m, "out", h), 16, true);
}

// Reproducible Box-Muller noise. The browser and PyTorch use different RNGs.
function noiseSource(seed) {
  const uniform = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
  return () => F32.from({length: 16 * 16 * 3}, () =>
    Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform()));
}

function sampleSprite(m, {schedule, seed, steps, cfg, context, method="ddim"}) {
  if (method === "ddpm" && steps !== 100) throw new Error("DDPM needs 100 steps");
  const coeff = t => schedule === "cosine"
    ? [Math.cos(Math.PI*t/2), Math.sin(Math.PI*t/2)]
    : [Math.sqrt(1-t), Math.sqrt(t)];
  const gaussian = noiseSource(seed);
  const x = gaussian(), empty = new F32(5);
  const trace = [{time:100, pixels:x.slice()}];
  for (let step = 0; step < steps; step++) {
    const t = (steps-step)/steps, j = (steps-step-1)/steps;
    const [a,s] = coeff(t), [ap,sp] = coeff(j);
    const u = predict(m, x, t, empty), c = predict(m, x, t, context);
    const r = a/ap, beta = 1-r*r;
    const extra = method === "ddpm" && j > 0 ? gaussian() : null;
    for (let i = 0; i < x.length; i++) {
      const v = u[i] + cfg * (c[i] - u[i]);
      const x0 = Math.max(-1, Math.min(1, a*x[i] - s*v));
      if (method === "ddpm") {
        const mu = (ap*beta*x0 + r*sp*sp*x[i])/(s*s);
        x[i] = extra ? mu + Math.sqrt(beta)*sp/s*extra[i] : mu;
      } else {
        x[i] = ap*x0 + sp*(x[i] - a*x0)/s;
      }
    }
    if ((step+1) % (steps/5) === 0) trace.push({time:Math.round(j*100), pixels:x.slice()});
  }
  return trace;
}
