// Rank-normalised split R-hat and bulk/tail ESS, ported from augurline/diagnostics.py.

const mean = (x: number[]) => x.reduce((a, b) => a + b, 0) / x.length;
const variance = (x: number[]) => { const m = mean(x); return x.reduce((a, v) => a + (v - m) ** 2, 0) / (x.length - 1); };

function ndtri(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const lo = 0.02425;
  if (p < lo) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > 1 - lo) return -ndtri(1 - p);
  const q = p - 0.5, r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

export function split(chains: number[][]): number[][] {
  const out: number[][] = [];
  for (const c of chains) {
    const h = Math.floor(c.length / 2);
    out.push(c.slice(0, h), c.slice(c.length - h));
  }
  return out;
}

function rhatBasic(chains: number[][]): number {
  const n = chains[0].length;
  if (chains.length < 2 || n < 2) return NaN;
  const w = mean(chains.map(variance));
  const b = n * variance(chains.map(mean));
  if (w === 0) return b === 0 ? 1 : Infinity;
  return Math.sqrt((((n - 1) / n) * w + b / n) / w);
}

export function ranks(chains: number[][]): number[][] {
  const flat: [number, number, number][] = [];
  chains.forEach((c, ci) => c.forEach((v, i) => flat.push([v, ci, i])));
  const order = flat.map((_, k) => k).sort((x, y) => flat[x][0] - flat[y][0]);
  const r = new Array<number>(flat.length);
  for (let j = 0; j < order.length;) {
    let k = j;
    while (k + 1 < order.length && flat[order[k + 1]][0] === flat[order[j]][0]) k++;
    for (let t = j; t <= k; t++) r[order[t]] = 0.5 * (j + k) + 1;
    j = k + 1;
  }
  const out = chains.map((c) => new Array<number>(c.length));
  flat.forEach(([, ci, i], k) => { out[ci][i] = r[k]; });
  return out;
}

function rankNormalise(chains: number[][]): number[][] {
  const s = chains.reduce((a, c) => a + c.length, 0);
  return ranks(chains).map((c) => c.map((r) => ndtri((r - 0.375) / (s + 0.25))));
}

function fold(chains: number[][]): number[][] {
  const pooled = chains.flat().sort((a, b) => a - b);
  const n = pooled.length;
  const med = n % 2 ? pooled[(n - 1) / 2] : 0.5 * (pooled[n / 2 - 1] + pooled[n / 2]);
  return chains.map((c) => c.map((v) => Math.abs(v - med)));
}

export function rhat(chains: number[][]): number {
  // Split before ranking, so the middle draw of an odd-length chain takes no part (as in ArviZ).
  return Math.max(rhatBasic(rankNormalise(split(chains))), rhatBasic(rankNormalise(split(fold(chains)))));
}

export function ess(chains: number[][]): number {
  const m = chains.length, n = chains[0].length;
  if (n < 4) return NaN;
  const means = chains.map(mean);
  const acov = (c: number[], mu: number, t: number) => { let s = 0; for (let i = 0; i + t < n; i++) s += (c[i] - mu) * (c[i + t] - mu); return s / n; };
  const chainVar = chains.map((c, k) => (acov(c, means[k], 0) * n) / (n - 1));
  const meanVar = mean(chainVar);
  let varPlus = (meanVar * (n - 1)) / n;
  if (m > 1) varPlus += variance(means);
  if (varPlus === 0 || meanVar === 0) return NaN;
  const rho = (t: number) => 1 - (meanVar - mean(chains.map((c, k) => acov(c, means[k], t)))) / varPlus;
  const rh = new Array<number>(n + 1).fill(0);
  rh[0] = 1;
  let even = 1, odd = rho(1);
  rh[1] = odd;
  let t = 1;
  while (t < n - 3 && even + odd > 0) {
    even = rho(t + 1); odd = rho(t + 2);
    if (even + odd >= 0) { rh[t + 1] = even; rh[t + 2] = odd; }
    t += 2;
  }
  const maxT = t - 2;
  if (even > 0) rh[maxT + 1] = even;
  for (t = 1; t <= maxT - 2; t += 2) {
    if (rh[t + 1] + rh[t + 2] > rh[t - 1] + rh[t]) rh[t + 1] = rh[t + 2] = 0.5 * (rh[t - 1] + rh[t]);
  }
  let tau = -1 + rh[maxT + 1];
  for (let k = 0; k <= maxT; k++) tau += 2 * rh[k];
  tau = Math.max(tau, 1 / Math.log10(m * n));
  return (m * n) / tau;
}

export const essBulk = (chains: number[][]) => ess(rankNormalise(split(chains)));

export function essTail(chains: number[][]): number {
  const pooled = chains.flat().sort((a, b) => a - b);
  const quantile = (q: number) => {
    const pos = q * (pooled.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, pooled.length - 1);
    return pooled[lo] + (pos - lo) * (pooled[hi] - pooled[lo]);
  };
  let out = Infinity;
  for (const q of [0.05, 0.95]) {
    const cut = quantile(q);
    out = Math.min(out, ess(split(chains.map((c) => c.map((v) => (v <= cut ? 1 : 0))))));
  }
  return out;
}

export function mcseMean(chains: number[][]): number {
  return Math.sqrt(variance(chains.flat()) / ess(split(chains)));
}
