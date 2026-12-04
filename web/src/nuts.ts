// Multinomial NUTS with Stan's warm-up, a compact port of augurline/infer/hmc.py.
import type { Rng } from './rng.ts';

export type LogDensity = (q: number[]) => [number, number[]];
interface Point { q: number[]; p: number[]; logp: number; grad: number[] }
// pos is the signed position along the trajectory: +1, +2, ... forwards and -1, -2, ... backwards.
export interface TreePoint { q: number[]; divergent: boolean; pos: number }
export interface Stats { acceptStat: number; nLeapfrog: number; depth: number; divergent: boolean; energy: number; stepSize: number }

const MAX_DELTA_H = 1000;

const dot = (a: number[], b: number[]) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const add = (a: number[], b: number[]) => a.map((v, i) => v + b[i]);
const logAdd = (a: number, b: number) => {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
};

function hamiltonian(z: Point, invM: number[]): number {
  let k = 0;
  for (let i = 0; i < z.p.length; i++) k += z.p[i] * z.p[i] * invM[i];
  const h = -z.logp + 0.5 * k;
  return Number.isNaN(h) ? Infinity : h;
}

export function leapfrog(z: Point, eps: number, invM: number[], f: LogDensity): Point {
  const half = 0.5 * eps;
  const pHalf = z.p.map((p, i) => p + half * z.grad[i]);
  const q = z.q.map((x, i) => x + eps * invM[i] * pHalf[i]);
  const [logp, grad] = f(q);
  return { q, p: pHalf.map((p, i) => p + half * grad[i]), logp, grad };
}

const crit = (psMinus: number[], psPlus: number[], rho: number[]) => dot(psPlus, rho) > 0 && dot(psMinus, rho) > 0;

type Subtree = [boolean, Point, number[], number[], number[], number[], number[], number];

class Tree {
  nLeapfrog = 0;
  sumMetro = 0;
  divergent = false;
  fwd = 0;
  bck = 0;
  z!: Point;
  private f: LogDensity;
  private eps: number;
  private invM: number[];
  private rng: Rng;
  private h0: number;
  private onPoint: (p: TreePoint) => void;

  constructor(f: LogDensity, eps: number, invM: number[], rng: Rng, h0: number, onPoint: (p: TreePoint) => void) {
    this.f = f; this.eps = eps; this.invM = invM; this.rng = rng; this.h0 = h0; this.onPoint = onPoint;
  }

  sharp(p: number[]): number[] { return p.map((v, i) => v * this.invM[i]); }

  build(depth: number, sign: number): Subtree {
    if (depth === 0) {
      const z = leapfrog(this.z, sign * this.eps, this.invM, this.f);
      this.z = z;
      this.nLeapfrog++;
      const h = hamiltonian(z, this.invM);
      const divergent = h - this.h0 > MAX_DELTA_H;
      if (divergent) this.divergent = true;
      const lw = this.h0 - h;
      this.sumMetro += lw > 0 ? 1 : Math.exp(lw);
      this.onPoint({ q: z.q, divergent, pos: sign > 0 ? ++this.fwd : -++this.bck });
      const ps = this.sharp(z.p);
      return [!divergent, z, ps, ps, z.p.slice(), z.p, z.p, lw];
    }
    const s1 = this.build(depth - 1, sign);
    if (!s1[0]) return s1;
    const s2 = this.build(depth - 1, sign);
    if (!s2[0]) return s2;
    const [, z1, psBeg, psIEnd, rho1, pBeg, pIEnd, lw1] = s1;
    const [, z2, psFBeg, psEnd, rho2, pFBeg, pEnd, lw2] = s2;
    const lw = logAdd(lw1, lw2);
    const z = this.rng.uniform() < Math.exp(lw2 - lw) ? z2 : z1;
    const rho = add(rho1, rho2);
    const ok = crit(psBeg, psEnd, rho) && crit(psBeg, psFBeg, add(rho1, pFBeg)) && crit(psIEnd, psEnd, add(rho2, pIEnd));
    return [ok, z, psBeg, psEnd, rho, pBeg, pEnd, lw];
  }
}

export function nutsTransition(z0: Point, f: LogDensity, eps: number, invM: number[], rng: Rng, maxDepth: number,
                               onPoint: (p: TreePoint) => void): [Point, Stats] {
  const p0 = invM.map((m) => rng.normal() / Math.sqrt(m));
  const start: Point = { ...z0, p: p0 };
  const h0 = hamiltonian(start, invM);
  const tree = new Tree(f, eps, invM, rng, h0, onPoint);
  let zFwd = start, zBck = start, zSample = start;
  const ps0 = tree.sharp(p0);
  let psFwdBck = ps0, psFwdFwd = ps0, psBckFwd = ps0, psBckBck = ps0;
  let pFwdBck = p0, pFwdFwd = p0, pBckFwd = p0, pBckBck = p0;
  let rho = p0.slice();
  let lsw = 0;
  let depth = 0;
  while (depth < maxDepth) {
    let ok: boolean, zProp: Point, rhoFwd: number[], rhoBck: number[], lwSub: number;
    if (rng.uniform() > 0.5) {
      tree.z = zFwd;
      rhoBck = rho;
      pBckFwd = pFwdFwd; psBckFwd = psFwdFwd;
      [ok, zProp, psFwdBck, psFwdFwd, rhoFwd, pFwdBck, pFwdFwd, lwSub] = tree.build(depth, 1);
      zFwd = tree.z;
    } else {
      tree.z = zBck;
      rhoFwd = rho;
      pFwdBck = pBckBck; psFwdBck = psBckBck;
      [ok, zProp, psBckFwd, psBckBck, rhoBck, pBckFwd, pBckBck, lwSub] = tree.build(depth, -1);
      zBck = tree.z;
    }
    if (!ok) break;
    depth++;
    if (lwSub > lsw || rng.uniform() < Math.exp(lwSub - lsw)) zSample = zProp;
    lsw = logAdd(lsw, lwSub);
    rho = add(rhoBck, rhoFwd);
    const persist = crit(psBckBck, psFwdFwd, rho) && crit(psBckBck, psFwdBck, add(rhoBck, pFwdBck))
      && crit(psBckFwd, psFwdFwd, add(rhoFwd, pBckFwd));
    if (!persist) break;
  }
  const n = Math.max(1, tree.nLeapfrog);
  return [zSample, { acceptStat: tree.sumMetro / n, nLeapfrog: tree.nLeapfrog, depth, divergent: tree.divergent,
    energy: hamiltonian(zSample, invM), stepSize: eps }];
}

export function metricWindows(numWarmup: number): [number, number][] {
  let init = 75, term = 50, base = 25;
  if (numWarmup < 20) return [];
  if (init + term + base > numWarmup) {
    init = Math.floor(0.15 * numWarmup); term = Math.floor(0.1 * numWarmup); base = numWarmup - (init + term);
  }
  const out: [number, number][] = [];
  let start = init, size = base;
  const stop = numWarmup - term;
  while (start < stop) {
    let end = start + size;
    if (end + 2 * size > stop) end = stop;
    out.push([start, end]);
    start = end; size *= 2;
  }
  return out;
}

// One chain: state, warm-up and the per-iteration step.
export class Chain {
  z: Point;
  eps: number;
  invM: number[];
  i = 0;
  private mu: number;
  private counter = 0;
  private sBar = 0;
  private xBar = 0;
  private windows: [number, number][];
  private wN = 0;
  private wMean: number[] = [];
  private wM2: number[] = [];
  private f: LogDensity;
  private numWarmup: number;
  private rng: Rng;
  private target: number;
  private maxDepth: number;

  constructor(f: LogDensity, q0: number[], numWarmup: number, rng: Rng, target = 0.8, maxDepth = 10) {
    this.f = f; this.numWarmup = numWarmup; this.rng = rng; this.target = target; this.maxDepth = maxDepth;
    const [logp, grad] = f(q0);
    this.z = { q: q0, p: q0.map(() => 0), logp, grad };
    this.invM = q0.map(() => 1);
    this.windows = metricWindows(numWarmup);
    this.eps = this.findStep(1);
    this.mu = Math.log(10 * this.eps);
  }

  private findStep(eps: number): number {
    const tryOnce = (e: number) => {
      const z = { ...this.z, p: this.invM.map((m) => this.rng.normal() / Math.sqrt(m)) };
      return hamiltonian(z, this.invM) - hamiltonian(leapfrog(z, e, this.invM, this.f), this.invM);
    };
    const dir = tryOnce(eps) > Math.log(0.8) ? 1 : -1;
    for (let k = 0; k < 100; k++) {
      const dh = tryOnce(eps);
      if (dir === 1 && !(dh > Math.log(0.8))) break;
      if (dir === -1 && !(dh < Math.log(0.8))) break;
      eps = dir === 1 ? eps * 2 : eps / 2;
      if (eps > 1e7 || eps < 1e-12) break;
    }
    return eps;
  }

  step(onPoint: (p: TreePoint) => void = () => {}): Stats {
    const [z, st] = nutsTransition(this.z, this.f, this.eps, this.invM, this.rng, this.maxDepth, onPoint);
    this.z = z;
    if (this.i < this.numWarmup) this.adapt(st.acceptStat);
    this.i++;
    return st;
  }

  private adapt(acceptStat: number): void {
    this.counter++;
    const a = Math.min(1, acceptStat);
    const eta = 1 / (this.counter + 10);
    this.sBar = (1 - eta) * this.sBar + eta * (this.target - a);
    const x = this.mu - (this.sBar * Math.sqrt(this.counter)) / 0.05;
    const xEta = this.counter ** -0.75;
    this.xBar = (1 - xEta) * this.xBar + xEta * x;
    this.eps = Math.exp(x);
    const i = this.i;
    for (const [start, end] of this.windows) {
      if (i === start) { this.wN = 0; this.wMean = this.z.q.map(() => 0); this.wM2 = this.z.q.map(() => 0); }
      if (i >= start && i < end) {
        this.wN++;
        this.z.q.forEach((v, k) => {
          const d = v - this.wMean[k];
          this.wMean[k] += d / this.wN;
          this.wM2[k] += d * (v - this.wMean[k]);
        });
      }
      if (i + 1 === end) {
        const n = this.wN;
        this.invM = this.wM2.map((m) => (n / (n + 5)) * (m / (n - 1)) + 1e-3 * (5 / (n + 5)));
        this.eps = this.findStep(this.eps);
        this.mu = Math.log(10 * this.eps);
        this.counter = 0; this.sBar = 0; this.xBar = 0;
      }
    }
    if (i + 1 === this.numWarmup) this.eps = Math.exp(this.xBar);
  }
}
