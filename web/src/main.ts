import { essBulk, essTail, ranks, rhat } from './diagnostics.ts';
import { TARGETS, type Target } from './models.ts';
import { Chain, type TreePoint } from './nuts.ts';
import { Rng } from './rng.ts';

const CHAINS = 4;
const WARMUP = 300;
const MAX_DRAWS = 1500;
const COLOURS = ['#e8c46a', '#7fc8f8', '#c49cf0', '#8fe3b0'];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const targetSel = $<HTMLSelectElement>('target');
const speed = $<HTMLInputElement>('speed');
const runBtn = $<HTMLButtonElement>('run');
const sky = $<HTMLCanvasElement>('sky');
const trace = $<HTMLCanvasElement>('trace');
const rank = $<HTMLCanvasElement>('rank');

interface State {
  target: Target;
  chains: Chain[];
  draws: number[][][]; // chain -> quantity -> draws (after warm-up)
  points: { x: number; y: number; chain: number }[];
  trees: { pts: TreePoint[]; chosen: number[]; chain: number }[];
  divergences: { x: number; y: number }[];
  iter: number;
  running: boolean;
  background: HTMLCanvasElement | null;
}

let state: State;

for (const t of TARGETS) {
  const o = document.createElement('option');
  o.value = t.id;
  o.textContent = t.label;
  targetSel.append(o);
}

function reset(): void {
  const target = TARGETS.find((t) => t.id === targetSel.value) ?? TARGETS[0];
  const chains = [];
  for (let c = 0; c < CHAINS; c++) {
    const rng = new Rng(2026 + 101 * c);
    chains.push(new Chain(target.logp, target.init.map((v) => v + (2 * rng.uniform() - 1)), WARMUP, rng));
  }
  state = {
    target, chains, draws: chains.map(() => target.names.map(() => [])), points: [], trees: [], divergences: [],
    iter: 0, running: state?.running ?? true, background: null,
  };
  draw();
}

function advance(n: number): void {
  for (let k = 0; k < n; k++) {
    if (state.iter >= WARMUP + MAX_DRAWS) {
      setRunning(false);
      return;
    }
    state.chains.forEach((chain, c) => {
      const pts: TreePoint[] = [{ q: chain.z.q, divergent: false, pos: 0 }];
      const st = chain.step((p) => pts.push(p));
      const v = state.target.view;
      if (c === 0 || k === n - 1) {
        state.trees.push({ pts, chosen: chain.z.q, chain: c });
        if (state.trees.length > 6) state.trees.shift();
      }
      // Only divergences after warm-up count; early warm-up tries huge step sizes on purpose.
      if (state.iter >= WARMUP && st.divergent) {
        for (const p of pts) if (p.divergent) state.divergences.push({ x: p.q[v.x], y: p.q[v.y] });
      }
      if (state.iter >= WARMUP) {
        state.target.report(chain.z.q).forEach((val, i) => state.draws[c][i].push(val));
      }
      state.points.push({ x: chain.z.q[v.x], y: chain.z.q[v.y], chain: c });
    });
    state.iter++;
  }
  if (state.points.length > 6000) state.points.splice(0, state.points.length - 6000);
}

function fit(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ratio = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const h = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    if (canvas === sky) state.background = null;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return ctx;
}

function skyMap(w: number, h: number) {
  const v = state.target.view;
  const pad = 28;
  return {
    x: (a: number) => pad + ((a - v.xr[0]) / (v.xr[1] - v.xr[0])) * (w - 2 * pad),
    y: (b: number) => h - pad - ((b - v.yr[0]) / (v.yr[1] - v.yr[0])) * (h - 2 * pad),
  };
}

function background(w: number, h: number): HTMLCanvasElement {
  // The target density as a faint nebula, with fixed "background stars" for the theme.
  const off = document.createElement('canvas');
  off.width = Math.max(1, Math.round(w));
  off.height = Math.max(1, Math.round(h));
  const ctx = off.getContext('2d')!;
  const t = state.target;
  const v = t.view;
  const cell = 6;
  const base = t.init.slice();
  const vals: number[] = [];
  let max = -Infinity;
  for (let py = 0; py < h; py += cell) {
    for (let px = 0; px < w; px += cell) {
      const q = base.slice();
      q[v.x] = v.xr[0] + ((px + cell / 2 - 28) / (w - 56)) * (v.xr[1] - v.xr[0]);
      q[v.y] = v.yr[0] + ((h - 28 - py - cell / 2) / (h - 56)) * (v.yr[1] - v.yr[0]);
      const lp = t.logp(q)[0];
      vals.push(lp);
      if (lp > max) max = lp;
    }
  }
  let i = 0;
  for (let py = 0; py < h; py += cell) {
    for (let px = 0; px < w; px += cell) {
      const a = Math.exp(Math.max(-30, vals[i++] - max));
      ctx.fillStyle = `rgba(120, 140, 255, ${(0.32 * Math.sqrt(a)).toFixed(3)})`;
      ctx.fillRect(px, py, cell, cell);
    }
  }
  const rng = new Rng(7);
  for (let k = 0; k < 140; k++) {
    ctx.fillStyle = `rgba(255, 255, 255, ${(0.15 + 0.35 * rng.uniform()).toFixed(2)})`;
    ctx.fillRect(rng.uniform() * w, rng.uniform() * h, 1.2, 1.2);
  }
  ctx.strokeStyle = 'rgba(232, 196, 106, 0.35)';
  ctx.lineWidth = 1;
  ctx.strokeRect(28, 28, w - 56, h - 56);
  ctx.fillStyle = '#a8a6b8';
  ctx.font = '12px "Avenir Next", Verdana, sans-serif';
  ctx.fillText(v.xl, w - 28 - ctx.measureText(v.xl).width, h - 10);
  ctx.save();
  ctx.translate(14, 28 + ctx.measureText(v.yl).width);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(v.yl, 0, 0);
  ctx.restore();
  return off;
}

function drawSky(): void {
  const ctx = fit(sky);
  const w = sky.clientWidth, h = sky.clientHeight;
  if (!state.background) state.background = background(w, h);
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(state.background, 0, 0, w, h);
  const m = skyMap(w, h);
  for (const p of state.points) {
    ctx.fillStyle = COLOURS[p.chain] + '88';
    ctx.fillRect(m.x(p.x) - 1, m.y(p.y) - 1, 2, 2);
  }
  const v = state.target.view;
  state.trees.forEach((tree, k) => {
    const alpha = (k + 1) / state.trees.length;
    ctx.strokeStyle = `rgba(232, 228, 212, ${(0.55 * alpha).toFixed(2)})`;
    ctx.lineWidth = 1;
    // Leapfrog points arrive in build order; sort them along the trajectory to draw one path.
    const pts = tree.pts.filter((p) => !p.divergent).sort((a, b) => a.pos - b.pos);
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(m.x(p.q[v.x]), m.y(p.q[v.y])) : ctx.moveTo(m.x(p.q[v.x]), m.y(p.q[v.y]))));
    ctx.stroke();
    for (const p of tree.pts) {
      ctx.fillStyle = p.divergent ? '#ff6b5e' : `rgba(255, 250, 230, ${alpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(m.x(p.q[v.x]), m.y(p.q[v.y]), 1.8, 0, 2 * Math.PI);
      ctx.fill();
    }
    if (k === state.trees.length - 1) {
      ctx.strokeStyle = COLOURS[tree.chain];
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(m.x(tree.chosen[v.x]), m.y(tree.chosen[v.y]), 5, 0, 2 * Math.PI);
      ctx.stroke();
    }
  });
  ctx.fillStyle = '#ff6b5e';
  for (const d of state.divergences.slice(-400)) {
    ctx.fillRect(m.x(d.x) - 2, m.y(d.y) - 2, 4, 4);
  }
}

function drawTrace(): void {
  const ctx = fit(trace);
  const w = trace.clientWidth, h = trace.clientHeight;
  ctx.clearRect(0, 0, w, h);
  const q = state.target.names.length;
  const rowH = h / q;
  ctx.font = '11px "Avenir Next", Verdana, sans-serif';
  for (let i = 0; i < q; i++) {
    const all = state.draws.flatMap((c) => c[i]);
    const top = i * rowH;
    ctx.fillStyle = '#a8a6b8';
    ctx.fillText(state.target.names[i], 6, top + 14);
    if (all.length < 2) continue;
    let lo = Infinity, hi = -Infinity;
    for (const v of all) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const n = state.draws[0][i].length;
    state.draws.forEach((c, ci) => {
      ctx.strokeStyle = COLOURS[ci] + 'cc';
      ctx.lineWidth = 1;
      ctx.beginPath();
      c[i].forEach((v, k) => {
        const x = 4 + (k / Math.max(1, n - 1)) * (w - 8);
        const y = top + rowH - 6 - ((v - lo) / (hi - lo || 1)) * (rowH - 24);
        if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.stroke();
    });
  }
  if (state.iter < WARMUP) {
    ctx.fillStyle = '#a8a6b8';
    ctx.fillText(`warming up: ${state.iter} / ${WARMUP}`, 6, h - 8);
  }
}

function drawRank(): void {
  const ctx = fit(rank);
  const w = rank.clientWidth, h = rank.clientHeight;
  ctx.clearRect(0, 0, w, h);
  const q = state.target.names.length;
  const n = state.draws[0][0].length;
  ctx.font = '11px "Avenir Next", Verdana, sans-serif';
  if (n < 10) {
    ctx.fillStyle = '#a8a6b8';
    ctx.fillText('rank plots appear after warm-up', 8, 18);
    return;
  }
  const bins = 10;
  const colW = w / q;
  for (let i = 0; i < q; i++) {
    const r = ranks(state.draws.map((c) => c[i]));
    const total = CHAINS * n;
    const cellH = (h - 24) / CHAINS;
    ctx.fillStyle = '#a8a6b8';
    ctx.fillText(state.target.names[i], i * colW + 6, h - 6);
    r.forEach((cr, ci) => {
      const counts = new Array<number>(bins).fill(0);
      for (const v of cr) counts[Math.min(bins - 1, Math.floor(((v - 1) / total) * bins))]++;
      const expected = n / bins;
      const base = ci * cellH + cellH - 4;
      counts.forEach((c, b) => {
        const bw = (colW - 12) / bins;
        const bh = Math.min(cellH - 6, (c / (2 * expected)) * (cellH - 6));
        ctx.fillStyle = COLOURS[ci] + 'bb';
        ctx.fillRect(i * colW + 6 + b * bw, base - bh, Math.max(1, bw - 1), bh);
      });
      ctx.strokeStyle = 'rgba(233, 228, 212, 0.35)';
      ctx.beginPath();
      ctx.moveTo(i * colW + 6, base - (cellH - 6) / 2);
      ctx.lineTo(i * colW + colW - 6, base - (cellH - 6) / 2);
      ctx.stroke();
    });
  }
}

const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');

function drawTable(): void {
  const body = document.querySelector('#diag tbody')!;
  const rows = state.target.names.map((name, i) => {
    const ch = state.draws.map((c) => c[i]);
    const flat = ch.flat();
    if (flat.length < 4 * CHAINS) return `<tr><th scope="row">${name}</th><td colspan="5">waiting for draws</td></tr>`;
    const m = flat.reduce((a, b) => a + b, 0) / flat.length;
    const sd = Math.sqrt(flat.reduce((a, v) => a + (v - m) ** 2, 0) / (flat.length - 1));
    const r = rhat(ch);
    return `<tr><th scope="row">${name}</th><td>${fmt(m)}</td><td>${fmt(sd)}</td>` +
      `<td class="${r > 1.01 ? 'warn' : ''}">${fmt(r, 3)}</td><td>${fmt(essBulk(ch), 0)}</td><td>${fmt(essTail(ch), 0)}</td></tr>`;
  });
  body.innerHTML = rows.join('');
  const c0 = state.chains[0];
  $('sampler').textContent = `step size ${fmt(c0.eps, 3)} (chain 1) · divergences after warm-up ${state.divergences.length}` +
    ` · iteration ${state.iter} of ${WARMUP + MAX_DRAWS}, the first ${WARMUP} are warm-up`;
}

function draw(): void {
  drawSky();
  drawTrace();
  drawRank();
  drawTable();
  const last = state.trees[state.trees.length - 1];
  $('status').textContent = last
    ? `Last trajectory: ${last.pts.length - 1} leapfrog steps${last.pts.some((p) => p.divergent) ? ', divergent' : ''}.`
    : 'Press Step or Run to start.';
}

function setRunning(on: boolean): void {
  state.running = on;
  runBtn.textContent = on ? 'Pause' : 'Run';
}

let lastTable = 0;
function frame(time: number): void {
  if (state.running) {
    advance(Number(speed.value));
    drawSky();
    drawTrace();
    if (time - lastTable > 500) {
      drawRank();
      drawTable();
      lastTable = time;
    }
  }
  requestAnimationFrame(frame);
}

runBtn.addEventListener('click', () => setRunning(!state.running));
$('step').addEventListener('click', () => { setRunning(false); advance(1); draw(); });
$('reset').addEventListener('click', () => reset());
targetSel.addEventListener('change', () => reset());
window.addEventListener('resize', () => draw());

const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
reset();
if (reduced) setRunning(false);
requestAnimationFrame(frame);
