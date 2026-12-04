import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { essBulk, mcseMean, rhat } from '../src/diagnostics.ts';
import { TARGETS } from '../src/models.ts';
import { Chain, leapfrog } from '../src/nuts.ts';
import { Rng } from '../src/rng.ts';

interface Row { mean: number; sd: number; mcse: number }
const ref = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url), 'utf8')) as
  { models: Record<string, { quantities: Record<string, Row> }> };

function run(id: string, seed: number, warmup = 1000, draws = 1000) {
  const t = TARGETS.find((m) => m.id === id)!;
  const out: number[][][] = t.names.map(() => []);
  for (let c = 0; c < 4; c++) {
    const rng = new Rng(seed * 7919 + c);
    const init = t.init.map((v) => v + (2 * rng.uniform() - 1));
    const chain = new Chain(t.logp, init, warmup, rng);
    for (let i = 0; i < warmup; i++) chain.step();
    const rows: number[][] = t.names.map(() => []);
    for (let i = 0; i < draws; i++) {
      chain.step();
      t.report(chain.z.q).forEach((v, k) => rows[k].push(v));
    }
    rows.forEach((r, k) => out[k].push(r));
  }
  return { t, out };
}

for (const id of ['banana', 'correlated', 'eight_schools']) {
  test(`TypeScript NUTS agrees with the Python engine on ${id}`, () => {
    const { t, out } = run(id, 1);
    t.names.forEach((name, k) => {
      const q = ref.models[id].quantities;
      const want = q[name] ?? q[`${name}[0]`];
      const flat = out[k].flat();
      const m = flat.reduce((a, b) => a + b, 0) / flat.length;
      const sd = Math.sqrt(flat.reduce((a, v) => a + (v - m) ** 2, 0) / (flat.length - 1));
      const se = Math.hypot(mcseMean(out[k]), want.mcse);
      assert.ok(Math.abs(m - want.mean) < 5 * se, `${id} ${name}: mean ${m} vs ${want.mean} (se ${se})`);
      assert.ok(Math.abs(sd / want.sd - 1) < 0.1, `${id} ${name}: sd ${sd} vs ${want.sd}`);
      assert.ok(rhat(out[k]) < 1.02, `${id} ${name}: rhat ${rhat(out[k])}`);
      assert.ok(essBulk(out[k]) > 300, `${id} ${name}: ess ${essBulk(out[k])}`);
    });
  });
}

test('hand-written gradients match finite differences', () => {
  for (const t of TARGETS) {
    const rng = new Rng(5);
    const q = t.init.map((v) => v + 0.7 * rng.normal());
    const [, g] = t.logp(q);
    q.forEach((_, i) => {
      const up = q.slice(), dn = q.slice();
      up[i] += 1e-6; dn[i] -= 1e-6;
      const num = (t.logp(up)[0] - t.logp(dn)[0]) / 2e-6;
      assert.ok(Math.abs(num - g[i]) < 1e-5 * Math.max(1, Math.abs(num)), `${t.id} coordinate ${i}`);
    });
  }
});

test('leapfrog energy error is second order', () => {
  const f = (q: number[]): [number, number[]] => [-0.5 * (q[0] ** 2 + 4 * q[1] ** 2), [-q[0], -4 * q[1]]];
  const err = (eps: number, n: number) => {
    let z = { q: [1, 0.5], p: [0.3, -0.8], logp: f([1, 0.5])[0], grad: f([1, 0.5])[1] };
    const h = (s: typeof z) => -s.logp + 0.5 * (s.p[0] ** 2 + s.p[1] ** 2);
    const h0 = h(z);
    for (let i = 0; i < n; i++) z = leapfrog(z, eps, [1, 1], f);
    return Math.abs(h(z) - h0);
  };
  const ratio = err(0.1, 10) / err(0.05, 20);
  assert.ok(ratio > 3.6 && ratio < 4.4, `ratio ${ratio}`);
});

test('the centred funnel produces divergences', () => {
  const t = TARGETS.find((m) => m.id === 'funnel')!;
  const chain = new Chain(t.logp, t.init, 200, new Rng(3));
  let div = 0;
  for (let i = 0; i < 600; i++) div += chain.step().divergent ? 1 : 0;
  assert.ok(div > 0);
});
