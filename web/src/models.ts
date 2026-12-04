// Targets with hand-written gradients. Each matches a model in bench/record_reference.py.

export interface Target {
  id: string;
  label: string;
  dim: number;
  names: string[];
  // Unconstrained -> reported value for each named quantity.
  report: (q: number[]) => number[];
  logp: (q: number[]) => [number, number[]];
  // Which two coordinates the sky chart shows, and their window.
  view: { x: number; y: number; xr: [number, number]; yr: [number, number]; xl: string; yl: string };
  init: number[];
}

const banana: Target = {
  id: 'banana', label: 'Banana', dim: 2, names: ['a', 'b'],
  report: (q) => [q[0], q[1]],
  logp: ([a, b]) => {
    const r = b - a * a + 1;
    return [-0.5 * a * a - 0.5 * r * r, [-a + 2 * r * a, -r]];
  },
  view: { x: 0, y: 1, xr: [-3.4, 3.4], yr: [-3.5, 8], xl: 'a', yl: 'b' },
  init: [0.5, 0],
};

const RHO = 0.9;
const correlated: Target = {
  id: 'correlated', label: 'Correlated Gaussian', dim: 2, names: ['q[0]', 'q[1]'],
  report: (q) => [q[0], q[1]],
  logp: ([x, y]) => {
    const k = 1 / (1 - RHO * RHO);
    const gx = -k * (x - RHO * y), gy = -k * (y - RHO * x);
    return [0.5 * (x * gx + y * gy), [gx, gy]];
  },
  view: { x: 0, y: 1, xr: [-3.5, 3.5], yr: [-3.5, 3.5], xl: 'q[0]', yl: 'q[1]' },
  init: [1, -1],
};

const funnel: Target = {
  id: 'funnel', label: "Neal's funnel (centred)", dim: 2, names: ['v', 'x'],
  report: (q) => [q[0], q[1]],
  logp: ([v, x]) => {
    const e = Math.exp(-v);
    return [-(v * v) / 18 - 0.5 * x * x * e - 0.5 * v, [-v / 9 + 0.5 * x * x * e - 0.5, -x * e]];
  },
  view: { x: 1, y: 0, xr: [-12, 12], yr: [-8, 8], xl: 'x', yl: 'v' },
  init: [0, 0.5],
};

const Y = [28, 8, -3, 7, -1, 1, 18, 12];
const SIGMA = [15, 10, 16, 11, 9, 11, 10, 18];
const eightSchools: Target = {
  id: 'eight_schools', label: 'Eight schools (non-centred)', dim: 10, names: ['mu[0]', 'tau[0]', 'z[0]'],
  report: (q) => [q[0], Math.exp(q[1]), q[2]],
  logp: (q) => {
    const mu = q[0], lt = q[1], tau = Math.exp(lt);
    let lp = (-mu * mu) / 50 - (tau * tau) / 50 + lt;
    const g = new Array<number>(10).fill(0);
    g[0] = -mu / 25;
    g[1] = (-tau * tau) / 25 + 1;
    for (let i = 0; i < 8; i++) {
      const z = q[2 + i], theta = mu + tau * z, s2 = SIGMA[i] * SIGMA[i];
      const r = (Y[i] - theta) / s2;
      lp += -0.5 * z * z - (0.5 * (Y[i] - theta) * (Y[i] - theta)) / s2;
      g[0] += r;
      g[1] += r * tau * z;
      g[2 + i] = -z + r * tau;
    }
    return [lp, g];
  },
  view: { x: 0, y: 1, xr: [-12, 18], yr: [-5, 3.5], xl: 'mu', yl: 'log tau' },
  init: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

export const TARGETS: Target[] = [banana, funnel, correlated, eightSchools];
