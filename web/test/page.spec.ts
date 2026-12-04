import { expect, test, type Page } from '@playwright/test';

async function noSidewaysOverflow(page: Page) {
  const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(over).toBeLessThanOrEqual(0);
}

async function canvasHasInk(page: Page, name: string) {
  const canvas = page.getByRole('img', { name });
  await expect(canvas).toBeVisible();
  const lit = await canvas.evaluate((el) => {
    const c = el as HTMLCanvasElement;
    const d = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
    return n;
  });
  expect(lit).toBeGreaterThan(100);
}

for (const width of [375, 1024]) {
  test(`runs and draws every view at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    // Substitute the fallback font for the design fonts.
    await page.addInitScript(() => {
      const s = document.createElement('style');
      s.textContent = '* { font-family: Verdana, sans-serif !important; }';
      document.addEventListener('DOMContentLoaded', () => document.head.append(s));
    });
    await page.goto('./');
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    await page.getByRole('slider', { name: 'Speed' }).fill('40');
    await expect(page.getByRole('cell', { name: 'waiting for draws' }).first()).toBeHidden({ timeout: 30_000 });
    for (const name of ['Posterior draws and the current NUTS trajectory', 'Trace plots of every chain', 'Rank histograms per chain']) {
      await canvasHasInk(page, name);
    }
    const table = page.getByRole('table', { name: 'Diagnostics' });
    await expect(table.getByRole('rowheader', { name: 'a' })).toBeVisible();
    await noSidewaysOverflow(page);
    for (const control of [page.getByRole('combobox', { name: 'Target' }), page.getByRole('slider', { name: 'Speed' })]) {
      const box = (await control.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(width);
    }
    await page.screenshot({ path: `test-results/page-${width}.png`, fullPage: true });
  });
}

test('the centred funnel shows divergences and the controls work', async ({ page }) => {
  await page.goto('./');
  await page.getByRole('combobox', { name: 'Target' }).selectOption({ label: "Neal's funnel (centred)" });
  await page.getByRole('slider', { name: 'Speed' }).fill('40');
  await expect(page.getByText(/divergences after warm-up [1-9]/)).toBeVisible({ timeout: 40_000 });
  // A fast run may already have reached its last draw on a slow machine and stopped by itself,
  // so the controls are checked on a fresh run after Reset, far from that limit.
  await page.getByRole('button', { name: 'Reset' }).click();
  await expect(page.getByRole('status')).toHaveText(/Press Step or Run|leapfrog steps/);
  await page.getByRole('slider', { name: 'Speed' }).fill('1');
  const toggle = page.getByRole('button', { name: /^(Run|Pause)$/ });
  if ((await toggle.textContent()) === 'Run') await toggle.click();
  await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible();
  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(page.getByRole('button', { name: 'Run' })).toBeVisible();
  const before = await page.getByText(/iteration \d+/).textContent();
  await page.getByRole('button', { name: 'Step' }).click();
  await expect(page.getByText(/iteration \d+/)).not.toHaveText(before!);
  await expect(page.getByRole('button', { name: 'Run' })).toBeVisible();
});
