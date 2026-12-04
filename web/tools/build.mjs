// Strip TypeScript types with Node's built-in stripper and copy the static files to dist/.
import { copyFileSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const web = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(web, 'dist');
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const f of readdirSync(join(web, 'src'))) {
  if (!f.endsWith('.ts')) continue;
  const js = stripTypeScriptTypes(readFileSync(join(web, 'src', f), 'utf8'), { mode: 'strip' })
    .replace(/from '(\.\/[\w-]+)\.ts'/g, "from '$1.js'");
  writeFileSync(join(out, f.replace(/\.ts$/, '.js')), js);
}
for (const f of ['index.html', 'style.css']) copyFileSync(join(web, f), join(out, f));
writeFileSync(join(out, '.nojekyll'), '');
console.log(`built ${out}`);
