// Před nasazením: node nastroje/verze.mjs
// Doplní za jména souborů v index.html otisk obsahu (?v=…), aby si prohlížeč nikdy nesmíchal starou a novou verzi.
import { readFileSync, writeFileSync, statSync } from 'node:fs'; import { createHash } from 'node:crypto'; import { fileURLToPath } from 'node:url'; import { dirname, join } from 'node:path';
const R = join(dirname(fileURLToPath(import.meta.url)), '..'), I = join(R, 'index.html'); let h = readFileSync(I, 'utf8');
for (const f of ['hra.js', 'knihovny.js', 'data/mapa.bin', 'data/trasy.bin', 'data/hlasy.txt', 'data/lide.bin', 'data/kun.bin', 'data/zver.bin', 'data/satnik.bin', 'data/tvare.webp']) {
  const b = readFileSync(join(R, f)), v = createHash('sha256').update(b).digest('hex').slice(0, 8), re = new RegExp(f.replace(/[.]/g, '\\.') + '(\\?v=[0-9a-f]{8})?', 'g'); if (!re.test(h)) throw new Error('v index.html chybí ' + f); h = h.replace(re, `${f}?v=${v}`);
}
h = h.replace(/(\['data\/[a-z]+\.(?:bin|txt)\?v=[0-9a-f]{8}', )\d+/g, (m, a) => a + statSync(join(R, /data\/[a-z.]+/.exec(a)[0])).size); // velikosti kvůli ukazateli a kontrole úplnosti
writeFileSync(I, h); console.log('index.html má nové otisky');
