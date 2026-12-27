// node nastroje/jeden-soubor.mjs cesta.html
// Složí celou hru do jednoho souboru, který jde spustit dvojklikem bez internetu.
import { readFileSync, writeFileSync, readdirSync } from 'node:fs'; import { fileURLToPath } from 'node:url'; import { dirname, join } from 'node:path';
const R = join(dirname(fileURLToPath(import.meta.url)), '..'), b64 = f => readFileSync(join(R, f)).toString('base64'), txt = f => readFileSync(join(R, f), 'utf8').replace(/<\/script/g, '<\\/script'), V = '(?:\\?v=[0-9a-f]{8})?';
let h = readFileSync(join(R, 'index.html'), 'utf8'); const sub = (re, by) => { if (!re.test(h)) throw new Error('nenalezeno ' + re); h = h.replace(re, () => by); };
const S = { 'data/lide.bin': b64('data/lide.bin'), 'data/tvare.webp': b64('data/tvare.webp'), 'data/kun.bin': b64('data/kun.bin') }; for (const f of readdirSync(join(R, 'hlasy'))) S['hlasy/' + f] = b64('hlasy/' + f); for (const f of readdirSync(join(R, 'desky'))) S['desky/' + f] = b64('desky/' + f); for (const f of readdirSync(join(R, 'zvuky'))) S['zvuky/' + f] = b64('zvuky/' + f);
sub(/<script defer src="https:\/\/cloud\.umami[^>]*><\/script>\n?/, ''); sub(/<link rel="manifest"[^>]*>\n?/, ''); h = h.replace(/<link rel="(?:preload|modulepreload)"[^>]*>\n?/g, '');
sub(/<script>\n\/\* Stahování/, `<script>window.__PAK=${JSON.stringify({ mapa: b64('data/mapa.bin'), trasy: b64('data/trasy.bin'), hlasy: b64('data/hlasy.txt') })};window.__PAKZ=${JSON.stringify(S)}</script>\n<script>\n/* Stahování`);
h = h.replace(/url\((pisma\/[a-z-]+\.woff2)\)/g, (_, f) => `url(data:font/woff2;base64,${b64(f)})`); h = h.replace(new RegExp('url\\(uvod\\.jpg' + V + '\\)', 'g'), () => `url(data:image/jpeg;base64,${b64('uvod.jpg')})`); h = h.replace(/href="(ikona-\d+\.png)"/g, (_, f) => `href="data:image/png;base64,${b64(f)}"`);
sub(new RegExp('<script defer src="knihovny\\.js' + V + '"[^>]*></script>'), `<script>${txt('knihovny.js')}</script>`); sub(new RegExp('<script type="module" src="hra\\.js' + V + '"[^>]*></script>'), `<script type="module">${txt('hra.js')}</script>`);
const out = process.argv[2] || join(R, '..', 'sofer-1935.html'); writeFileSync(out, h); console.log(out, (h.length / 1e6).toFixed(1) + ' MB');
