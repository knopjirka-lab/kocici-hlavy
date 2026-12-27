// Zařadí do hry nahrávky ze stránky nastroje/nahravani.html: node nastroje/namluvene.mjs <rozbalená složka>
// Potřebuje ffmpeg. Ořízne ticho, srovná hlasitost jako u ostatních hlasů a doplní data/hlasy.txt. Pak spustit nastroje/verze.mjs.
import { readdirSync, writeFileSync } from 'node:fs'; import { execFileSync, spawnSync } from 'node:child_process'; import { fileURLToPath } from 'node:url'; import { dirname, join } from 'node:path';
const S = process.argv[2], R = join(dirname(fileURLToPath(import.meta.url)), '..'), H = join(R, 'hlasy'); if (!S) throw new Error('chybí složka s nahrávkami'); let n = 0;
const CIST = 'highpass=f=80,silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,areverse,silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.1,areverse';
for (const f of readdirSync(S)) {
  const m = /^([0-9a-z]{11})\.(webm|ogg|m4a)$/.exec(f); if (!m) continue;
  const r = spawnSync('ffmpeg', ['-hide_banner', '-i', join(S, f), '-af', CIST + ',loudnorm=print_format=summary', '-f', 'null', '-'], { encoding: 'utf8' }).stderr, L = +(/Input Integrated:\s+(-?[\d.]+)/.exec(r) || [])[1]; if (!Number.isFinite(L)) { console.warn('ticho, vynechávám', f); continue; }
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', join(S, f), '-af', `${CIST},volume=${(-21.5 - L).toFixed(2)}dB,alimiter=limit=0.9:level=0`, '-ac', '1', '-ar', '48000', '-c:a', 'libopus', '-b:a', '32k', join(H, m[1] + '.ogg')]); n++;
}
writeFileSync(join(R, 'data/hlasy.txt'), readdirSync(H).filter(f => f.endsWith('.ogg')).map(f => f.slice(0, 11)).sort().join('')); console.log('zařazeno nahrávek:', n);
