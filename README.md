# Šofér – Praha 1935

Hra v prohlížeči, běží na [pansofer.cz](https://pansofer.cz). Web se nasazuje z větve `main`.

| Soubor | Co v něm je |
|---|---|
| `index.html` | stránka, vzhled, stahování dat |
| `hra.js` | celá hra |
| `knihovny.js` | three.js a fflate |
| `data/` | mapa, trasy a seznam hlasů |
| `data/kun.bin` | koně, vyrábí je `nastroje/kun/kun.py`, stahují se až po spuštění hry |
| `data/satnik.bin` | obleky z Oděvního domu Nohavička, stahují se až u obchodu nebo když je má šofér na sobě |
| `hlasy/` | jednotlivé věty, stahují se, až když je někdo řekne |
| `desky/` | gramofonové desky, stahují se až při hraní |
| `zvuky/` | hovor davu, déšť na dlažbě a pára lokomotivy, stahují se, až když jsou potřeba |

Před nasazením změny spusťte `node nastroje/verze.mjs`, doplní do `index.html` nové otisky souborů.
Verzi do jednoho souboru bez internetu udělá `node nastroje/jeden-soubor.mjs sofer-1935.html`.
Hlasy se dají namluvit na stránce `nastroje/nahravani.html`. Uložený ZIP rozbalte a do hry ho zařadí `node nastroje/namluvene.mjs <složka>`.
