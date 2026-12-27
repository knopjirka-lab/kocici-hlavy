"""Vymodeluje koně do hry a uloží ho do data/kun.bin.
   Spuštění: pip install numpy scikit-image fast-simplification; python3 nastroje/kun/kun.py
   Tělo je hladký objem složený ze svalů (vzdálenostní funkce), z něj síť ve třech podrobnostech,
   klouby, hříva a ocas z pramenů a postroj, který přesně sedí na povrchu.
   Souřadnice: x do strany, y nahoru, z dopředu, metry, kopyta stojí na nule."""
import numpy as np, json, gzip, os, sys
from skimage.measure import marching_cubes
import fast_simplification
from multiprocessing import Pool
R = np.random.default_rng(7)
A = lambda *a: np.array(a, float)
def krok(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# ---- hlava má vlastní souřadnice: s od temene k nozdrám, v kolmo k čelu ----
TEM = A(2.02, 1.03); HD = A(-.735, .678); HN = A(.678, .735)
def hl(s, v): return TEM + HD * s + HN * v
# ---- svaly ----
def cr(P, n):  # hladká křivka řídicími body
    P = np.asarray(P, float); m = len(P); t = np.linspace(0, m - 1, n); i = np.minimum(t.astype(int), m - 2); a = (t - i)[:, None]
    p0 = P[np.maximum(i - 1, 0)]; p1 = P[i]; p2 = P[i + 1]; p3 = P[np.minimum(i + 2, m - 1)]
    return p1 + .5 * a * (p2 - p0 + a * (2 * p0 - 5 * p1 + 4 * p2 - p3 + a * (3 * (p1 - p2) + p3 - p0)))
class Trubka:  # řídicí body [y, z, poloměr v bočním pohledu, poloměr do šířky, x]
    def __init__(s, P, k, n=None):
        P = np.array([list(p) + [0] * (5 - len(p)) for p in P], float); s.C = cr(P, n or (len(P) - 1) * 4 + 1); s.C[:, 2:4] = np.maximum(s.C[:, 2:4], .004); s.k = k
        r = s.C[:, 2].max() + .13; s.lo = A(max(0, (s.C[:, 4] - s.C[:, 3]).min() - .13), (s.C[:, 0]).min() - r, s.C[:, 1].min() - r); s.hi = A((s.C[:, 4] + s.C[:, 3]).max() + .13, s.C[:, 0].max() + r, s.C[:, 1].max() + r)
    def d(s, x, y, z):
        o = np.full(x.shape, 9., np.float32)
        for a, b in zip(s.C[:-1], s.C[1:]):
            dy, dz = b[0] - a[0], b[1] - a[1]; L = dy * dy + dz * dz + 1e-9; t = np.clip(((y - a[0]) * dy + (z - a[1]) * dz) / L, 0, 1)
            r = a[2] + t * (b[2] - a[2]); w = a[3] + t * (b[3] - a[3]); X = (x - a[4] - t * (b[4] - a[4])) / w; V2 = ((y - a[0] - t * dy) ** 2 + (z - a[1] - t * dz) ** 2)
            k0 = np.sqrt(X * X + V2 / (r * r)); k1 = np.sqrt((X / w) ** 2 + V2 / r ** 4) + 1e-6; np.minimum(o, np.where(k0 < .05, -np.minimum(r, w), k0 * (k0 - 1) / k1), out=o)
        return o
def El(y, z, ry, rz, rx, x, k, rot=0):  # svalové bříško natočené o rot v bočním pohledu
    e = Trubka([[0, 0, 1, 1, 0], [0, 0, 1, 1, 0]], k, 2); m = max(ry, rz) + .13; e.lo = A(max(0, x - rx - .13), y - m, z - m); e.hi = A(x + rx + .13, y + m, z + m); c, s = np.cos(rot), np.sin(rot)
    def d(X, Y, Z):
        a, b = Y - y, Z - z; u, v = a * c + b * s, -a * s + b * c; X = X - x; k0 = np.sqrt((X / rx) ** 2 + (u / ry) ** 2 + (v / rz) ** 2); k1 = np.sqrt((X / rx ** 2) ** 2 + (u / ry ** 2) ** 2 + (v / rz ** 2) ** 2) + 1e-6; return np.where(k0 < .05, -min(rx, ry, rz), k0 * (k0 - 1) / k1)
    e.d = d; return e
H = lambda s, v, r, rx, x=0: [*hl(s, v), r, rx, x]
def HE(s, v, rs, rv, rx, x, k): return El(*hl(s, v), rs, rv, rx, x, k, np.arctan2(HD[1], HD[0]))
TRUP = [
    Trubka([[1.27, -.55, .285, .255], [1.262, -.3, .3, .285], [1.205, -.05, .325, .305], [1.185, .16, .335, .3], [1.19, .34, .335, .26], [1.2, .47, .285, .205]], .05),
    Trubka([[1.44, .5, .1, .055], [1.5, .3, .1, .062], [1.455, .1, .085, .1], [1.44, -.12, .09, .14], [1.455, -.36, .105, .13], [1.425, -.58, .1, .1], [1.41, -.76, .07, .06]], .09),  # hřbet, kohoutek, záď
    El(1.37, -.47, .19, .26, .15, .12, .07, .15), El(1.09, .66, .14, .1, .085, .085, .06), El(1.0, .1, .13, .3, .12, .1, .08)]
KRK = [Trubka([[1.27, .42, .27, .15], [1.4, .56, .24, .118], [1.56, .7, .198, .094], [1.72, .835, .162, .08], [1.865, .945, .133, .073], [1.95, .995, .105, .066]], .08),
       Trubka([[1.62, .46, .05, .035], [1.79, .6, .045, .03], [1.93, .74, .042, .028], [2.02, .88, .04, .026], [2.045, .98, .04, .03]], .07)]  # hřeben
PZ = [Trubka([[1.35, -.5, .2, .1, .13], [1.16, -.53, .285, .115, .15], [1.0, -.47, .23, .1, .165], [.88, -.505, .158, .084, .16], [.76, -.592, .116, .068, .15], [.66, -.672, .08, .053, .145], [.58, -.712, .058, .044, .143], [.5, -.728, .053, .042, .143], [.4, -.722, .043, .034, .143], [.28, -.712, .04, .031, .143], [.2, -.706, .046, .036, .143], [.165, -.698, .054, .043, .143], [.115, -.668, .043, .038, .143], [.075, -.642, .05, .046, .143]], .045),
      Trubka([[.88, -.64, .03, .024, .15], [.74, -.722, .024, .02, .146], [.625, -.785, .027, .022, .143], [.53, -.768, .027, .023, .143], [.38, -.752, .017, .017, .143], [.2, -.742, .021, .021, .143]], .035),  # Achillova šlacha, hlezno, šlachy
      Trubka([[1.4, -.72, .09, .06, .075], [1.18, -.785, .1, .062, .1], [.95, -.7, .07, .045, .14]], .05), El(.985, -.265, .1, .085, .062, .19, .06), El(.8, -.5, .1, .045, .035, .185, .035, .5)]
PP = [Trubka([[1.46, .36, .1, .05, .09], [1.27, .5, .15, .07, .14], [1.1, .59, .135, .078, .155], [.98, .5, .125, .08, .165], [.86, .455, .098, .072, .165], [.74, .45, .075, .057, .16], [.62, .452, .055, .046, .158], [.53, .457, .056, .049, .157], [.46, .448, .044, .04, .156], [.36, .44, .039, .031, .156], [.24, .437, .038, .03, .156], [.175, .443, .052, .041, .156], [.12, .475, .041, .037, .156], [.075, .503, .049, .045, .156]], .04),
      Trubka([[1.22, .28, .1, .04, .185], [1.02, .35, .095, .055, .185], [.9, .39, .06, .045, .175]], .05), Trubka([[.56, .41, .022, .02, .156], [.44, .405, .017, .016, .156], [.2, .398, .021, .02, .156]], .02), El(1.13, .62, .1, .08, .045, .195, .05), El(.83, .5, .09, .04, .03, .185, .03)]
HL = [Trubka([H(.0, -.045, .075, .062), H(.1, -.05, .1, .084), H(.2, -.058, .1, .08), H(.31, -.05, .082, .06), H(.41, -.04, .064, .047), H(.51, -.036, .055, .046), H(.585, -.045, .053, .05)], .04),
      HE(.155, -.115, .1, .085, .03, .05, .04), HE(.19, .0, .05, .03, .03, .068, .03), Trubka([H(.2, -.045, .02, .014, .082), H(.29, -.055, .016, .012, .067), H(.4, -.06, .012, .01, .046)], .025),
      HE(.6, -.02, .04, .032, .024, .034, .025), HE(.635, -.062, .032, .036, .042, 0, .03)]
CEL = [Trubka([H(.22, -.125, .042, .026, .038), H(.34, -.108, .034, .022, .026), H(.45, -.098, .028, .02, .014), H(.55, -.098, .024, .024, .004)], .03), HE(.585, -.108, .03, .026, .032, 0, .025)]
SKUP = dict(trup=TRUP, krk=KRK, pz=PZ, pp=PP, hl=HL, cel=CEL)
def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def body(P, sk=None):  # vzdálenost bodů od povrchu; sk = jen některá skupina svalů
    x = np.abs(P[:, 0]); y = P[:, 1]; z = P[:, 2]; d = np.full(len(P), 9.); g = {}
    for n, L in SKUP.items():
        if sk and n not in sk: continue
        e = np.full(len(P), 9.)
        for t in L:
            v = t.d(x, y, z); e = smin(e, v, t.k); d = smin(d, v, t.k if t is not L[0] else max(t.k, .05))
        g[n] = e
    return rez(d, x, y, z, sk), g
NOZ = hl(.612, -.012); OKO = hl(.185, .004); OX = .083
def rez(d, x, y, z, sk=None):  # nozdry, oční důlky a štěrbina huby
    if sk: return d
    e = HE(.61, -.014, .021, .011, .014, .052, 0).d(x, y, z); d = -smin(-d, e, .018)
    e = El(*OKO, .02, .024, .02, OX + .004, 0).d(x, y, z); d = -smin(-d, e, .02)
    m = Trubka([H(.5, -.084, .0055, .012, .045), H(.56, -.083, .006, .014, .046), H(.625, -.09, .005, .05, 0)], 0).d(x, y, z); return -smin(-d, m, .008)
def pole(h):
    lo, hi = A(0, .06, -1.02), A(.42, 2.2, 1.68); ax = [np.arange(lo[i], hi[i], h, dtype=np.float32) for i in range(3)]; D = np.full([len(a) for a in ax], 9., np.float32)
    for L in SKUP.values():
        for t in L:
            i = [slice(max(0, int((t.lo[j] - lo[j]) / h)), int((t.hi[j] - lo[j]) / h) + 2) for j in range(3)]; X = np.meshgrid(*[ax[j][i[j]] for j in range(3)], indexing='ij', sparse=False); D[tuple(i)] = smin(D[tuple(i)], t.d(*X), t.k if t is not L[0] else max(t.k, .05))
    i = ax[1].searchsorted(1.4); j = ax[2].searchsorted(1.0); X = np.meshgrid(ax[0], ax[1][i:], ax[2][j:], indexing='ij'); D[:, i:, j:] = rez(D[:, i:, j:], *X)
    F = np.concatenate([D[:0:-1], D]); V, T, _, _ = marching_cubes(F, 0, spacing=(h, h, h)); V += A(-(len(ax[0]) - 1) * h, lo[1], lo[2]); return V, T
def grad(P, h=.004):
    G = np.stack([body(P + h * e)[0] - body(P - h * e)[0] for e in np.eye(3)], 1); return G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
def ao(P, N):
    o = np.zeros(len(P))
    for h, w in ((.015, .3), (.04, .3), (.09, .25), (.18, .3)):
        o += w * np.clip((h - np.minimum(body(P + N * h)[0], P[:, 1] + N[:, 1] * h + .02)) / h, 0, 1)
    return np.clip(1.08 - o, .22, 1)
# ---- klouby: klidová poloha ----
J = dict(panev=[0, 1.36, -.42], trup=[0, 1.36, -.12], krk1=[0, 1.36, .5], krk2=[0, 1.7, .82], hlava=[0, 1.95, 1.0], celist=[0, *hl(.17, -.09)], ucho=[.05, *hl(.0, .03)], vicko=[OX, *OKO],
         oc=[[0, 1.475, -.83], [0, 1.4, -.965], [0, 1.16, -1.03], [0, .86, -1.02]],
         zad=[[.15, 1.24, -.5], [.17, .985, -.3], [.143, .565, -.735], [.143, .165, -.698], [.143, .0, -.62]], pred=[[.15, 1.1, .62], [.165, .92, .43], [.157, .525, .455], [.156, .17, .44], [.156, .0, .52]])
KOSTI = ['panev', 'trup', 'krk1', 'krk2', 'hlava', 'celist', 'uchoL', 'uchoP', 'oc0', 'oc1', 'oc2', 'oc3', *[f'{n}{i}{j}' for n in ('z', 'p') for i in (0, 1) for j in range(4)], 'zebra', 'vicko']
B = {n: i for i, n in enumerate(KOSTI)}; NB = len(KOSTI)
def rovina(P, a, j, b, w):  # kolik bodu patří za kloub j
    a, j, b = A(*a[1:]), A(*j[1:]), A(*b[1:]); m = (j - a) / np.linalg.norm(j - a) + (b - j) / np.linalg.norm(b - j); m /= np.linalg.norm(m); s = (P[:, 1:] - j) @ m; return krok(-w, w, s)
def vahy(P):
    W = np.zeros((len(P), NB)); _, g = body(P); x, y, z = P.T; zb = np.ones(len(P))
    h = krok(.05, -.03, np.minimum(g['hl'], g['cel']) - g['krk']) * krok(1.4, 1.5, y) * krok(.93, 1.04, z + (y - 1.9) * .35); c = krok(.012, -.012, g['cel'] - g['hl']) * h * krok(*(-.07, -.095), (P[:, 1:] - TEM) @ HN); W[:, B['celist']] = c; W[:, B['hlava']] = h - c; zb -= h
    for n, q, o1, o2, zz in (('z', 'pz', 1.48, 1.0, -.1), ('p', 'pp', 1.4, .98, .1)):
        K = J['zad' if n == 'z' else 'pred']; L = krok(.07, -.03, g[q] - np.minimum(g['trup'], g['krk'])) * krok(o1, o2, y) * krok(.0, .07, np.abs(x)); L = np.where(y < .8, 1, L) * (z < 0 if n == 'z' else z >= 0) * zb
        w1 = rovina(P, K[0], K[1], K[2], .1); w2 = rovina(P, K[1], K[2], K[3], .05); w3 = rovina(P, K[2], K[3], K[4], .03); s = [1 - w1, w1 * (1 - w2), w1 * w2 * (1 - w3), w1 * w2 * w3]
        for i in (0, 1):
            for j in range(4): W[:, B[f'{n}{i}{j}']] += L * s[j] * (x > 0 if i == 0 else x <= 0)
        zb = zb - L
    k1 = rovina(P, [0, 1.2, .3], J['krk1'], J['krk2'], .17); k2 = rovina(P, J['krk1'], J['krk2'], J['hlava'], .16); p = krok(-.05, -.42, z); r = krok(-.42, -.12, z) * krok(.52, .25, z) * krok(1.48, 1.3, y)
    W[:, B['krk2']] += zb * k1 * k2; W[:, B['krk1']] += zb * k1 * (1 - k2); W[:, B['panev']] += zb * (1 - k1) * p * (1 - r); W[:, B['trup']] += zb * (1 - k1) * (1 - p) * (1 - r); W[:, B['zebra']] += zb * (1 - k1) * r; return W
# ---- sběr sítí ----
class Sit:
    def __init__(s): s.P, s.N, s.W, s.I, s.U, s.T, s.n = [], [], [], [], [], [], 0
    def add(s, P, N, W, T, m, a=None, u=None):
        n = len(P); W = np.tile(W, (n, 1)) if W.ndim == 1 else W; s.P.append(P); s.N.append(N); s.W.append(W); s.I.append(np.stack([np.full(n, m), np.round((np.ones(n) if a is None else a) * 255)], 1)); s.U.append(np.zeros((n, 2)) if u is None else u); s.T.append(np.asarray(T) + s.n); s.n += n
kost = lambda *a: sum((np.eye(NB)[B[n]] * w for n, w in a), np.zeros(NB))
def normaly(P, T):
    N = np.zeros_like(P); f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for i in range(3): np.add.at(N, T[:, i], f)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def mriz(P, zav=False):  # síť z řad bodů [řada, bod, 3]
    a, b = P.shape[:2]; I = np.arange(a * b).reshape(a, b); q = [(I[i, j], I[i, (j + 1) % b], I[i + 1, (j + 1) % b], I[i + 1, j]) for i in range(a - 1) for j in range(b if zav else b - 1)]; T = np.array([t for p, r, s, v in q for t in ((p, r, s), (p, s, v))]); return P.reshape(-1, 3), T
def ven(P, N, T, c):  # normály i trojúhelníky ven od osy
    f = np.sum(N * (P - c)) < 0; return (-N, T[:, ::-1]) if f else (N, T)
def koule(c, r, a=12, b=8):
    t = np.linspace(0, np.pi, b); f = np.linspace(0, 2 * np.pi, a, endpoint=False); N = np.stack([np.outer(np.sin(t), np.cos(f)), np.outer(np.cos(t), np.ones(a)), np.outer(np.sin(t), np.sin(f))], -1); P, T = mriz(N * r, True); N = P / r; N, T = ven(P, N, T, 0) if True else 0; return P + c, N, T
# ---- části ----
def kopyta(S, n):
    for nn, K in (('z', J['zad']), ('p', J['pred'])):
        for i in (0, 1):
            f = np.linspace(0, 2 * np.pi, n, endpoint=False); z0 = K[3][2] + (.06 if nn == 'z' else .065); rad = [(.1, .05, .052, 0), (.088, .054, .058, .004), (.07, .055, .058, .01), (.002, .067, .076, .036), (0, .06, .068, .036)]
            P = np.array([[[np.cos(t) * a, y, z0 + o + np.sin(t) * b * (1 if np.sin(t) > 0 else .86)] for t in f] for y, a, b, o in rad]); P[..., 0] += K[3][0] * (1 if i == 0 else -1); V, T = mriz(P, True); N = normaly(V, T); N, T = ven(V, N, T, V.mean(0)); S.add(V, N, kost((f'{nn}{i}3', 1)), T, 2, .55 + .45 * krok(0, .06, V[:, 1]))
def oci(S, a, b):
    for q in (1, -1):
        c = A(q * (OX - .008), *OKO); P, N, T = koule(c, .0235, a, b); S.add(P, N, kost(('hlava', 1)), T, 5, np.full(len(P), .9))
        if a > 8:  # horní víčko: skořápka, která se umí zavřít
            P, N, T = koule(A(0, 0, 0), .0262, a, b); k = P[T].mean(1); T = T[(k[:, 1] > .0085 - k[:, 2] * .3)]; S.add(P + c, N, kost(('vicko', 1)), T, 0, np.full(len(P), .7))
def usi(S, n):
    for q in (1, -1):
        c = A(q * J['ucho'][0], *J['ucho'][1:]); L = []
        for u in np.linspace(0, 1, n + 1):
            w = .032 * (np.sin(np.pi * min(1, .3 + u * .7)) ** .7) * (1 - u ** 6 * .6) * (1.0 if u < 1 else .03) + .003; ot = 2.75 - 1.25 * krok(0, .55, u)  # otevřený boltec
            L.append([[q * (.012 * u + np.sin(f) * w * .8), u * .165, -np.cos(f) * w * .85 + .012 * np.sin(u * 3) + w * .3] for f in np.linspace(-ot, ot, 2 * n + 1)])
        P = np.array(L); P = P @ np.array([[1, 0, 0], [0, .93, .1], [0, -.1, .93]]); V, T = mriz(P); N = normaly(V, T); ax = P.mean(1).repeat(P.shape[1], 0); N, T = ven(V, N, T, ax); W = kost(('uchoL' if q > 0 else 'uchoP', 1)); S.add(V + c, N, W, T, 0, .6 + .4 * np.clip(V[:, 1] / .06, 0, 1)); f = np.tile(np.abs(np.linspace(-1, 1, 2 * n + 1)), n + 1); S.add(V + c - N * .003, -N, W, T[:, ::-1], 6, .35 + .5 * f)
def promitni(P, o):  # posune bod na povrch + o
    for _ in range(6): d = body(P[None])[0][0]; P = P - grad(P[None])[0] * (d - o) * .9
    return P
def pramen(S, D, sir, W, seed, m=1, N0=None, a=None, ex=3):  # vlasy: mírně prohnutý pásek po dráze D
    D = np.array(D); n = len(D); t = np.gradient(D, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; nn = np.array(N0); nn = nn - t * np.sum(nn * t, 1, keepdims=True); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9; b = np.cross(t, nn); v = np.linspace(0, 1, n); s = sir * (.55 + .45 * krok(0, .25, v)) * (1 - .7 * krok(.5, 1, v)); us = np.linspace(-1, 1, ex)
    P = np.stack([D + b * (s * u)[:, None] - nn * (s * .35 * u * u)[:, None] for u in us], 1); N = np.stack([nn + b * u * .55 for u in us], 1).reshape(-1, 3); N /= np.linalg.norm(N, axis=1, keepdims=True); V, T = mriz(P); U = np.stack([np.tile((us + 1) / 2 * .11 + (seed % 8) * .125, n), v.repeat(ex)], 1); S.add(V, N, W(V) if callable(W) else W, T, m, None if a is None else np.asarray(a).repeat(ex), U)
def hriva(S, n, seg, sir):  # padá na pravou stranu krku
    K = cr([[2.085, .985], [2.065, .9], [1.975, .765], [1.84, .625], [1.69, .5], [1.6, .4]], 60)
    def w(V): X = vahy(V); X[:, B['zebra']] = 0; X[:, B['celist']] = 0; return X / X.sum(1, keepdims=True)
    for i in range(n):
        u = (i + .5) / n; y, z = K[int(u * 59)]; pr = i % 3; dl = (.17 + .15 * np.sin(np.pi * min(1, .25 + u * .8))) * R.uniform(.8, 1.15) * (1, .85, .6)[pr]; p = promitni(A((.006, -.004, .012)[pr], y + .03, z - .02), .004); st = -1 if i % 3 else 1; dl = dl if st < 0 else R.uniform(.05, .075); D, Nn = [p - A(0, .015, 0)], [A(.3 * st, .8, -.5)]; v = A(st, .35, -.1) if pr < 2 else A(.75 * st, .6, -.4)
        for j in range(seg):
            g = grad(p[None])[0]; q = v * (1 - j / seg) + A(0, -1.1, .12 + .25 * R.uniform(-.5, .5)) * (j / seg + .25); q -= g * min(0, q @ g); q /= np.linalg.norm(q); p = p + q * dl / seg; d = body(p[None])[0][0]; o = .011 + .012 * (pr == 0) + .01 * np.sin(j / seg * 3); p = p + g * (o - d) * (1 if d < o else .75); D.append(p); Nn.append(g + A(0, .15, 0))
        pramen(S, D, sir * R.uniform(.85, 1.2), w, i * 5 + 1, N0=Nn, a=np.linspace(.75, 1, seg + 1))
    for i in range(max(4, n // 7)):  # kštice na čele
        a = R.uniform(-1, 1); s = np.linspace(-.035, R.uniform(.17, .24), seg + 1); D = [A(a * (.018 + .03 * t / .2), *hl(t, .055 + (.012 if t > 0 else .03) - .035 * krok(.02, .2, t) + .004 * (i % 3))) for t in s]; D = [p + grad(p[None])[0] * max(0, .009 - body(p[None])[0][0]) for p in D]; pramen(S, D, sir * .8, kost(('hlava', 1)), i * 3, N0=[A(a * .3, *HN)] * len(D))
def ocas(S, n, seg, sir):
    o0 = [A(*p) for p in J['oc']]
    def w(V): y = V[:, 1]; a = krok(1.47, 1.36, y); b = krok(1.32, 1.05, y); c = krok(1.02, .72, y); X = np.zeros((len(V), NB)); X[:, B['oc0']] = 1 - a; X[:, B['oc1']] = a * (1 - b); X[:, B['oc2']] = a * b * (1 - c); X[:, B['oc3']] = a * b * c; return X
    osa = cr([[1.485, -.8], [1.475, -.89], [1.4, -.97], [1.25, -1.015], [1.05, -1.035], [.8, -1.03], [.55, -1.01], [.42, -1.0]], 80); sil = lambda u: .02 + .062 * np.sin(np.pi * min(1, .12 + u * .72)) ** 1.1
    for i in range(n):
        f = i * 2.39996; st = R.uniform(0, .22) if i > n * .3 else .02; kon = R.uniform(.78, 1) if i % 4 else R.uniform(.55, .75); D, Nn = [], []; rr = .55 + .45 * (i % 3) / 2
        for u in np.linspace(st, kon, seg + 1):
            y, z = osa[int(u * 79)]; ty, tz = osa[min(79, int(u * 79) + 2)] - osa[max(0, int(u * 79) - 2)]; l = np.hypot(ty, tz); e = A(0, -tz / l, ty / l); r = sil(u) * rr * (krok(st - .06, st + .15, u) if u < .5 else 1); d = A(1, 0, 0) * np.cos(f) + e * np.sin(f); D.append(A(0, y, z) + d * r + A(R.normal(0, .003), 0, 0)); Nn.append(d + A(0, .1, 0))
        pramen(S, D, sir * R.uniform(.85, 1.2), w, i * 5, N0=Nn, a=np.full(seg + 1, .55 + .45 * rr))
def rousy(S, n):  # delší srst nad kopyty
    for nn, K in (('z', J['zad']), ('p', J['pred'])):
        for i in (0, 1):
            for j in range(n):
                f = (j / (n - 1) - .5) * 4.2; d = A(np.sin(f), 0, -np.cos(f)); c = A(K[3][0] * (1 if i == 0 else -1), K[3][1], K[3][2]); l = .125 * (.55 + .45 * np.cos(f * .55)); D = [c + d * (.036 + .018 * np.sin(t * 2.4)) + A(0, .05 - l * t, .03 * t - .012 * t * np.cos(f)) for t in (0, .5, 1)]; pramen(S, D, .021, kost((f'{nn}{i}3', .7), (f'{nn}{i}2', .3)), j * 5, 9, [d] * 3, [.8, 1, .85])
# ---- postroj ----
def povrch(O, d, r=.7):  # nejvzdálenější průsečík paprsku s tělem
    t = np.linspace(.01, r, 240); v = body(O + d * t[:, None])[0]; k = np.where(v < 0)[0]; k = k[-1] if len(k) else 0; return O + d * t[k]
DET = 1
def pas(S, C, N, sirka, tl, m, W, zav=False, vyp=0):  # řemen: body na povrchu, normály ven
    C = np.array(C); N = np.array(N); n = len(C); C = C + N * (0 if DET > .5 else .007 if DET > .2 else .016); t = (np.roll(C, -1, 0) - np.roll(C, 1, 0)) if zav else np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; N = N - t * np.sum(N * t, 1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; b = np.cross(t, N); sirka = np.broadcast_to(sirka, n)[:, None]
    prof = [(-1, 0), (-1, .75), (-.55, 1 + vyp), (.55, 1 + vyp), (1, .75), (1, 0)] if DET > .5 else [(-1, 0), (-1, 1), (1, 1), (1, 0)]; P = np.stack([C + b * sirka * .5 * a + N * tl * h for a, h in prof], 1); Q = np.concatenate([P, P[:1]]) if zav else P; V, T = mriz(Q); Nn = normaly(V, T); cc = np.repeat(np.concatenate([C, C[:1]]) if zav else C, len(prof), 0); Nn, T = ven(V, Nn, T, cc); S.add(V, Nn, W(V) if callable(W) else W, T, m)
def smycka(O, a, b, n, od=0, do=2 * np.pi, o=.004, zav=True, hl_=0, r=.7):
    f = np.linspace(od, do, n, endpoint=not zav); C = np.array([povrch(O, a * np.cos(t) + b * np.sin(t), r) for t in f])
    for _ in range(hl_): C = .5 * C + .25 * (np.roll(C, 1, 0) + np.roll(C, -1, 0)) if zav else np.concatenate([C[:1], .5 * C[1:-1] + .25 * (C[2:] + C[:-2]), C[-1:]])
    N = grad(C); return C + N * o, N
def krouzek(S, c, ax, r, tl, m, W, n=12, k=5, el=1):
    if DET < .3: return
    if DET < .5: n, k = max(5, n // 2), 3
    ax = ax / np.linalg.norm(ax); u = np.cross(ax, A(0, 1, 0) if abs(ax[1]) < .9 else A(1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(ax, u); f = np.linspace(0, 2 * np.pi, n + 1); e = np.outer(np.cos(f), u) + np.outer(np.sin(f), v) * el; g = np.linspace(0, 2 * np.pi, k, endpoint=False); N = np.stack([e * np.cos(h) + ax * np.sin(h) for h in g], 1); P = c + e[:, None] * r + N * tl; V, T = mriz(P, True); S.add(V, N.reshape(-1, 3), W, T, m)
def postroj(S, d):  # d = podrobnost 1..0
    global DET; DET = d; n = lambda a: max(5, int(a * (.24 + .6 * d))); LE, MO, OC = 3, 4, 7; X, Y, Z = np.eye(3); W = lambda V: vahy(V); tr = kost(('trup', 1))
    C, N = smycka(A(0, 1.19, .1), X, Y, n(36), hl_=1); pas(S, C, N, .055, .009, LE, W, True)
    C, N = smycka(A(0, 1.19, .1), X, Y, n(16), .85, np.pi - .85, zav=False); pas(S, C, N, .17, .034, LE, W, vyp=.12); C, N = smycka(A(0, 1.19, .1), X, Y, n(20), .1, np.pi - .1, .02, False); pas(S, C, N, .07, .022, LE, W)
    # chomout: polstrovaný věnec na plecích a kleštiny s mosazí
    a = A(0, .6, -.3); a /= np.linalg.norm(a); f = np.linspace(0, 2 * np.pi, n(40), endpoint=False); O = A(0, 1.27, .545); ax = np.cross(X, a); ax = ax * np.sign(ax[2]); C = np.array([povrch(O, X * np.cos(t) + a * np.sin(t), .6) for t in f]); Ci = np.array([povrch(O + ax * .075, X * np.cos(t) + a * np.sin(t), .6) for t in f]) - ax * .075
    rr = np.linalg.norm(C - O, axis=1); F = np.fft.rfft(rr); F[5:] = 0; rr2 = np.fft.irfft(F, len(rr)); rr = np.maximum(rr2, rr - .012); e = np.outer(np.cos(f), X) + np.outer(np.sin(f), a); ri = np.linalg.norm(Ci - O, axis=1); F = np.fft.rfft(ri); F[5:] = 0; ri = np.minimum(np.fft.irfft(F, len(ri)), rr) - .012; tl = .034 + .012 * np.clip(-np.sin(f), -.6, 1); g = np.linspace(0, 2 * np.pi, 8 if d > .5 else 4, endpoint=False); Wc = lambda V: np.tile(kost(('trup', .75), ('krk1', .25)), (len(V), 1))
    vn = rr + tl * 1.5; pl = (vn - ri) / 2; pl = np.append(pl, pl[0]); c = O + e * ((vn + ri) / 2)[:, None] + ax * .02; ce = np.concatenate([c, c[:1]]); ee = np.concatenate([e, e[:1]]); te = np.append(tl, tl[0]); Nn = np.stack([ee * np.cos(h) + ax * np.sin(h) for h in g], 1); P = ce[:, None] + ee[:, None] * (np.cos(g)[None, :, None] * pl[:, None, None]) + ax * (np.sin(g)[None, :, None] * te[:, None, None] * 1.25); V, T = mriz(P, True); S.add(V, Nn.reshape(-1, 3), Wc(V), T, 8)
    q = (np.sin(f) > -.93); fk = np.linspace(-1.2, np.pi + 1.2, n(34)); rk = np.interp(np.mod(fk, 2 * np.pi), np.append(f, 2 * np.pi), np.append(rr + tl * 1.5, rr[0] + tl[0] * 1.5)); ek = np.outer(np.cos(fk), X) + np.outer(np.sin(fk), a); ck = O + ek * rk[:, None] + ax * .03
    for s in (0, 1): h = slice(0, len(fk) // 2) if s == 0 else slice(len(fk) - len(fk) // 2, None); D = ck[h]; E = ek[h]; tip = D[-1] if s == 0 else D[0]; w = tip + a * .11 + X * (.035 if s == 0 else -.035); D = np.concatenate([D, [w]]) if s == 0 else np.concatenate([[w], D]); E = np.concatenate([E, [E[-1]]]) if s == 0 else np.concatenate([[E[0]], E]); pas(S, D, E, .026, .015, MO, kost(('trup', .75), ('krk1', .25))); P, N, T = koule(w, .016, *((8, 5) if d > .5 else (4, 3))); S.add(P, N, kost(('trup', .75), ('krk1', .25)), T, MO)
    for s in (1, -1):
        krouzek(S, O + (X * s * .75 + a * .66) * (np.interp(.72, f, rr) + .085), A(.3 * s, 0, 1), .02, .004, MO, tr, 10, 4); krouzek(S, A(s * .085, povrch(A(s * .085, 1.2, .1), Y)[1] + .055, .1), Z, .02, .004, MO, tr, 10, 4)
        e_ = [povrch(A(0, 1.13, z), X * s) + X * s * o for z, o in ((-.16, .014), (-.09, .016), (-.02, .028), (.03, .05))]; pas(S, [*e_, A(s * .385, 1.12, .07)], [X * s] * 5, .045, .009, LE, tr); krouzek(S, A(s * .385, 1.1, .1), Z, .046, .011, LE, tr, n(12), 4, 1.15); pas(S, [A(s * .3, 1.24, .1), A(s * .345, 1.2, .1), A(s * .385, 1.155, .1)], [A(s, .7, 0)] * 3, .045, .01, LE, tr)
    # hřbetní řemen, podocasník, zadní náhon
    zz = np.linspace(.04, -.8, n(20)); C = np.array([povrch(A(0, 1.25, z), Y) for z in zz]); N = grad(C); pas(S, C + N * .004, N, .032, .008, LE, W)
    f = np.linspace(-2.12, 2.12, n(36)); O = A(0, 1.13, -.42); C = np.array([povrch(O, X * np.sin(t) - Z * np.cos(t), .75) for t in f])
    for _ in range(3): C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2])
    N = grad(C); N = N + np.stack([np.sin(f), 0 * f, -np.cos(f)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); pas(S, C + N * .012, N, .055, .01, LE, W)
    C, N = smycka(A(0, 1.15, -.5), X, Y, n(22), .02, np.pi - .02, .006, False); pas(S, C, N, .03, .008, LE, W)
    # uzda
    hw = kost(('hlava', 1)); T3 = lambda s, v, x=0: A(x, *hl(s, v)); hn, hd = A(0, *HN), A(0, *HD)
    C, N = smycka(T3(.36, -.055), X, hn, n(22), hl_=1, r=.15); pas(S, C, N, .026, .006, LE, hw, True); C, N = smycka(T3(.075, -.05), X, hn, n(12), .1, np.pi - .1, .005, False, r=.2); pas(S, C, N, .022, .006, LE, hw)
    C, N = smycka(T3(-.005, -.07), X, hn + hd * -.25, n(14), -.15, np.pi + .15, .005, False, r=.2); pas(S, C, N, .026, .007, LE, hw)
    for q in (1, -1):
        C = [povrch(T3(s, v, 0), X * q, .25) for s, v in np.array([[.0, -.05], [.06, -.055], [.12, -.06], [.2, -.065], [.28, -.07], [.36, -.075], [.42, -.08], [.465, -.085]])]; C = np.array(C); N = grad(C); N[:, 0] = q * np.maximum(np.abs(N[:, 0]), .6); pas(S, C + N * .005, N, .02, .006, LE, hw)
        c = povrch(T3(.475, -.085), X * q, .25) + X * q * .012; krouzek(S, c, X * q, .03, .0045, OC, hw, n(14), 5); krouzek(S, c - X * q * .006, X * q, .008, .006, MO, hw, 8, 4)
        k = [[.105, .035], [.105, -.05], [.205, -.055], [.225, -.01], [.2, .04]]; m = A(q * .108, *hl(.16, -.008)); V = np.array([A(q * (.099 + max(0, s - .1) * .22), *hl(s, v)) for s, v in k]); V = np.concatenate([[m], V]); V = np.concatenate([V, V + X * q * .006]); T = np.array([[0, i, i % 5 + 1] for i in range(1, 6)] + [[6, i % 5 + 7, i + 6] for i in range(1, 6)] + [t for i in range(1, 6) for t in ([i, i + 6, i % 5 + 1], [i % 5 + 1, i + 6, i % 5 + 7])]); V = V[T.ravel()]; T = np.arange(len(V)).reshape(-1, 3); N = normaly(V, T); N, T = ven(V, N, T, m + X * q * .003); S.add(V, N, hw, T, 3)  # klapka přes oko
def telo(S, V0, T0, cil):
    V, T = fast_simplification.simplify(V0.astype(np.float32), T0.astype(np.int32), target_reduction=1 - cil / len(T0), agg=3); V = V.astype(float); N = grad(V); V -= N * np.clip(body(V)[0], -.01, .01)[:, None]; n = normaly(V, T); 
    if np.sum(n * N) < 0: T = T[:, ::-1]
    W = vahy(V); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = np.concatenate([E, E[:, ::-1]]); dg = np.bincount(E[:, 0], minlength=len(V))[:, None] + 1e-9
    for _ in range(4 if cil > 5000 else 2):
        M = np.zeros_like(W); np.add.at(M, E[:, 0], W[E[:, 1]]); hl_ = W[:, [B['celist'], B['hlava']]].sum(1, keepdims=True) > .99; W = np.where(hl_, W, .5 * W + .5 * M / dg)
    S.add(V, N, W, T, 0, ao(V, N))
def uloz(S):
    P, N, W, I, U = [np.concatenate(getattr(S, k)) for k in 'PNWIU']; T = np.concatenate(S.T); o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); w /= w.sum(1, keepdims=True); q = np.floor(w * 255).astype(int); q[:, 0] += 255 - q.sum(1)
    assert len(P) < 65536; return dict(p=np.round(P / 2.4 * 32767).astype('<i2').T, nn=np.round(np.clip(N, -1, 1) * 127).astype('i1').T, b=o.astype('u1').T, w=q.astype('u1').T, i=I.astype('u1').T, u=np.round(np.clip(U, 0, 1) * 255).astype('u1').T, f=T.astype('<u2').ravel())
def podrobnost(a):
    global R; i, V0, T0 = a; R = np.random.default_rng(7); S = Sit(); telo(S, V0, T0, [8000, 2200, 600][i]); kopyta(S, [16, 10, 6][i]); oci(S, *[(12, 8), (8, 5), (6, 4)][i]); usi(S, [6, 3, 2][i]); hriva(S, [84, 36, 14][i], [6, 4, 2][i], [.021, .031, .05][i]); ocas(S, [60, 26, 10][i], [8, 5, 3][i], [.02, .03, .045][i])
    if i < 2: rousy(S, [11, 6][i])
    postroj(S, [1, .4, 0][i]); return uloz(S)
if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'kun.bin'); V0, T0 = pole(.0065); print('hrubá síť', len(T0)); M = dict(kosti=KOSTI, J=J, udidlo=[float(povrch(A(0, *hl(.475, -.085)), A(1, 0, 0), .25)[0] + .016), *hl(.49, -.112)], noz=[0, *hl(.64, -.02)], lod=[]); D = b''
    with Pool(3) as pool: U = pool.map(podrobnost, [(i, V0, T0) for i in range(3)])
    for i, u in enumerate(U):
        L = dict(n=u['p'].shape[1], t=len(u['f'])); u['p'] = np.diff(u['p'].astype(int), axis=1, prepend=0).astype('<i2'); u['f'] = np.diff(u['f'].astype(int), prepend=0).astype('<i2')
        for k, v in u.items():
            D += b'\0' * (-len(D) % 4); L[k] = len(D); D += v.tobytes()
        M['lod'].append(L); print('podrobnost', i, L['n'], 'vrcholů', L['t'] // 3, 'trojúhelníků')
    h = json.dumps(M, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); z = gzip.compress(len(h).to_bytes(4, 'little') + h + D, 9, mtime=0); open(out, 'wb').write(z); print(out, len(z))
