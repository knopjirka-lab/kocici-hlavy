"""Vymodeluje psy a ptáky do hry a uloží je do data/zver.bin.
   Spuštění: pip install numpy scikit-image fast-simplification; python3 nastroje/zver/zver.py; node nastroje/verze.mjs
   Těla jsou hladké objemy složené ze svalů (stejně jako kůň v nastroje/kun), míry v metrech, x do strany, y nahoru, z dopředu.
   Každý vrchol má barvu, číslo nohy a čtyři váhy: hlava, ocas (nebo vnější křídlo), bérec, stehno."""
import numpy as np, json, gzip, os, sys
from skimage.measure import marching_cubes
import fast_simplification
A = lambda *a: np.array(a, float)
def krok(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
def cr(P, n):
    P = np.asarray(P, float); m = len(P); t = np.linspace(0, m - 1, n); i = np.minimum(t.astype(int), m - 2); a = (t - i)[:, None]; p0 = P[np.maximum(i - 1, 0)]; p1 = P[i]; p2 = P[i + 1]; p3 = P[np.minimum(i + 2, m - 1)]
    return p1 + .5 * a * (p2 - p0 + a * (2 * p0 - 5 * p1 + 4 * p2 - p3 + a * (3 * (p1 - p2) + p3 - p0)))
class T:  # trubice: [y, z, poloměr z boku, poloměr do šířky, x]; k = jak měkce přechází do zbytku
    def __init__(s, P, k=.02, f=4): P = np.array([list(p) + [0] * (5 - len(p)) for p in P], float); s.C = cr(P, (len(P) - 1) * f + 1); s.C[:, 2:4] = np.maximum(s.C[:, 2:4], .002); s.k = k
    def d(s, x, y, z):
        o = np.full(x.shape, 9.)
        for a, b in zip(s.C[:-1], s.C[1:]):
            dy, dz, dx = b[0] - a[0], b[1] - a[1], b[4] - a[4]; L = dy * dy + dz * dz + dx * dx + 1e-12; t = np.clip(((y - a[0]) * dy + (z - a[1]) * dz + (x - a[4]) * dx) / L, 0, 1); r = a[2] + t * (b[2] - a[2]); w = a[3] + t * (b[3] - a[3])
            X = (x - a[4] - t * dx) / w; V2 = (y - a[0] - t * dy) ** 2 + (z - a[1] - t * dz) ** 2; k0 = np.sqrt(X * X + V2 / (r * r)); k1 = np.sqrt((X / w) ** 2 + V2 / r ** 4) + 1e-6; np.minimum(o, np.where(k0 < .05, -np.minimum(r, w), k0 * (k0 - 1) / k1), out=o)
        return o
E1 = lambda y, z, r, w, x=0, k=.02: T([[y, z - 1e-4, r, w, x], [y, z + 1e-4, r, w, x]], k, 1)
class Zvire:
    def __init__(s, casti): s.c = casti  # {jméno: [T, …]}
    def d(s, P):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; D = np.full(len(P), 9.); g = {}
        for n, L in s.c.items():
            e = np.full(len(P), 9.)
            for t in L: v = t.d(x, y, z); e = smin(e, v, t.k); D = smin(D, v, t.k)
            g[n] = e
        return D, g
    def sit(s, h, n):
        C = np.concatenate([t.C for L in s.c.values() for t in L]); m = C[:, 2].max() * 0 + h * 3; r = np.maximum(C[:, 2], C[:, 3]); lo = A(0, (C[:, 0] - r).min() - m, (C[:, 1] - r).min() - m); hi = A((C[:, 4] + C[:, 3]).max() + m, (C[:, 0] + r).max() + m, (C[:, 1] + r).max() + m)
        ax = [np.arange(lo[i], hi[i], h) for i in range(3)]; G = np.stack([a.ravel() for a in np.meshgrid(*ax, indexing='ij')], 1); D = s.d(G)[0].reshape([len(a) for a in ax]); F = np.concatenate([D[:0:-1], D]); V, Q, _, _ = marching_cubes(F, 0, spacing=(h, h, h)); V = V + A(-(len(ax[0]) - 1) * h, lo[1], lo[2])
        V, Q = fast_simplification.simplify(V.astype(np.float32), Q.astype(np.int32), target_reduction=max(0, 1 - n / len(Q)), agg=3); V = V.astype(float); N = s.grad(V); V -= N * np.clip(s.d(V)[0], -.004, .004)[:, None]; f = np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 2]] - V[Q[:, 0]])
        if np.sum(f * N[Q[:, 0]]) < 0: Q = Q[:, ::-1]
        return V, N, Q
    def grad(s, P, h=.0015): G = np.stack([s.d(P + h * e)[0] - s.d(P - h * e)[0] for e in np.eye(3)], 1); return G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
class Sit:
    def __init__(s): s.P, s.N, s.C, s.W, s.L, s.T, s.n = [], [], [], [], [], [], 0
    def add(s, P, N, T_, C, W=None, L=None): n = len(P); s.P.append(P); s.N.append(N); s.C.append(np.broadcast_to(C, (n, 3)).astype(float)); s.W.append(np.zeros((n, 4)) + (0 if W is None else W)); s.L.append(np.zeros(n) + (0 if L is None else L)); s.T.append(np.asarray(T_) + s.n); s.n += n
def koule(c, r, a=8, b=6):
    r = np.broadcast_to(r, 3); t = np.linspace(0, np.pi, b); f = np.linspace(0, 2 * np.pi, a, endpoint=False); N = np.stack([np.outer(np.sin(t), np.cos(f)), np.outer(np.cos(t), np.ones(a)), np.outer(np.sin(t), np.sin(f))], -1).reshape(-1, 3); Q = [q for i in range(b - 1) for j in range(a) for q in ((i * a + j, i * a + (j + 1) % a, (i + 1) * a + j), (i * a + (j + 1) % a, (i + 1) * a + (j + 1) % a, (i + 1) * a + j))]; return N * r + c, N, Q
def dvoj(V, N, Q):  # obě strany plochého listu
    return np.concatenate([V, V]), np.concatenate([N, -N]), np.concatenate([Q, np.asarray(Q)[:, ::-1] + len(V)])
# ============ PSI ============
def pes(q):
    wh, cd, cw, zf, zr = q['wh'], q['cd'], q['cw'], q['zf'], q['zr']; kr = wh - .42 * cd; S = Sit(); tu = q.get('tuck', .72); g = wh - cd; nh = q['nos']; H = q['hlava']; hy, hz = H; kk = wh * .1
    tr = [T([[kr - cd * .06, zf + cd * .42, cd * .22, cw * .5], [kr - cd * .02, zf + cd * .2, cd * .44, cw * .85], [kr - cd * .04, zf - cd * .25, cd * .5, cw], [kr + cd * .0, zf - .5 * (zf - zr), cd * .47, cw * .98], [kr + cd * .1, zr + .22 * (zf - zr), cd * .5 * tu, cw * .84], [kr + cd * .1, zr + .0 * cd, cd * .42, cw * .82], [kr + cd * .08, zr - cd * .22, cd * .22, cw * .5]], kk)]
    n0 = A(wh - cd * .28, zf + cd * .1); krk = [T([[n0[0], n0[1], cd * .38, cw * .62], [(n0[0] + hy) / 2 + .01 * wh, (n0[1] + hz) / 2 - .05 * wh + q.get('krkz', 0), q['krk'] * 1.12, q['krk']], [hy - .1 * nh, hz - .12 * nh, q['krk'] * .92, q['krk'] * .86]], kk)]
    r = q['leb']; sk = q.get('sklon', .25); mu = q['cum']; e = A(-np.sin(sk), np.cos(sk)); f = lambda s, v: [hy + e[0] * s + np.cos(sk) * v, hz + e[1] * s + np.sin(sk) * v]
    hl = [T([[*f(-.15 * r, 0), r * .95, r * .92], [*f(.55 * r, -.08 * r), r * .74, r * .8]], kk * .6), T([[*f(.5 * r, -.3 * r), mu * 1.25, mu * 1.15], [*f(r * .5 + nh * .5, -.36 * r), mu * 1.02, mu * .92], [*f(r * .5 + nh * .92, -.36 * r), mu * .82, mu * .8]], kk * .5), T([[*f(.4 * r, -.62 * r), mu * .6, mu * .8], [*f(r * .5 + nh * .8, -.36 * r - mu * .85), mu * .42, mu * .6]], kk * .3)]
    if q.get('vous'): hl += [T([[*f(r * .5 + nh * .35, -.36 * r - mu * .7), mu * .8, mu * 1.2], [*f(r * .5 + nh * .85, -.36 * r - mu * .8), mu * .9, mu * 1.05]], .01), E1(*f(r * .78, r * .62), r * .2, r * .28, r * .36, .012)]
    us = []; u = q['usi']
    if u == 'vis': us = [T([[*f(-.25 * r, .55 * r), r * .2, r * .12, r * .72], [*f(-.22 * r, .1 * r), r * .42, r * .1, r * 1.0], [*f(-.1 * r, -.75 * r), r * .46, r * .09, r * 1.04], [*f(0, -1.25 * r), r * .24, r * .07, r * .98]], .008)]
    elif u == 'stoj': h = q['uch']; us = [T([[*f(-.25 * r, .5 * r), r * .3, r * .42, r * .5], [*f(-.3 * r, .5 * r + h * .45), r * .18, r * .4, r * .68], [*f(-.22 * r, .5 * r + h), r * .07, r * .08, r * .76]], .008)]
    else: us = [T([[*f(-.15 * r, .75 * r), r * .24, r * .28, r * .5], [*f(-.0 * r, 1.08 * r), r * .15, r * .34, r * .72], [*f(.42 * r, .72 * r), r * .12, r * .24, r * .82], [*f(.66 * r, .42 * r), r * .07, r * .08, r * .8]], .008)]
    lw = q['noha']; x = cw * .62; fy = g
    pp = [T([[kr + cd * .12, zf + cd * .12, cd * .3, cw * .34, x * .82], [g + cd * .1, zf + cd * .0, lw * 1.9, lw * 1.35, x], [g * .62, zf + cd * .02, lw * 1.15, lw, x], [g * .3, zf + cd * .04, lw * .98, lw * .95, x], [g * .14, zf + cd * .05, lw * .9, lw * .95, x], [lw * .85, zf + cd * .09, lw * 1.0, lw * 1.25, x], [lw * .7, zf + cd * .09 + lw * 1.5, lw * .72, lw * 1.2, x]], kk * .55)]
    hz0 = zr - cd * .02; pz = [T([[kr + cd * .1, hz0, cd * .36, cw * .4, x * .8], [g + cd * .12, hz0 + cd * .2, lw * 2.6, lw * 1.7, x], [g * .72, hz0 + cd * .1, lw * 1.6, lw * 1.2, x], [g * .42, hz0 - cd * .2, lw * 1.0, lw * .9, x], [g * .2, hz0 - cd * .18, lw * .85, lw * .85, x], [lw * .85, hz0 - cd * .12, lw * .95, lw * 1.2, x], [lw * .7, hz0 - cd * .12 + lw * 1.5, lw * .7, lw * 1.15, x]], kk * .55)]
    oc = [T([[kr + cd * .24 + p[0], zr - cd * .22 + p[1], p[2], p[2]] for p in q['ocas']], .012)]
    Z = Zvire(dict(trup=tr, krk=krk, hlava=hl, usi=us, pp=pp, pz=pz, ocas=oc)); V, N, Q = Z.sit(q['h'], q.get('n', 1700)); D, G = Z.d(V); W = np.zeros((len(V), 4))
    s_ = wh * .05; bok = np.minimum(G['trup'], G['krk']); lp, lz = (krok(-s_, s_, bok - G[k]) for k in ('pp', 'pz')); pred = V[:, 2] > (zf + zr) / 2; l = np.where(pred, lp, lz) * krok(kr + cd * .1, g - cd * .05, V[:, 1]); W[:, 3] = l; kn = np.where(pred, g * .34, g * .45); W[:, 2] = l * krok(kn + lw * 1.3, kn - lw * 1.3, V[:, 1]); L = np.where(l > .02, np.where(pred, 1, 3) + (V[:, 0] < 0), 0)
    t = (V[:, 1:] - n0) @ (A(hy, hz) - n0) / np.sum((A(hy, hz) - n0) ** 2); W[:, 0] = krok(.05, .95, t) * krok(.0, cd * .3, V[:, 2] - zf + cd * .1); ot = np.hypot(V[:, 1] - kr - cd * .24, V[:, 2] - zr + cd * .22); W[:, 1] = np.where((G['ocas'] < np.minimum(G['trup'], G['pz']) + .004) & (V[:, 2] < zr - cd * .05), np.clip(ot / (wh * .4), 0, 1), 0)
    c = q['barva'](V, N, G, dict(wh=wh, g=g, zf=zf, zr=zr, hy=hy, hz=hz, r=r, f=f, nh=nh, mu=mu, cd=cd)); ao = .62 + .38 * krok(-.9, .1, N[:, 1]) ; ao *= 1 - .3 * krok(.0, 1, W[:, 3]) * krok(x, 0, np.abs(V[:, 0])); S.add(V, N, Q, c * ao[:, None], W, L); hw = [1, 0, 0, 0]
    def pov(o, d):  # bod na povrchu ve směru d
        t = np.linspace(0, wh, 400); v = Z.d(o + d * t[:, None])[0]; k = np.where(v < 0)[0]; return o + d * t[k[-1]] if len(k) else o
    for m in (1, -1):
        ey = f(.62 * r, .16 * r); p = pov(A(0, *ey), A(m * .86, .18, .48) / np.linalg.norm([.86, .18, .48])); S.add(*koule(p - A(m * .8, .1, .5) * r * .1, r * .15, 8, 6), rgb('#120c08'), hw); S.add(*koule(p + A(m * .3, .5, .35) * r * .07, r * .035, 5, 4), rgb('#d8d4cc'), hw)
    p = A(0, *f(r * .5 + nh * .98 + mu * .5, -.36 * r + mu * .3)); S.add(*koule(p, A(mu * .5, mu * .38, mu * .42), 9, 6), rgb('#14100e'), hw)
    nn = A(hy, hz) - n0; nn /= np.linalg.norm(nn); o = A(0, *(n0 + (A(hy, hz) - n0) * .56)); u = A(0, -nn[1], nn[0]); a = np.linspace(0, 2 * np.pi, 15)[:-1]; R1 = [pov(o, A(1, 0, 0) * np.cos(t) + u * np.sin(t)) for t in a]; P, Nn = [], []; sb = q['krk'] * .16
    for p, t in zip(R1, a):
        d = A(1, 0, 0) * np.cos(t) + u * np.sin(t)
        for s, w in ((-1, .0), (-1, sb * .5), (1, sb * .5), (1, .0)): P.append(p + d * w + A(0, *nn) * s * sb); Nn.append(d if w else A(0, *nn) * s)
    Q2 = [q_ for i in range(14) for j in range(3) for q_ in ((i * 4 + j, ((i + 1) % 14) * 4 + j, i * 4 + j + 1), (i * 4 + j + 1, ((i + 1) % 14) * 4 + j, ((i + 1) % 14) * 4 + j + 1))]; P, Nn = np.array(P), np.array(Nn); S.add(*dvoj(P, Nn, Q2), rgb('#5a1a14'), [.55, 0, 0, 0]); top = o - u * (np.linalg.norm(R1[10] - o)) * 0 + (R1[np.argmax([p[1] for p in R1])] - o) * 1.05
    return S, dict(kyc=[[kr, zf + cd * .05], [kr, hz0]], kol=[[g * .34, zf + cd * .03], [g * .45, hz0 - cd * .15]], krk=list(n0), ocas=[kr + cd * .24, zr - cd * .22], oboj=[float(v) for v in top], dl=(zf - zr), vys=wh)
sm = lambda a, b, t: a * (1 - t)[:, None] + b * t[:, None]
def sum_(P, f, s=0): return .5 + .5 * np.sin(P[:, 0] * f + s) * np.sin(P[:, 1] * f * 1.1 + 2 + s) * np.cos(P[:, 2] * f * .9 + 1 + s)
def b_jezevcik(V, N, G, q):  # černý s pálením
    c = np.tile(rgb('#33241c'), (len(V), 1)); pal = rgb('#9a5a2a'); y = V[:, 1]; c = sm(c, pal, krok(q['g'] * .95, q['g'] * .55, y)); s = V[:, 2] - q['hz']; c = sm(c, pal, krok(q['r'] * .4, q['r'] * .9, s) * krok(q['hy'] + q['r'] * .15, q['hy'] - q['r'] * .25, y)); c = sm(c, pal, krok(.008, 0, np.abs(np.hypot(np.abs(V[:, 0]) - q['cd'] * .24, y - q['g'] - q['cd'] * .45) - .0) - .018) * krok(q['zf'] + q['cd'] * .2, q['zf'] + q['cd'] * .35, V[:, 2])); return c
def b_fox(V, N, G, q):  # bílý s čepcem a fleky
    c = np.tile(rgb('#ded6c6'), (len(V), 1)); cer = rgb('#2e2622'); hn = rgb('#96602f'); y, z = V[:, 1], V[:, 2]; n = sum_(V, 26) * .04; fl = krok(.01, -.01, np.hypot((z - (q['zr'] + q['zf'] * .9) * .5 - .0) * .8, (y - q['wh']) * .95) - .1 + n); c = sm(c, cer, fl); fl = krok(.01, -.01, np.hypot(z - q['zr'] + q['cd'] * .2, y - q['wh'] + .01) - .055 + n); c = sm(c, cer, fl); s = z - q['hz']
    h = (G['hlava'] < .012) | (G['usi'] < .006); c = sm(c, hn, h * krok(q['r'] * .95, q['r'] * .7, s + n) * krok(.0, .008, np.abs(V[:, 0]) - .005) * krok(q['hy'] - q['r'] * 1.0, q['hy'] - q['r'] * .7, y)); return sm(c, cer, (G['usi'] < .002) * .75)
def b_vlcak(V, N, G, q):
    c = np.tile(rgb('#94683c'), (len(V), 1)); cer = rgb('#2a221d'); sv = rgb('#b08c60'); y, z = V[:, 1], V[:, 2]; n = (sum_(V, 30) - .5) * .05; c = sm(c, sv, krok(q['g'] * 1.1, q['g'] * .8, y)); c = sm(c, cer, krok(q['wh'] - q['cd'] * .55, q['wh'] - q['cd'] * .3, y + n) * krok(q['hz'] - q['r'] * .5, q['hz'] - q['r'] * 1.8, z)); s = z - q['hz']; c = sm(c, cer, krok(q['r'] * 1.0, q['r'] * 1.6, s) * .95); c = sm(c, cer, (G['usi'] < .004) * .6); return sm(c, cer, (G['ocas'] < .004) * krok(q['g'] * .9, q['g'] * .55, y) * .8)
def b_ratlik(V, N, G, q):
    c = b_jezevcik(V, N, G, q); return c
PSI = dict(
    jezevcik=dict(wh=.25, cd=.16, cw=.068, zf=.17, zr=-.2, hlava=(.335, .31), krk=.046, nos=.085, leb=.047, cum=.021, sklon=.3, usi='vis', noha=.0155, tuck=.86, h=.0058, ocas=[(0, 0, .018), (.01, -.06, .014), (.025, -.13, .009), (.05, -.2, .004)], barva=b_jezevcik),
    foxterier=dict(wh=.39, cd=.185, cw=.076, zf=.12, zr=-.16, hlava=(.52, .255), krk=.05, nos=.1, leb=.052, cum=.027, sklon=.15, usi='klop', vous=1, noha=.0185, h=.0072, ocas=[(0, .01, .022), (.06, -.015, .019), (.12, -.02, .012), (.145, -.015, .006)], barva=b_fox),
    vlcak=dict(wh=.63, cd=.285, cw=.105, zf=.22, zr=-.27, hlava=(.79, .46), krk=.085, krkz=-.01, nos=.15, leb=.082, cum=.037, sklon=.22, usi='stoj', uch=.1, noha=.026, h=.0115, ocas=[(0, 0, .035), (-.08, -.07, .04), (-.2, -.11, .042), (-.3, -.13, .034), (-.36, -.16, .012)], barva=b_vlcak),
    ratlik=dict(wh=.22, cd=.095, cw=.04, zf=.065, zr=-.085, hlava=(.3, .125), krk=.022, nos=.042, leb=.032, cum=.0125, sklon=.2, usi='stoj', uch=.055, noha=.0085, h=.0038, n=1300, ocas=[(0, 0, .01), (.03, -.03, .008), (.08, -.05, .006), (.12, -.045, .003)], barva=b_ratlik))
# ============ PTÁCI ============
def oko(S, p, r, c='#14100e', duh=None):
    for m in (1, -1):
        q = A(m * p[0], p[1], p[2])
        if duh: S.add(*koule(q - A(m * r * .25, 0, 0), r * 1.25, 7, 5), rgb(duh), [1, 0, 0, 0])
        S.add(*koule(q + A(m * r * .25, 0, 0), r, 6, 5), rgb(c), [1, 0, 0, 0])
def plocha(R):  # list z řad bodů, s normálami
    R = np.array(R, float); a, b = R.shape[:2]; V = R.reshape(-1, 3); Q = np.array([q for i in range(a - 1) for j in range(b - 1) for q in ((i * b + j, i * b + j + 1, (i + 1) * b + j), (i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j))]); N = np.zeros_like(V); f = np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 2]] - V[Q[:, 0]])
    for i in range(3): np.add.at(N, Q[:, i], f)
    return V, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9), Q
def holub(let=False):
    S = Sit(); tr = [T([[.108, -.1, .016, .03], [.125, -.06, .042, .044], [.142, -.005, .059, .056], [.16, .045, .058, .053], [.19, .075, .042, .038], [.222, .088, .0265, .025], [.25, .094, .0215, .0205]], .02), E1(.262, .099, .0225, .0205, 0, .012)]; oc = [T([[.108, -.1, .01, .03], [.088, -.16, .0055, .034], [.074, -.2, .003, .037 if not let else .06]], .012)]
    kr = [] if let else [T([[.172, .05, .022, .008, .046], [.158, .0, .042, .013, .055], [.138, -.055, .037, .0125, .05], [.112, -.12, .02, .009, .032], [.092, -.172, .007, .005, .016]], .006)]
    nh = [] if let else [T([[.09, .012, .018, .013, .02], [.06, .008, .0075, .007, .022], [.03, .002, .0042, .0042, .023], [.008, .0, .0042, .0042, .023]], .01)] + [T([[.006, .0, .0042, .0042, .023], [.004, dz, .003, .003, .023 + dx]], .003) for dx, dz in ((0, .03), (.014, .024), (-.013, .024), (0, -.018))]
    Z = Zvire({k: v for k, v in dict(trup=tr, ocas=oc, kridlo=kr, noha=nh).items() if v}); V, N, Q = Z.sit(.0033, 1100 if not let else 620); D, G = Z.d(V); G.setdefault('kridlo', np.full(len(V), 9.)); G.setdefault('noha', np.full(len(V), 9.)); y, z = V[:, 1], V[:, 2]
    c = np.tile(rgb('#8b929c'), (len(V), 1)); c = sm(c, rgb('#46505c'), krok(.2, .235, y)); ir = krok(.178, .2, y) * krok(.235, .215, y) * krok(.02, .05, z); c = sm(c, np.where((N[:, 1] > -.1)[:, None], rgb('#3f7260'), rgb('#6e4a74')), ir * .6); c = sm(c, rgb('#d8dade'), krok(-.06, -.09, z) * krok(.1, .12, y) * (G['trup'] < .004) * .7)
    w = G['kridlo'] < .0025; c = np.where(w[:, None], rgb('#aab0b8'), c); pr = -z + (y - .14) * -.5; b = np.maximum(krok(.006, .003, np.abs(pr - .052)), krok(.006, .003, np.abs(pr - .082))); c = sm(c, rgb('#2a2c32'), w * b * .95); c = sm(c, rgb('#3a3d45'), w * krok(-.115, -.135, z)); c = sm(c, rgb('#23252b'), (G['ocas'] < .004) * krok(-.17, -.182, z)); c = np.where(((G['noha'] < .002) & (y < .055))[:, None], rgb('#b04c44'), c)
    W = np.zeros((len(V), 4)); W[:, 0] = krok(.17, .225, y) * krok(.03, .07, z); ln = (G['noha'] < .004) * krok(.08, .05, y); W[:, 3] = ln; L = np.where(ln > .02, 1 + (V[:, 0] < 0), 0); S.add(V, N, Q, c * (.68 + .32 * krok(-.9, .0, N[:, 1]))[:, None], W, L); oko(S, (.0185, .266, .106), .0042, duh='#c8642a')
    B = Zvire(dict(z=[T([[.256, .116, .0065, .006], [.252, .13, .0042, .004], [.246, .141, .002, .002]], .01)])); V, N, Q = B.sit(.0016, 90); S.add(V, N, Q, sm(np.tile(rgb('#3a3634'), (len(V), 1)), rgb('#e0dcd4'), krok(.254, .26, V[:, 1]) * krok(.126, .12, V[:, 2])), [1, 0, 0, 0]); return S, dict(krk=[.185, .065], kyc=[[.07, .01]] * 2)
def kridlo(R=.3, h='#9aa1ab', p='#3a3d45', pas=True):  # levé křídlo rozpřažené do strany, pravé se zrcadlí
    S = Sit(); n = 22; U = np.linspace(0, 1, n); P = []
    for i, u in enumerate(U):
        x = R * u; pr = .055 - .03 * (1 - u) ** 2 - .085 * max(0, u - .45) ** 1.5; zd = -.085 + .012 * np.sin(u * 3) - .05 * max(0, u - .35) ** 1.3; zu = zd + (.02 * (i % 2) if u > .45 else .006 * (i % 2)); zu = max(zu, 0) if 0 else zu
        if u > .9: zu = min(zu, pr - .02)
        P.append([[x, .008 * np.sin(v * np.pi) + .01 * np.sin(u * 3) * (1 - v) + .012 * u, pr + (zu - pr) * v] for v in (0, .25, .5, .8, 1)])
    V, N, Q = plocha(P)
    if N[:, 1].mean() < 0: Q = Q[:, ::-1]; N = -N
    u = V[:, 0] / R; c = sm(np.tile(rgb(h), (len(V), 1)), rgb(p), krok(.5, .75, u + (.03 - V[:, 2]) * 1.5)); c = sm(c, rgb('#2a2c32'), krok(.012, .006, np.abs(V[:, 2] + .045)) * krok(.5, .4, u) * .9) if pas else c; V, N, Q = dvoj(V, N, Q); c = np.concatenate([c, c * .6 + 75]); W = np.zeros((len(V), 4)); W[:, 1] = np.tile(krok(.35, .6, u), 2); S.add(V, N, Q, c, W); return S, dict(ohyb=R * .45)
def labut():
    S = Sit(); tr = [T([[.2, -.62, .03, .045], [.15, -.5, .1, .12], [.12, -.3, .185, .2], [.105, -.02, .205, .225], [.13, .2, .18, .18], [.19, .31, .1, .1]], .07), T([[.17, .28, .1, .095], [.26, .365, .062, .058], [.39, .385, .046, .043], [.52, .345, .0385, .037], [.64, .315, .035, .034], [.74, .34, .035, .034], [.785, .39, .038, .036], [.775, .44, .034, .032]], .05)]
    kr = [T([[.19, .2, .085, .05, .12], [.25, .02, .135, .06, .17], [.29, -.2, .125, .055, .15], [.31, -.42, .07, .035, .09], [.325, -.56, .02, .014, .05]], .02)]; Z = Zvire(dict(trup=tr, kridlo=kr)); V, N, Q = Z.sit(.0125, 1500); D, G = Z.d(V); y, z = V[:, 1], V[:, 2]
    c = np.tile(rgb('#eeeae0'), (len(V), 1)); c = sm(c, rgb('#d8d0bc'), krok(.3, .7, y) * krok(.25, .3, z) * .45); w = G['kridlo'] < .004; r = .5 + .5 * np.sin((z * .9 - y * .5) * 75); c = sm(c, rgb('#cfcabd'), w * krok(.75, 1, r) * .55); c *= (.66 + .34 * krok(-.5, .5, N[:, 1]))[:, None]; W = np.zeros((len(V), 4)); W[:, 0] = krok(.2, .72, y) * krok(.24, .3, z); S.add(V, N, Q, c, W)
    B = Zvire(dict(z=[T([[.776, .455, .027, .024], [.762, .5, .018, .02], [.745, .548, .0115, .018], [.737, .57, .006, .012]], .01), E1(.793, .482, .015, .013, 0, .012)])); V, N, Q = B.sit(.004, 220); c = np.tile(rgb('#d8702a'), (len(V), 1)); c = sm(c, rgb('#1a1614'), np.maximum(krok(.485, .472, V[:, 2] - (.776 - V[:, 1]) * .2), np.maximum(krok(.778, .785, V[:, 1]), krok(.562, .568, V[:, 2])))); S.add(V, N, Q, c, [1, 0, 0, 0]); oko(S, (.031, .79, .452), .0075); return S, dict(krk=[.24, .33])
def kachna(kacer=True):
    S = Sit(); tr = [T([[.1, -.24, .012, .03], [.075, -.17, .045, .055], [.055, -.05, .082, .09], [.055, .06, .085, .088], [.085, .13, .055, .055], [.14, .145, .034, .032], [.19, .15, .031, .029]], .03), E1(.205, .158, .036, .032, 0, .02)]; kr = [T([[.1, .08, .045, .018, .058], [.1, -.02, .055, .02, .072], [.11, -.13, .03, .015, .05], [.115, -.2, .008, .006, .025]], .01)]
    Z = Zvire(dict(trup=tr, kridlo=kr)); V, N, Q = Z.sit(.0055, 800); D, G = Z.d(V); y, z = V[:, 1], V[:, 2]; w = G['kridlo'] < .003; n = sum_(V, 120)
    if kacer: c = np.tile(rgb('#b4afa6'), (len(V), 1)); c = np.where(w[:, None], rgb('#8d857a'), c); c = sm(c, rgb('#5c3424'), krok(.06, .09, z) * krok(.135, .12, y)); c = sm(c, rgb('#1f4a38'), krok(.137, .142, y) * krok(.08, .1, z)); c = sm(c, rgb('#e6e2d8'), krok(.006, .003, np.abs(y - .134)) * krok(.08, .1, z)); c = sm(c, rgb('#22201f'), krok(-.13, -.16, z) * (1 - w)); c = sm(c, rgb('#dcd8d0'), krok(-.2, -.215, z))
    else: c = sm(np.tile(rgb('#8a6a48'), (len(V), 1)), rgb('#54402c'), krok(.5, .62, n) * .9); c = sm(c, rgb('#5a4630'), krok(.21, .225, y))
    sp = w * krok(.03, .022, np.abs(z + .1)) * krok(.02, .012, np.abs(y - .1)); c = sm(c, rgb('#3a4f9a'), sp); W = np.zeros((len(V), 4)); W[:, 0] = krok(.1, .18, y) * krok(.08, .11, z); S.add(V, N, Q, c * (.66 + .34 * krok(-.5, .4, N[:, 1]))[:, None], W)
    B = Zvire(dict(z=[T([[.2, .185, .013, .014], [.192, .215, .007, .014], [.19, .24, .0045, .0145]], .008)])); V, N, Q = B.sit(.003, 110); S.add(V, N, Q, rgb('#b8a83e' if kacer else '#a8703a'), [1, 0, 0, 0]); oko(S, (.03, .215, .172), .0048); return S, dict(krk=[.11, .13])
def racek():  # racek chechtavý v letu, hlava v zimě bílá, v létě hnědá
    S = Sit(); tr = [T([[.0, -.19, .004, .03], [.0, -.12, .02, .028], [.0, -.03, .042, .043], [.004, .06, .04, .038], [.014, .11, .027, .025], [.018, .135, .026, .024]], .02)]; Z = Zvire(dict(trup=tr)); V, N, Q = Z.sit(.0042, 420); c = np.tile(rgb('#eceae4'), (len(V), 1)); c = sm(c, rgb('#b4bac0'), krok(.2, .6, N[:, 1]) * krok(.08, .05, V[:, 2]) * krok(-.13, -.1, V[:, 2])); S.add(V, N, Q, c * (.7 + .3 * krok(-.8, .2, N[:, 1]))[:, None]); oko(S, (.0215, .024, .145), .004)
    B = Zvire(dict(z=[T([[.014, .155, .007, .006], [.01, .18, .004, .004], [.006, .195, .002, .002]], .01)])); V, N, Q = B.sit(.002, 70); S.add(V, N, Q, rgb('#8c2a22'), [1, 0, 0, 0]); return S, {}
def uloz(out):
    M, D = {}, b''; M['s'] = {}
    K = {k: lambda q=q: pes(q) for k, q in PSI.items()}; K.update(holub=holub, holubL=lambda: holub(True), kridlo=kridlo, labut=labut, kacer=kachna, kachna=lambda: kachna(False), racek=racek, kridloR=lambda: kridlo(.46, '#b9bfc5', '#24262a', False))
    for k, f in K.items():
        S, m = f(); P, N, C, W, L = [np.concatenate(getattr(S, x)) for x in 'PNCWL']; Q = np.concatenate(S.T); _, ix = np.unique(Q.ravel(), return_index=True); po = Q.ravel()[np.sort(ix)]; inv = np.full(len(P), -1); inv[po] = np.arange(len(po)); Q = inv[Q]; P, N, C, W, L = P[po], N[po], C[po], W[po], L[po]
        m = {a: np.round(b, 4).tolist() for a, b in m.items()}; m['n'], m['t'] = len(P), len(Q) * 3; m['r'] = r = float(np.abs(P).max())
        for a, b in dict(p=np.diff(np.round(P / r * 32767).astype(int), axis=0, prepend=np.zeros((1, 3), int)).astype('<i2').T, nn=np.round(N * 127).astype('i1').T, c=np.clip(np.round(C), 0, 255).astype('u1').T, w=np.round(np.clip(W, 0, 1) * 255).astype('u1').T, l=L.astype('u1'), f=np.diff(Q.ravel(), prepend=0).astype('<i2')).items(): D += b'\0' * (-len(D) % 4); m[a] = len(D); D += np.ascontiguousarray(b).tobytes()
        M['s'][k] = m; print(k, len(P), len(Q), 'výška', P[:, 1].max().round(3), 'délka', np.ptp(P[:, 2]).round(3))
    h = json.dumps(M, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); z = gzip.compress(len(h).to_bytes(4, 'little') + h + D, 9, mtime=0); open(out, 'wb').write(z); print(out, len(z))
if __name__ == '__main__': uloz(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'zver.bin'))
