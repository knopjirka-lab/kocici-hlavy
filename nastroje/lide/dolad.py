"""Doladí hotové postavy: čisté límce, kravata zastrčená do kabátu, rovná lega, lištová kapsička místo bílého papírku.
   Spuštění (pip install numpy scipy): python3 nastroje/lide/dolad.py vstup.bin výstup.bin – na lide.bin i satnik.bin,
   vždy na čerstvém výstupu z exp.py / expsat.py, nikdy dvakrát na tentýž soubor. Pak node nastroje/verze.mjs."""
import sys, gzip, struct, json, numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
R = gzip.decompress(open(sys.argv[1], 'rb').read()); h = struct.unpack('<I', R[:4])[0]; M = json.loads(R[4:4 + h]); B = R[4 + h:]
assert not M.get('dolad'), 'soubor už je doladěný'; M['dolad'] = 1
buf = []; poz = 0
def pis(b):
    global poz
    b = b + b'\0' * (-len(b) % 4); r = poz; buf.append(b); poz += len(b); return r
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def komp(T, n):
    l = np.arange(n)
    while 1:
        m = l[T].min(1); k = l.copy(); np.minimum.at(k, T.ravel(), np.repeat(m, 3)); k = k[k]
        if (k == l).all(): return l
        l = k
def nacti(l):
    n = l['n']; g = lambda k, t, m: np.frombuffer(B, t, m, l[k])
    return dict(P=np.cumsum(g('p', np.int16, n * 3).reshape(3, n).astype(int), 1).T / 16000, N=g('nn', np.int8, n * 3).reshape(3, n).T / 127., a=g('a', np.uint8, n) / 255., i=g('i', np.uint8, n).astype(int), T=np.cumsum(g('f', np.int16, l['t']).astype(int)).reshape(-1, 3), b=g('b', np.uint8, n * 3).reshape(3, n).T.astype(int), w=g('w', np.uint8, n * 3).reshape(3, n).T.astype(int))
def uloz(d):
    T = d['T']; _, ix = np.unique(T.ravel(), return_index=True); po = T.ravel()[np.sort(ix)]; m = np.full(len(d['P']), -1); m[po] = np.arange(len(po)); T = m[T]; d = {k: v[po] for k, v in d.items() if k != 'T'}; n = len(po); q = np.round(d['P'] * 16000).astype(int)
    return dict(n=n, t=len(T) * 3, p=pis(np.diff(q, axis=0, prepend=np.zeros((1, 3), int)).astype('<i2').T.copy().tobytes()), nn=pis(np.round(np.clip(d['N'], -1, 1) * 127).astype('i1').T.copy().tobytes()), a=pis(np.round(np.clip(d['a'], 0, 1) * 255).astype('u1').tobytes()), i=pis(d['i'].astype('u1').tobytes()), f=pis(np.diff(T.ravel(), prepend=0).astype('<i2').tobytes()), b=pis(d['b'].astype('u1').T.copy().tobytes()), w=pis(d['w'].astype('u1').T.copy().tobytes()))
def normaly(P, T):
    N = np.zeros_like(P); f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for i in range(3): np.add.at(N, T[:, i], f)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def mriz(G, stred):
    G = np.array(G); a, b = G.shape[:2]; T = np.array([t for i in range(a - 1) for j in range(b - 1) for t in ((i * b + j, i * b + j + 1, (i + 1) * b + j), (i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j))]); P = G.reshape(-1, 3); N = normaly(P, T)
    if stred is not None and np.sum(N[T[:, 0]] * (P[T].mean(1) - stred(P[T].mean(1)))) < 0: T = T[:, ::-1]; N = -N
    return P, N, T
for t, Ty in M['typy'].items():
    k = Ty['k']; pal = Ty['pal']; krk = Ty['J']['krk']
    for li, l in enumerate(Ty['lod']):
        d = nacti(l); c = komp(d['T'], len(d['P'])); pryc = np.zeros(len(c), bool); nove = []; P = d['P'].copy(); stav = []
        K = [(np.where(c == j)[0], pal[d['i'][j]]) for j in np.unique(c)]; lat = [v for v, p in K if len(v) > 250 and p[3] in (1, 4) and P[v][:, 1].max() > krk[1] - .2 * k]; x = max(lat, key=len) if lat else None
        if x is not None and li == 0:
            Q, N = P[x], d['N'][x]; s = N[:, 2] > .15; zp = LinearNDInterpolator(Q[s][:, :2], Q[s][:, 2]); s = (N[:, 1] > .12) & (Q[:, 1] > krk[1] - .25 * k); yp = LinearNDInterpolator(Q[s][:, [0, 2]], Q[s][:, 1])
        def pridej(V, N, T, i, vz, ao=.95): w = np.zeros((len(V), 3), int); w[:, 0] = 255; b = np.zeros((len(V), 3), int); nove.append(dict(P=V, N=N, a=np.full(len(V), ao), i=np.full(len(V), i), T=T, b=b if vz is None else d['b'][vz], w=w if vz is None else d['w'][vz]))
        for v, p in K:
            A = P[v]; lo, hi = A.min(0), A.max(0); i = d['i'][v[0]]
            if p[3] == 0 and p[4] == 4 and p[0] > .6 and li == 0 and lo[1] > krk[1] - .14 * k and lo[2] < 0 and hi[2] > .04 * k and hi[1] - lo[1] < .17 * k:  # límec košile nebo halenky
                zena = t in 'DOG'; cz = krk[2] + .012 * k; a_ = np.arctan2(A[:, 0], A[:, 2] - cz); r_ = np.hypot(A[:, 0], A[:, 2] - cz); S = np.linspace(-np.pi, np.pi, 25)[:-1]; r0 = []; y0 = []
                for s in S: m = np.abs((a_ - s + np.pi) % (2 * np.pi) - np.pi) < .35; r0.append(r_[m].min() if m.any() else np.nan); y0.append(A[m][:, 1].max() if m.any() else np.nan)
                fit = lambda y: np.linalg.lstsq(np.c_[np.ones(24), np.cos(S), np.cos(2 * S)][~np.isnan(y)], np.array(y)[~np.isnan(y)], rcond=None)[0]; cr, cy = fit(r0), fit(y0); G = []; od = .05 if zena else .13; n = 34
                for a in np.linspace(od, 2 * np.pi - od, n):
                    e = np.array([1, np.cos(a), np.cos(2 * a)]); r, y = max(.045 * k, cr @ e - (.004 + .012 * np.sin(a) ** 2) * k), cy @ e - .004 * k; q = min(a, 2 * np.pi - a); f = np.exp(-((q - .3) / .27) ** 2); dr = np.array([np.sin(a), 0, np.cos(a)]); o = np.array([0, 0, cz])
                    if zena: kul = 1 - .55 * np.exp(-((q - od) / .22) ** 2); pr = [(-.002, -.03), (0, -.004), (.004, 0), (.012, -.003), (.012 + .02 * kul, -.016), (.012 + .036 * kul, -.03 - .006 * kul), (.009 + .034 * kul, -.033 - .006 * kul)]
                    else: pr = [(-.002, -.034), (0, -.006), (.002, 0), (.006, .001), (.011, -.006), (.015 + .006 * f, -.021 - .006 * f), (.018 + .014 * f, -.033 - .02 * f), (.014 + .013 * f, -.034 - .02 * f)]
                    if not zena: zd = sm(.7, 1.3, q); pr = [(u * (1 - .45 * zd), w) for u, w in pr]
                    row = []
                    for j, (u, w) in enumerate(pr):
                        V = o + dr * (r + u * k) + [0, y + w * k, 0]
                        if j > 2:
                            if zena: z = yp(V[0], V[2]); V[1] = max(V[1], float(z) + (.006 if j < len(pr) - 1 else .002) * k) if not np.isnan(z) and float(z) - V[1] < .05 * k else V[1]
                            z = zp(V[0], V[1])
                            if V[2] > 0 and not np.isnan(z) and 0 < float(z) + .005 * k - V[2] < .03 * k: V[2] = float(z) + (.005 if j < len(pr) - 1 else .002) * k
                        row.append(V)
                    G.append(row)
                G = np.array(G); pridej(*mriz(G, lambda q_: np.c_[q_[:, 0] * .0, q_[:, 1] - .01, q_[:, 2] * 0 + cz]), i, None); pryc[v] = True; stav.append('límec')
            elif p[3] == 1 and p[4] == 0 and li == 0 and x is not None and hi[0] - lo[0] < .025 * k and hi[1] - lo[1] > .25 * k:  # lega: rovný okraj po povrchu
                xs = (lo[0] + hi[0]) / 2; G = []
                for y in np.linspace(lo[1] + .01, hi[1], 26):
                    z = [float(zp(xs + o * k, y)) for o in (-.004, 0, .004)]
                    if not np.isnan(z).any(): G.append([[xs + o * k, y, z_ + e * k] for o, z_, e in zip((-.0045, 0, .0045), z, (-.001, .0035, .003))])
                if len(G) > 8: V, N, T = mriz(G, lambda q_: q_ - [0, 0, 1]); dd = np.linalg.norm(d['P'][x][:, None, :] - V[None], axis=2).argmin(0); pridej(V, N, T, i, x[dd], .9); pryc[v] = True; stav.append('lega')
            elif p[3] == 4 and p[4] == 4 and hi[1] - lo[1] > .18 * k and hi[0] - lo[0] < .1 * k and hi[2] > 0: y = (A[:, 1] - lo[1]) / k; P[v, 2] -= .036 * k * sm(.1, .0, y); P[v, 0] *= .86; stav.append('kravata')
            elif p[3] == 1 and p[4] == 0 and p[0] > 1 and li == 0 and x is not None and lo[2] < -.05 * k and lo[1] > krk[1] - .16 * k:  # límec kabátu dosedne na ramena a záda
                for j in v:
                    X, Y, Z = P[j]; r = np.hypot(X, Z - krk[2]); z = float(yp(X, Z))
                    if r > .085 * k and not np.isnan(z): q = 1 if Z > krk[2] else sm(.03 * k, .085 * k, abs(X)); P[j, 1] = Y * (1 - q) + q * (min(Y, z + .024 * k) if Y > z + .01 * k else max(Y, z + .01 * k))
                stav.append('klopový límec')
        if li == 0:  # bílý papírek v náprsní kapse -> lištová kapsa z látky kabátu
            for v, p in K:
                A = P[v]
                if p[:3] == [.93, .9, .84] and p[3] == 0 and p[4] == 0 and np.ptp(A[:, 0]) < .07 * k and A[:, 0].min() > .05 * k: 
                    pal[d['i'][v[0]]] = [.8, .8, .8, 1, 0]; stav.append('kapsička')
        d['P'] = P; T = d['T'][~pryc[d['T'][:, 0]]]
        for q in nove: T = np.concatenate([T, q['T'] + len(d['P'])]); d = {u: np.concatenate([d[u], q[u]]) if u != 'T' else d[u] for u in d}
        d['T'] = T; Ty['lod'][li] = uloz(d); print(t, li, len(d['P']), *stav)
for H in M.get('hlavy', []):
    for l in H['lod']:
        n = l['n']
        for a, b in dict(p=n * 6, nn=n * 3, a=n, i=n, f=l['t'] * 2, u=n * 4).items(): l[a] = pis(B[l[a]:l[a] + b])
h = json.dumps(M, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4); z = gzip.compress(struct.pack('<I', len(h)) + h + b''.join(buf), 9, mtime=0); open(sys.argv[2], 'wb').write(z); print(len(B), '->', poz, 'gz', len(z))
