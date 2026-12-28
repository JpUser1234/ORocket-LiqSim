"""Malla 3D de cubos de distinto tamaño: finos en los conductos angostos, gruesos en la pluma (la numeración, en combustion/arbol.py).

De dónde sale el lado de cada celda
    1. Desde la pared se tira un rayo hacia el gas hasta la pared de enfrente: ese es el ancho w del paso. Para que quepan n
       celdas a través, el lado tiene que ser w/n. (Se mide con rayos y no con la distancia a la pared más cercana porque en una
       esquina esa distancia es cero, y se refinaría cada esquina sin necesidad.)
    2. Al alejarse, el lado crece poco a poco: h(x) = mín sobre la pared de [ w/n + g·|x − x_pared| ]. Con g = 0.25, para pasar
       de h a 2h hay que alejarse h/g = 4h: caben unas 4 celdas de cada tamaño antes de cambiar.
    3. En el motor no pasa de h; en la pluma puede llegar a h·2^gruesos, creciendo desde la boca.

Holguras
    Un hueco con menos de 2 celdas a través no se puede calcular: se cierra (cuenta como metal) y se avisa. Suele ser lo correcto:
    la holgura entre dos piezas ensambladas lleva un sello que el CAD no trae, y dejarla abierta crearía un desvío de gas que en el
    motor no existe.
"""
import json
import math
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RAIZ), str(RAIZ / "combustion")]
import arbol as A  # noqa: E402
import entradas as E  # noqa: E402
from programa import cortes as CO, garganta as GA  # noqa: E402
from programa.mallador import asignacion, contornos, huella_gas  # noqa: E402
from programa.idioma import T as tr  # noqa: E402
from programa.trabajos import progreso  # noqa: E402

LIMITE = 40e6                  # celdas de gas: más no caben ni en la GPU más grande que se usa


def trocear(P, lim):
    """Parte los triángulos por su lado más largo hasta que ninguno mida más que su límite. Devuelve pedazos y de cuál triángulo son.
    Una tira larga y delgada (así vienen los cilindros) solo se parte a lo largo."""
    Q, de = P.astype(float), np.arange(len(P))
    lim = np.broadcast_to(lim, (len(P),))
    fuera, fde = [], []
    while len(Q):
        lado = np.stack([np.linalg.norm(Q[:, i] - Q[:, (i + 1) % 3], axis=1) for i in range(3)], 1)
        k = lado.argmax(1)
        largo = lado[np.arange(len(Q)), k] > lim[de]
        fuera.append(Q[~largo]); fde.append(de[~largo])
        Q, de, k = Q[largo], de[largo], k[largo]
        i = np.arange(len(Q))
        a, b, c = Q[i, k], Q[i, (k + 1) % 3], Q[i, (k + 2) % 3]
        m = 0.5 * (a + b)
        Q, de = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)]), np.concatenate([de, de])
    return np.concatenate(fuera), np.concatenate(fde)


def anchos(P, cara, n_max=3500):
    """Ancho del gas frente a la pared, en puntos repartidos por cada cara. Devuelve los puntos, su cara, su ancho y de qué lado está el gas
    (+1 si está hacia donde apunta la normal del triángulo).
    De qué lado está el gas se sabe contando: un rayo que sale de dentro de una superficie cerrada la cruza un número impar de veces."""
    import jax
    import jax.numpy as jnp
    nv = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(nv, axis=1)
    rng = np.random.default_rng(0)
    ks = np.unique(cara)
    idx = []
    for k in ks:
        t = np.flatnonzero((cara == k) & (a > 0))
        if len(t):
            idx.append(rng.choice(t, int(np.clip(a[t].sum() / a.sum() * n_max, 24, 150)), p=a[t] / a[t].sum()))
    idx = np.concatenate(idx)
    u = rng.random((len(idx), 2))
    f = u.sum(1) > 1
    u[f] = 1 - u[f]
    O = P[idx, 0] + u[:, :1] * (P[idx, 1] - P[idx, 0]) + u[:, 1:] * (P[idx, 2] - P[idx, 0])
    d = nv[idx] / a[idx, None]
    f_ = lambda q: jnp.asarray(q, jnp.float32)
    v0, e1, e2 = f_(P[:, 0]), f_(P[:, 1] - P[:, 0]), f_(P[:, 2] - P[:, 0])
    eps = 1e-5 * float(np.ptp(P.reshape(-1, 3), axis=0).max())

    @jax.jit
    @jax.vmap
    def rayo(o, d):
        h = jnp.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = jnp.abs(det) > 1e-12
        g = 1 / jnp.where(ok, det, 1.0)
        q = o - v0
        l1 = g * (q * h).sum(1)
        r = jnp.cross(q, e1)
        l2, t = g * (r @ d), g * (e2 * r).sum(1)
        c = ok & (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        ade, atr = c & (t > eps), c & (t < -eps)
        lejos = 1e9
        return ade.sum() % 2, jnp.min(jnp.where(ade, t, lejos)), atr.sum() % 2, jnp.min(jnp.where(atr, -t, lejos))
    B = 64
    n = -(-len(O) // B) * B
    pad = lambda q: np.concatenate([q, np.repeat(q[-1:], n - len(q), 0)])
    O_, d_ = f_(pad(O)), f_(pad(d))
    R = []
    for i in range(0, n, B):
        R.append([np.asarray(q) for q in rayo(O_[i:i + B], d_[i:i + B])])
        progreso(0.05 + 0.15 * i / n, "midiendo el ancho de los conductos")
    ia, ta, ib, tb = (np.concatenate(q)[:len(O)] for q in zip(*R))
    si = (ia == 1) != (ib == 1)                              # un rayo que pasó justo por una arista cuenta mal: no sirve
    O, w, c = O[si], np.where(ia == 1, ta, tb)[si], cara[idx][si]
    # una esquina aguda da anchos casi nulos en su filo: cada cara cuenta desde su percentil 10
    for k in ks:
        m = c == k
        if m.any():
            w[m] = np.maximum(w[m], np.percentile(w[m], 10))
    return O, c, w, np.where(ia == 1, 1.0, -1.0)[si]


def dentro_puntos(P, lo, s, ijk):
    """Si el centro de cada celda ijk (de lado s) queda dentro de la superficie cerrada P. Un rayo por columna de celdas."""
    if not len(ijk):
        return np.zeros(0, bool)
    ext = np.ptp(P.reshape(-1, 3), axis=0)
    r = int(np.argmax(ext))
    a1, a2 = [d for d in range(3) if d != r]
    n1, n2 = ijk[:, a1].max() + 1, ijk[:, a2].max() + 1
    col = ijk[:, a1] * n2 + ijk[:, a2]
    hace = np.zeros(n1 * n2, bool)
    hace[col] = True
    off = np.array([0.5 + 1e-7 * math.pi, 0.5 + 1e-7 * math.e])      # que ningún rayo pase justo por una arista
    u, v = (P[:, :, a1] - lo[a1]) / s - off[0], (P[:, :, a2] - lo[a2]) / s - off[1]
    w = (P[:, :, r] - lo[r]) / s
    j0, j1 = np.clip(np.ceil(u.min(1)), 0, n1).astype(int), np.clip(np.floor(u.max(1)), -1, n1 - 1).astype(int)
    k0, k1 = np.clip(np.ceil(v.min(1)), 0, n2).astype(int), np.clip(np.floor(v.max(1)), -1, n2 - 1).astype(int)
    nj, nk = np.maximum(j1 - j0 + 1, 0), np.maximum(k1 - k0 + 1, 0)
    rep = nj * nk
    cs, ws = [], []
    ids = np.flatnonzero(rep)
    for lote in np.array_split(ids, max(1, int(rep.sum()) // 4_000_000 + 1)):
        t = np.repeat(lote, rep[lote])
        if not len(t):
            continue
        loc = np.arange(len(t)) - np.repeat(np.cumsum(rep[lote]) - rep[lote], rep[lote])
        jj, kk = j0[t] + loc // nk[t], k0[t] + loc % nk[t]
        m = hace[jj * n2 + kk]
        t, jj, kk = t[m], jj[m], kk[m]
        x0, y0, x1, y1, x2, y2 = u[t, 0], v[t, 0], u[t, 1], v[t, 1], u[t, 2], v[t, 2]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        l0 = ((y1 - y2) * (jj - x2) + (x2 - x1) * (kk - y2)) / det
        l1 = ((y2 - y0) * (jj - x2) + (x0 - x2) * (kk - y2)) / det
        l2 = 1 - l0 - l1
        d = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        cs.append((jj * n2 + kk)[d]); ws.append((l0 * w[t, 0] + l1 * w[t, 1] + l2 * w[t, 2])[d])
    cs, ws = np.concatenate(cs or [np.zeros(0, int)]), np.concatenate(ws or [np.zeros(0)])
    W = float(ijk[:, r].max() + 2 + max(0.0, ws.max(initial=0.0)))       # columna y altura en un solo número, para contar con una búsqueda
    llave = np.sort(cs * W + np.clip(ws, 0, W - 1e-3))
    antes = np.searchsorted(llave, col * W + ijk[:, r] + 0.5) - np.searchsorted(llave, col * W)
    return antes % 2 == 1


def nivel_garganta(P, g, eje, lo, lado, L, lado_en):
    """El nivel más grueso cuya escalera respeta el área de la garganta g; si ninguno, el que menos se aparta. None si ya es el más fino.
    El error de contar cubos no baja parejo al partirlos (depende de cómo caen los centros), así que se prueba cada lado y no se adivina."""
    a, o = np.array(eje["a"], float), np.array(eje["o"], float)
    l0 = int(np.argmin([abs(lado(l) - g["h"]) for l in range(L + 1)])) + 1
    if l0 > L:
        return None
    d = int(np.argmax(np.abs(a)))
    if abs(a[d]) < 1 - 1e-6:
        return l0                                              # eje inclinado respecto a la rejilla: un nivel más fino
    r = 1.3 * math.sqrt(g["area_cad"] / math.pi) + 2 * g["h"]
    mejor = None
    for l in range(l0, L + 1):
        s = lado(l)
        pc = o + g["s"] * a
        ejes = [np.array([int((pc[d] - lo[d]) // s)]) if e == d else np.arange(int((pc[e] - r - lo[e]) // s), int((pc[e] + r - lo[e]) // s) + 1) for e in range(3)]
        q = np.stack(np.meshgrid(*ejes, indexing="ij"), -1).reshape(-1, 3).astype(np.int64)
        q = q[(q >= 0).all(1)]
        x = lo + (q + 0.5) * s
        cerca = np.zeros(len(q), bool)                         # pegada a la malla: lo demás es holgura o ranura
        for e in range(3):
            for sg in (0.0, 1.0, -1.0):
                cerca |= lado_en(x + sg * g["h"] * np.eye(3)[e]) > 0
        err = abs(float((dentro_puntos(P, lo, s, q) & cerca).sum()) * s * s / g["area_cad"] - 1)
        if err <= E.MALLA_ADAPTATIVA["tol_garganta"]:
            return l
        if mejor is None or err < mejor[0]:
            mejor = (err, l)
    return mejor[1]


def malla_arbol(carpeta, estado, h, finos=None, gruesos=None, celdas_paso=None, cerrar=None, crece=None, cortar=None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    X = E.MALLA_ADAPTATIVA
    finos, gruesos = X["finos"] if finos is None else finos, X["gruesos"] if gruesos is None else gruesos
    n_paso, g = celdas_paso or X["celdas_paso"], crece or X["crece"]
    cortar = X["cortar"] if cortar is None else cortar
    D = np.load(carpeta / "gas_superficie.npz")
    xyz, tri, cara, nombres = D["xyz"].astype(float), D["tri"], D["cara"], [str(n) for n in D["nombres"]]
    P = xyz[tri]
    nv = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a_tri = 0.5 * np.linalg.norm(nv, axis=1)
    nv = nv / np.maximum(2 * a_tri, 1e-30)[:, None]
    lista, mapa, _ = contornos(estado, nombres)
    tag_tri = np.array([mapa.get(nombres[c], 1) for c in cara], np.int16)
    f = carpeta / "gas_seccion.json"
    sec = json.loads(f.read_text()) if f.exists() else {}
    eje, rec = sec.get("eje"), sec.get("recinto") or {}
    boca = next((t for t in sec.get("tapas", []) if t["id"] == rec.get("desde")), None) if rec.get("on") else None
    if boca is None:
        gruesos = 0
    H0, hmin, Lh, L = h * 2 ** gruesos, h / 2 ** finos, gruesos, gruesos + finos      # Lh: nivel de las celdas de lado h; L: el de las más finas
    lado = lambda l: H0 / 2.0 ** l
    lo = xyz.min(0) - H0
    if eje and np.abs(eje["a"]).max() > 1 - 1e-6:
        for d in range(3):
            if d != int(np.argmax(np.abs(eje["a"]))):                                 # el eje cae justo entre dos celdas
                lo[d] = eje["o"][d] - math.ceil((eje["o"][d] - lo[d]) / H0) * H0
    n0 = np.ceil((xyz.max(0) - lo) / H0 + 1e-9).astype(int) + 1

    # ---- ancho de los pasos, y con él el lado de celda que pide cada pedazo de pared
    progreso(0.05, "midiendo el ancho de los conductos")
    Om, cm, wm, sm = anchos(P, cara)
    hacia_gas = np.ones(len(nombres))                          # las caras del CAD no siempre miran hacia el gas: lo dicen los rayos, por mayoría
    np.add.at(hacia_gas, cm, 2 * sm)
    hacia_gas = np.where(hacia_gas >= 0, 1.0, -1.0)
    es_pared = np.isin(tag_tri, [k for k, c_ in enumerate(lista, start=1) if c_["t"] == "wall"])
    de_plu = np.array([nombres[c] == "recinto" for c in cara]) if boca is not None else np.zeros(len(P), bool)
    Q, de = trocear(P, np.where(de_plu, H0, 2 * h))
    c = Q.mean(1)
    w = np.full(len(Q), 1e9)
    for k in np.unique(cara):
        q = np.flatnonzero(cara[de] == k)
        m = cm == k
        if m.any():
            w[q] = np.median(wm[m][cKDTree(Om[m]).query(c[q], k=min(3, int(m.sum())), workers=-1)[1].reshape(len(q), -1)], axis=1)
    angosto = max(cerrar or 0.0, X["holgura_celdas"] * hmin)
    pide = np.where(w < angosto, h, np.clip(w / n_paso, hmin, h))
    pide = np.where(de_plu[de], H0, pide)
    niv = np.clip(np.round(np.log2(H0 / pide)), 0, L).astype(int)
    Q0, de0, w0, niv0, garg, veces = Q, de, w, niv, None, 0
    while True:                                                # la segunda vuelta, solo si la garganta quedó mal medida
        Q, d2 = trocear(Q0, lado(niv0))
        de, w, niv = de0[d2], w0[d2], niv0[d2]
        c = Q.mean(1)
        esp = lado(niv)
        todo = cKDTree(c)
        fuentes = [(l, cKDTree(c[(niv == l) & ~de_plu[de]])) for l in range(L + 1) if ((niv == l) & ~de_plu[de]).any()]
        if boca is not None:
            ob, ab, rb = np.array(boca["centro"], float), np.array(boca["normal"], float), float(boca["radio"])
            ab = ab * -np.sign((np.array(sec["semilla"], float) - ob) @ ab)               # hacia afuera del motor

        def objetivo(x, s):
            """Lado de celda permitido en cada celda de centro x y lado s: el del punto más exigente que contiene."""
            rho = 0.5 * math.sqrt(3) * s
            t = np.full(len(x), H0)
            for l, arb in reversed(fuentes):                       # de lo fino a lo grueso; la que ya se sabe que se parte no se vuelve a mirar
                if lado(l) >= s:
                    continue
                q = np.flatnonzero(t >= s * (1 - 1e-9))
                tope = (s - lado(l)) / g + rho                     # más lejos que esto ya no la parte
                t[q] = np.minimum(t[q], lado(l) + g * np.maximum(arb.query(x[q], workers=-1, distance_upper_bound=tope)[0] - rho, 0))
            if boca is None:
                return np.minimum(t, h)
            z = (x - ob) @ ab
            r = np.linalg.norm(x - ob - z[:, None] * ab, axis=1)
            chorro = np.maximum(r - 1.2 * rb - rho, 0)                                    # distancia al tubo que sigue a la boca
            return np.minimum(t, np.where(z - rho < 0, h, np.minimum(H0, np.minimum(2 * h, h + g * np.maximum(z - rho, 0)) + g * chorro)))

        # ---- partir celdas de lo grueso a lo fino
        nodos = np.stack(np.meshgrid(*[np.arange(n) for n in n0], indexing="ij"), -1).reshape(-1, 3).astype(np.int64)
        partidas = {}
        for l in range(L):
            s = lado(l)
            x = lo + (nodos + 0.5) * s
            rho = 0.5 * math.sqrt(3) * s
            dist, i = todo.query(x, workers=-1, distance_upper_bound=rho + 0.7 * esp.max())
            cerca = dist < rho + 0.7 * esp[np.minimum(i, len(esp) - 1)]                   # puede tocar la pared
            util = cerca.copy()
            util[~cerca] = dentro_puntos(P, lo, s, nodos[~cerca])
            q = np.flatnonzero(util)
            q = q[objetivo(x[q], s) < s * (1 - 1e-9)]
            partidas[l] = nodos[q]
            nodos = A.hijas(partidas[l])
            progreso(0.2 + 0.25 * (l + 1) / L, f"partiendo celdas de {s:g} mm ({len(nodos) / 1e6:.2f} M)")
            if len(nodos) > 3 * LIMITE:
                raise SystemExit(f"más de {LIMITE / 1e6:.0f} M celdas: sube el lado en la cámara o permite menos niveles finos")
        partidas = A.equilibrar({l: p for l, p in partidas.items() if len(p)} or {0: np.zeros((0, 3), np.int64)})

        # ---- hojas que son gas
        progreso(0.5, "separando gas y metal")
        nivel, ijk, orillas = [], [], []
        base = np.stack(np.meshgrid(*[np.arange(n) for n in n0], indexing="ij"), -1).reshape(-1, 3).astype(np.int64)
        for l in range(L + 1):
            q = base if l == 0 else A.hijas(partidas[l - 1]) if len(partidas.get(l - 1, ())) else np.zeros((0, 3), np.int64)
            if len(partidas.get(l, ())):
                q = q[~np.isin(A.clave(q), A.clave(partidas[l]))]
            si = dentro_puntos(P, lo, lado(l), q)
            if cortar:                                         # con el centro en el metal, pero quizá con una rebanada de gas
                r = q[~si]
                orillas.append((l, r[np.isfinite(todo.query(lo + (r + 0.5) * lado(l), workers=-1, distance_upper_bound=0.87 * lado(l) + 0.7 * esp.max())[0])]))
            q = q[si]
            nivel.append(np.full(len(q), l, np.int8)); ijk.append(q)
        nivel, ijk = np.concatenate(nivel), np.concatenate(ijk)
        s = lado(nivel.astype(float))
        x = lo + (ijk + 0.5) * s[:, None]
        q = np.flatnonzero(s < 2 * h)                          # en la pluma no hay huecos
        dist, i = todo.query(x[q], workers=-1, distance_upper_bound=1.5 * float(esp.max()))
        i = np.minimum(i, len(esp) - 1)
        dentro = np.abs(((x[q] - c[i]) * nv[de[i]]).sum(1)) <= 0.6 * w[i]                 # entre las dos paredes: a menos de medio ancho de una
        holg = np.zeros(len(x), bool)
        holg[q] = (w[i] < angosto) & dentro & (dist <= 1.5 * esp[i])
        nivel, ijk = nivel[~holg], ijk[~holg]
        vf = np.ones(len(nivel))
        if cortar and len(nivel):
            progreso(0.55, "cortando celdas con la pared")
            util = es_pared[de] & (w >= angosto) & ~de_plu[de]                        # ni las tapas ni las holguras cerradas cortan
            corte = CO.Pared(Q[util], nv[de[util]] * hacia_gas[cara[de[util]]][:, None], esp[util], CO.muestreador(P, lo, H0))
            ind = A.Indice(nivel, ijk)
            vf = np.maximum(corte.volumen(lo + (ijk + 0.5) * lado(nivel.astype(float))[:, None], lado(nivel.astype(float)), np.ones(len(nivel), bool))[0], 0.02)
            for l, r in orillas:
                x = lo + (r + 0.5) * lado(l)
                v, hay, phi, nor, _ = corte.volumen(x, np.full(len(x), lado(l)), np.zeros(len(x), bool))
                m = np.flatnonzero(hay & (v > 0.02))
                pie = x[m] + nor[m] * (np.abs(phi[m]) + 0.3 * lado(l))[:, None]       # del otro lado de la pared tiene que haber gas de la malla
                m = m[ind.punto(pie - lo, H0) >= 0]
                nivel, ijk, vf = np.concatenate([nivel, np.full(len(m), l, np.int8)]), np.concatenate([ijk, r[m]]), np.concatenate([vf, v[m]])
        orden = A.morton(nivel, ijk)
        nivel, ijk, vf = nivel[orden], ijk[orden], vf[orden]
        N = len(nivel)
        if not N:
            raise SystemExit("no quedó ninguna celda de gas: baja el lado de celda")
        if N > LIMITE:
            raise SystemExit(f"{N / 1e6:.0f} M celdas de gas: demasiadas; sube el lado en la cámara")

        # ---- solo lo que está conectado
        progreso(0.65, "trozos aislados")
        F = A.caras(nivel, ijk)
        ap, memoria = [np.ones(len(C["L"])) for C in F], []
        if cortar:
            for d, C in enumerate(F):
                m = np.flatnonzero((C["L"] >= 0) & (C["R"] >= 0))
                sf = lado(C["lf"][m].astype(float))
                xf = C["pos"][m] + 0.5; xf[:, d] = C["pos"][m, d]
                ap[d][m] = corte.area(lo + xf * sf[:, None], sf, d)
                k_ = A.clave(C["pos"][m]) * 32 + C["lf"][m]; o_ = np.argsort(k_)
                memoria.append((k_[o_], ap[d][m][o_]))
                progreso(0.58 + 0.05 * d, "cortando caras con la pared")

        def abertura(F):
            """La de cada cara, de lo ya medido (al quitar celdas, las caras cambian de lugar en la lista)."""
            out = []
            for C, (k_, v_) in zip(F, memoria):
                q = A.clave(C["pos"]) * 32 + C["lf"]
                j = np.minimum(np.searchsorted(k_, q), len(k_) - 1)
                out.append(np.where(k_[j] == q, v_[j], 1.0))
            return out
        inter = [(C["L"] >= 0) & (C["R"] >= 0) & (p_ > 1e-6) for C, p_ in zip(F, ap)]
        a = np.concatenate([C["L"][m] for C, m in zip(F, inter)])
        b = np.concatenate([C["R"][m] for C, m in zip(F, inter)])
        nt, lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(N, N)), directed=False)
        vol = np.bincount(lab, weights=vf * lado(nivel.astype(float)) ** 3)
        queda = lab == vol.argmax()
        fuera = nivel[~queda], ijk[~queda]
        removidas = int((~queda).sum())
        if removidas:
            nivel, ijk, vf = nivel[queda], ijk[queda], vf[queda]
            F = A.caras(nivel, ijk)
            N = len(nivel)
            ap = abertura(F) if cortar else [np.ones(len(C["L"])) for C in F]
        raiz = np.arange(N)
        if cortar:
            while True:                                        # una rebanada sin nadie con quien fundirse no aporta nada: se quita
                raiz, sobra = CO.fundir(vf, lado(nivel.astype(float)), F, ap)
                if not sobra.any():
                    break
                nivel, ijk, vf = nivel[~sobra], ijk[~sobra], vf[~sobra]
                F = A.caras(nivel, ijk)
                N, ap = len(nivel), abertura(F)

        # ---- la garganta: si la escalera no respeta su área, celdas más finas ahí
        ind, ls = A.Indice(nivel, ijk), lado(nivel.astype(float))

        def lado_en(x):
            i = ind.punto(x - lo, H0)
            return np.where(i >= 0, ls[i], 0.0)
        progreso(0.76, "midiendo la garganta")
        garg = GA.medir(P, tag_tri, lista, sec, lado_en)
        if garg and cortar and np.abs(eje["a"]).max() > 1 - 1e-6:                     # con celdas cortadas, lo que de verdad está abierto
            d = int(np.argmax(np.abs(eje["a"])))
            xg = np.array(eje["o"], float) + garg["s"] * np.array(eje["a"], float) - lo
            xc = (ijk + 0.5) * ls[:, None]
            m = (np.abs(xc[:, d] - xg[d]) <= 0.5 * ls) & (np.hypot(*(np.delete(xc - xg, d, 1).T)) < 1.4 * math.sqrt(garg["area_cad"] / math.pi) + ls)
            C = F[d]
            q = (C["R"] >= 0) & (C["L"] >= 0)
            q[q] = m[C["R"][q]]
            garg["area"] = round(float((ap[d][q] * lado(C["lf"][q].astype(float)) ** 2).sum()), 2)
        if garg is None or veces or abs(garg["area"] / garg["area_cad"] - 1) <= X["tol_garganta"]:
            break
        l = nivel_garganta(P, garg, eje, lo, lado, L, lado_en)
        s_q = (Q0.mean(1) - np.array(eje["o"])) @ np.array(eje["a"])
        zona = (s_q >= garg["zona"][0]) & (s_q <= garg["zona"][1]) & (w0 >= angosto) & ~de_plu[de0]
        if l is None or not (zona & (niv0 < l)).any():
            break
        niv0, veces = np.where(zona, np.maximum(niv0, l), niv0), 1
        progreso(0.2, f"garganta: {garg['area']:.0f} mm² contra {garg['area_cad']:.0f} del CAD: se rehace con celdas de {lado(l):g} mm ahí")

    # ---- de qué cara del CAD es cada borde
    progreso(0.8, "caras de contorno")
    K = len(lista)
    area, area_p, area_cad, ncar = np.zeros(K + 1), np.zeros(K + 1), np.zeros(K + 1), np.zeros(K + 1, int)
    np.add.at(area_cad, tag_tri, a_tri)
    tags, normales, de_cad = [], [], []
    tapas = np.flatnonzero(~es_pared[de])
    arb_t = cKDTree(c[tapas]) if cortar and len(tapas) else None
    for d, C in enumerate(F):
        q = np.flatnonzero((C["L"] < 0) | (C["R"] < 0))
        sf = lado(C["lf"][q].astype(float))
        xf = C["pos"][q] + 0.5
        xf[:, d] = C["pos"][q, d]
        it = de[todo.query(lo + xf * sf[:, None], workers=-1)[1]]
        if cortar and len(tapas):
            # el filo de una entrada: lo más cercano es la pared del conducto, pero la cara mira a la tapa
            m = np.flatnonzero(es_pared[it] & (np.abs(nv[it, d]) < 0.5))
            t_ = tapas[arb_t.query(lo + xf[m] * sf[m, None], workers=-1)[1]]
            y = lo + xf[m] * sf[m, None]
            r = (np.abs(nv[de[t_], d]) > 0.7) & (np.abs(((y - c[t_]) * nv[de[t_]]).sum(1)) < 0.6 * sf[m]) & (CO.dist_triangulo(y, Q[t_]) < 0.9 * sf[m])
            it[m[r]] = de[t_[r]]
        tags.append(tag_tri[it]); normales.append(nv[it].astype(np.float32)); de_cad.append(cara[it].astype(np.int32))
        if cortar:                                             # por la pared no pasa nada; una entrada o salida, recortada donde toca la pared
            ab = es_pared[it]
            ap[d][q[ab]] = 0.0
            ap[d][q[~ab]] = corte.area((lo + xf * sf[:, None])[~ab], sf[~ab], d)
            sf, it = sf * np.sqrt(ap[d][q]), it
            np.add.at(area, tag_tri[it][~ab], sf[~ab] ** 2); np.add.at(area_p, tag_tri[it][~ab], (np.abs(nv[it, d]) * sf * sf)[~ab]); np.add.at(ncar, tag_tri[it][~ab], 1)
            continue
        np.add.at(area, tag_tri[it], sf * sf); np.add.at(area_p, tag_tri[it], np.abs(nv[it, d]) * sf * sf); np.add.at(ncar, tag_tri[it], 1)
    extra = {}
    if cortar:
        ls = lado(nivel.astype(float))
        S = A.cierre(F, [p_ * lado(C["lf"].astype(float)) ** 2 for C, p_ in zip(F, ap)], N)
        Sm = np.linalg.norm(S, axis=0)
        cp = np.flatnonzero(Sm > 1e-9 * ls ** 2)
        ip = np.flatnonzero(es_pared[de] & (w >= angosto))
        ip = de[ip[cKDTree(c[ip]).query(lo + (ijk[cp] + 0.5) * ls[cp, None], workers=-1)[1]]]
        for a_ in (area, area_p):
            np.add.at(a_, tag_tri[ip], Sm[cp])
        np.add.at(ncar, tag_tri[ip], 1)
        extra = dict(vf=vf, ap=np.concatenate(ap), raiz=raiz.astype(np.int32), pc=cp.astype(np.int32), ptag=tag_tri[ip].astype(np.int16), pcad=cara[ip].astype(np.int32))
    # una entrada sin caras quedó del otro lado de un paso cerrado
    for k, c_ in enumerate(lista, start=1):
        if c_["t"] in ("in_m", "in_p") and area_cad[k] > 0 and area_p[k] < 0.2 * area_cad[k]:
            raise SystemExit(f"la entrada «{c_['n']}» queda separada de la cámara: hay un paso de menos de {angosto:g} mm, y esos se cierran. "
                             "Permite un nivel fino más, baja el lado en la cámara o cierra solo huecos más chicos")
    progreso(0.9, "guardando")
    np.savez_compressed(carpeta / "malla_3d.npz", arbol=1, lo=lo, h=h, H0=H0, n=np.ceil((xyz.max(0) - lo) / h).astype(int), nivel=nivel, ijk=ijk.astype(np.int32),
                        tag=np.concatenate(tags), normales=np.concatenate(normales), de_cad=np.concatenate(de_cad), nombres=np.array(nombres),
                        eje=np.array([eje["o"], eje["a"]], float) if eje else np.zeros((0, 3)), contornos=json.dumps(lista, ensure_ascii=False), **extra)
    s = lado(nivel.astype(float))
    niveles = [dict(h=lado(l), celdas=int((nivel == l).sum()), volumen=round(float((nivel == l).sum() * lado(l) ** 3), 1)) for l in range(L + 1)]
    cierra = w[(w < angosto)]
    ar = 0.5 * np.linalg.norm(np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]), axis=1)
    por = [dict(n=c_["n"], t=c_["t"], c=c_["c"], id=c_["id"], caras=int(ncar[k]), area=round(float(area[k]), 2), area_p=round(float(area_p[k]), 2),
                area_cad=round(float(area_cad[k]), 2)) for k, c_ in enumerate(lista, start=1) if c_["t"] != "eje"]
    info = dict(tipo="3d", garganta=garg, adaptativa=dict(finos=finos, gruesos=gruesos, celdas_paso=n_paso, h_min=hmin, h_max=H0, niveles=[q for q in niveles if q["celdas"]],
                                           uniforme=int(vol.max() / hmin ** 3),
                                           cortadas=dict(celdas=int((vf < 1 - 1e-9).sum()), fundidas=int((raiz != np.arange(N)).sum())) if cortar else None,
                                           holguras=dict(ancho=[round(float(cierra.min()), 3), round(float(cierra.max()), 3)], area=round(float(ar[w < angosto].sum() / 2), 1),
                                                         tope=angosto) if len(cierra) else None),
                h=h, n=np.ceil((xyz.max(0) - lo) / h).astype(int).tolist(), celdas=N, fluido=N, removidas=removidas, volumen=round(float((vf * s ** 3).sum()), 1),
                volumen_gas=sec.get("volumen"), contornos=por, caras=int(sum(ncar)), asigna=asignacion(lista, mapa, set(nombres)), gas=huella_gas(carpeta),
                t=time.strftime("%Y-%m-%d %H:%M"), memoria_solver_mb=round(700 + N * 3.4e-3), memoria_solver_mb_32=round(700 + N * 2.1e-3))
    t_xyz, ent_tri = P.mean(1), np.isin(tag_tri, [k for k, c_ in enumerate(lista, start=1) if c_["t"] in ("in_m", "in_p")])
    info["_entradas"] = [np.average(t_xyz[tag_tri == k], axis=0, weights=a_tri[tag_tri == k]) for k in np.unique(tag_tri[ent_tri])]
    vista(carpeta, nivel, ijk, lo, H0, eje, info)
    (carpeta / "malla_3d.json").write_text(json.dumps(info, ensure_ascii=False))
    return info


def vista(carpeta, nivel, ijk, lo, H0, eje, info):
    """Tres cortes con el borde de cada celda dibujado; el color dice el tamaño."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    L = int(nivel.max())
    ind = A.Indice(nivel, ijk)
    s = H0 / 2.0 ** nivel.astype(float)
    x = (ijk + 0.5) * s[:, None]
    cm = np.average(x, axis=0, weights=s ** 3)
    if eje:
        cm = np.where(np.abs(eje["a"]) > 0.9, cm, np.array(eje["o"]) - lo)
    ini, fin = (x - s[:, None] / 2).min(0), (x + s[:, None] / 2).max(0)
    tonos = np.array([to_rgb(q) for q in ("#1d3a57", "#235f78", "#2f8f94", "#57b98c", "#b7d567", "#ffd23f", "#ff9f43", "#ff6b6b")])
    fig, axs = plt.subplots(3, 1, figsize=(15, 15), dpi=100, gridspec_kw=dict(height_ratios=[1, 1, 1]))
    fig.patch.set_facecolor("#05080d")
    r = int(np.argmax(fin - ini))
    o1, o2 = [d for d in range(3) if d != r]
    med = 0.5 * H0 / 2 ** L
    fino = cm
    if L:                                                   # de lo más fino, lo que está junto a las entradas
        q = x[nivel == nivel.max()]
        ent = [np.array(p) - lo for p in info.pop("_entradas", [])]
        z = np.abs(q[:, r] - np.mean([p[r] for p in ent])) if ent else np.zeros(len(q))
        fino = np.median(q[z <= np.percentile(z, 20)], axis=0)

    def corte(a, d, val, u, v, ru, rv, tit):
        px = max((ru[1] - ru[0]) / 1800, med / 2)
        U, V = np.arange(ru[0] + px / 2, ru[1], px), np.arange(rv[0] + px / 2, rv[1], px)
        G = np.zeros((len(V), len(U), 3))
        G[..., d] = val + 1e-6 * H0
        G[..., u], G[..., v] = U[None], V[:, None]
        c = ind.punto(G.reshape(-1, 3), H0).reshape(G.shape[:2])
        img = np.zeros(c.shape + (3,)) + np.array([0.02, 0.03, 0.05])
        m = c >= 0
        img[m] = tonos[np.minimum(nivel[c[m]], len(tonos) - 1)]
        b = np.zeros(c.shape, bool)
        b[1:] |= c[1:] != c[:-1]; b[:, 1:] |= c[:, 1:] != c[:, :-1]
        gr = s[np.maximum(c, 0)] / px > 3.5
        img[b & m & gr] *= 0.45
        a.imshow(img, origin="lower", interpolation="nearest", extent=[lo[u] + ru[0], lo[u] + ru[1], lo[v] + rv[0], lo[v] + rv[1]])
        a.set_title(tit, color="#8ea3b3", fontsize=9, family="monospace")
        a.set_facecolor("#05080d"); a.tick_params(colors="#3d5566", labelsize=7)
        for sp in a.spines.values():
            sp.set_color("#1d2a35")
    nom = "xyz"
    corte(axs[0], o2, cm[o2], r, o1, (ini[r], fin[r]), (ini[o1], fin[o1]), tr("corte {0} = {1} mm", nom[o2], f"{lo[o2] + cm[o2]:.1f}"))
    a = (fin[o1] - ini[o1]) * 0.5
    z = (max(ini[r], fino[r] - 1.1 * a), min(fin[r], fino[r] + 1.1 * a))
    corte(axs[1], o2, cm[o2], r, o1, z, (max(ini[o1], cm[o1] - 0.45 * a), min(fin[o1], cm[o1] + 0.45 * a)), tr("lo más fino, corte {0} = {1} mm", nom[o2], f"{lo[o2] + cm[o2]:.1f}"))
    corte(axs[2], r, fino[r], o1, o2, (cm[o1] - 1.2 * a, cm[o1] + 1.2 * a), (max(ini[o2], cm[o2] - 0.5 * a), min(fin[o2], cm[o2] + 0.5 * a)), tr("corte {0} = {1} mm", nom[r], f"{lo[r] + fino[r]:.1f}"))
    fig.suptitle(tr("malla 3D adaptativa · {0} M celdas de {1} a {2} mm · V = {3} cm³", f"{info['fluido'] / 1e6:.2f}", f"{H0 / 2 ** L:g}", f"{H0 / 2 ** int(nivel.min()):g}", f"{info['volumen'] / 1000:.1f}"),
                 color="#bfeefa", fontsize=10, family="monospace")
    fig.tight_layout()
    fig.savefig(carpeta / "malla_3d.png", facecolor=fig.get_facecolor())
    plt.close(fig)
