"""Celdas cortadas: qué parte de cada celda y de cada cara de la malla de cubos es gas, según el CAD.

Por qué hacen falta
    Con cubos enteros la pared es una escalera. Para el gas que gira pegado a ella, cada escalón es un diente: choca de frente, y en un tubo con 8
    celdas de diámetro pierde el 97 % del giro en una sola vuelta, aunque la pared sea lisa. Afinar ayuda poco (con 32 celdas, el 60 %).

Qué se hace
    La pared, dentro de una celda chica, es casi un plano. Con la distancia φ del centro al plano (positiva hacia el gas) y la normal n:
      volumen de gas   el del cubo recortado por el plano. Creciendo desde la esquina más metida en el metal es una pirámide, α³/(6·n₁n₂n₃), y se le
                       restan las que se salen por cada cara (Scardovelli y Zaleski, 2000)
      área de paso     lo mismo con el cuadrado de cada cara: α²/(2·n₁n₂) menos los triángulos que se salen
      pared            no hace falta medirla: en un volumen cerrado las áreas suman cero como vectores, así que la pared es lo que falta para cerrar.
                       Con eso, un gas quieto a presión uniforme siente fuerza total cero, exacto.
    Donde se juntan dos paredes (una arista) no hay un plano: ahí se cuenta cuántos de muchos puntos caen en el gas.

Celdas chicas
    Una rebanada con el 5 % del volumen obligaría a un paso de tiempo 20 veces menor. Se funde con la vecina que más abertura le da: las dos comparten
    un solo estado y sus balances se suman, así que no se pierde nada.
"""
import numpy as np

EPS = 1e-3                     # normal mínima en cada eje: evita dividir entre cero cuando el plano es paralelo a una cara


def volumen_plano(n, phi):
    """Fracción del cubo unitario centrado en 0 que queda del lado n·x + phi > 0."""
    m = np.maximum(np.abs(n), EPS)
    a = np.clip(phi + 0.5 * m.sum(1), 0, m.sum(1))
    p = lambda z: np.maximum(z, 0.0) ** 3
    v = p(a) - p(a - m[:, 0]) - p(a - m[:, 1]) - p(a - m[:, 2]) + p(a - m[:, 0] - m[:, 1]) + p(a - m[:, 0] - m[:, 2]) + p(a - m[:, 1] - m[:, 2])
    return np.clip(v / (6 * m.prod(1)), 0.0, 1.0)


def area_plano(n2, phi):
    """Lo mismo para el cuadrado unitario; n2: las dos componentes de la normal a lo largo de la cara."""
    m = np.maximum(np.abs(n2), EPS)
    a = np.clip(phi + 0.5 * m.sum(1), 0, m.sum(1))
    p = lambda z: np.maximum(z, 0.0) ** 2
    return np.clip((p(a) - p(a - m[:, 0]) - p(a - m[:, 1])) / (2 * m.prod(1)), 0.0, 1.0)


def dist_triangulo(x, T):
    """Distancia de cada punto x[i] al triángulo T[i]."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    ab, ac, n = b - a, c - a, np.cross(b - a, c - a)
    nn = np.maximum((n * n).sum(1), 1e-300)
    q = x - a
    v = (np.cross(q, ac) * n).sum(1) / nn                      # coordenadas del pie de la perpendicular
    w = (np.cross(ab, q) * n).sum(1) / nn
    dentro = (v >= 0) & (w >= 0) & (v + w <= 1)
    d2 = np.where(dentro, (q * n).sum(1) ** 2 / nn, np.inf)
    for p, e in ((a, ab), (b, c - b), (c, a - c)):
        t = np.clip(((x - p) * e).sum(1) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
        d2 = np.minimum(d2, ((x - p - t[:, None] * e) ** 2).sum(1))
    return np.sqrt(d2)


class Pared:
    """Los pedazos de pared del CAD, con su normal hacia el gas."""

    def __init__(self, Q, n, lado, muestra):
        """Q: (m, 3, 3) pedazos; n: normal hacia el gas; lado: tamaño de celda de cada uno; muestra(x, s): fracción de gas del cubo o cuadrado
        contando puntos (para las aristas)."""
        from scipy.spatial import cKDTree
        self.Q, self.n, self.muestra = Q, n, muestra
        self.r = np.linalg.norm(Q - Q.mean(1, keepdims=True), axis=2).max(1)
        self.rmax = float(np.percentile(self.r, 99.5)) if len(Q) else 0.0
        self.arbol = cKDTree(Q.mean(1)) if len(Q) else None

    def cerca(self, x, s, k=8):
        """(hay, distancia con signo al plano, normal, si hay una arista, pedazo) para celdas o caras de centro x y lado s."""
        N = len(x)
        hay, phi, nor, arista, cual = np.zeros(N, bool), np.full(N, np.inf), np.zeros((N, 3)), np.zeros(N, bool), np.full(N, -1)
        if self.arbol is None or not N:
            return hay, phi, nor, arista, cual
        rho = 0.5 * np.sqrt(3) * s
        d, i = self.arbol.query(x, distance_upper_bound=float(rho.max()) + 2 * self.rmax, workers=-1)      # criba: casi todas están lejos
        cand = np.flatnonzero(d <= rho + 2 * self.r[np.minimum(i, len(self.r) - 1)])
        for c in np.array_split(cand, len(cand) // 200_000 + 1):
            if not len(c):
                continue
            n, y, rh = len(c), x[c], rho[c]
            d, i = self.arbol.query(y, k=min(k, len(self.r)), workers=-1)
            i, d = i.reshape(n, -1), d.reshape(n, -1)
            f, j = np.nonzero(d <= rh[:, None] + self.r[i])
            t = i[f, j]
            D = np.full(d.shape, np.inf)
            D[f, j] = dist_triangulo(y[f], self.Q[t])
            m = D.argmin(1)
            q = np.flatnonzero(D[np.arange(n), m] < rh)
            hay[c[q]] = True
            cual[c[q]] = i[q, m[q]]
            nor[c[q]] = self.n[i[q, m[q]]]
            phi[c[q]] = ((y[q] - self.Q[i[q, m[q]], 0]) * self.n[i[q, m[q]]]).sum(1)
            # arista: otro pedazo que también toca la celda mira hacia otro lado (más de 35°)
            g = hay[c[f]] & (D[f, j] < rh[f])
            arista[c[f[g]][(self.n[t[g]] * nor[c[f[g]]]).sum(1) < 0.82]] = True
        return hay, phi, nor, arista, cual

    def volumen(self, x, s, dentro=None):
        hay, phi, nor, arista, cual = self.cerca(x, s)
        v = np.ones(len(x)) if dentro is None else dentro.astype(float)
        q = np.flatnonzero(hay & ~arista)
        v[q] = volumen_plano(nor[q], phi[q] / s[q])
        if dentro is not None:                                 # el plano y el conteo del centro se contradicen: decide el conteo de puntos
            arista |= hay & ((phi > 0) != dentro) & (np.abs(phi) > 0.02 * s)
        q = np.flatnonzero(arista)
        if len(q):
            v[q] = self.muestra(x[q], s[q], None)
        return v, hay, phi, nor, cual

    def area(self, x, s, d):
        """Fracción abierta de las caras de centro x, lado s, normales al eje d."""
        hay, phi, nor, arista, _ = self.cerca(x, s)
        v = np.ones(len(x))
        o = [e for e in range(3) if e != d]
        q = np.flatnonzero(hay & ~arista)
        v[q] = area_plano(nor[q][:, o], phi[q] / s[q])
        q = np.flatnonzero(arista)
        if len(q):
            v[q] = self.muestra(x[q], s[q], d)
        return v


def dentro_dispersos(P, lo, s, ijk, T=64):
    """Si el centro de cada cubito ijk (de lado s) queda dentro de la superficie cerrada P. Como dentro_puntos del mallador, un rayo por columna y
    contar cruces, pero para puntos muy finos y muy regados: las columnas se agrupan en losetas de T × T y cada triángulo mira solo las que toca."""
    r = int(np.argmax(np.ptp(P.reshape(-1, 3), axis=0)))
    a1, a2 = [d for d in range(3) if d != r]
    B = 1 << 24
    cols, de = np.unique(ijk[:, a1] * B + ijk[:, a2], return_inverse=True)
    cj, ck = cols // B, cols % B
    n2 = int(ck.max()) // T + 1
    los = (cj // T) * n2 + ck // T
    o = np.argsort(los, kind="stable")
    ids, ini, cta = np.unique(los[o], return_index=True, return_counts=True)
    fila = np.full((int(cj.max()) // T + 1) * n2, -1, np.int64)
    fila[ids] = np.arange(len(ids))
    off = np.array([0.5 + 1e-7 * np.pi, 0.5 + 1e-7 * np.e])          # que ningún rayo pase justo por una arista
    u, v, w = (P[:, :, a1] - lo[a1]) / s - off[0], (P[:, :, a2] - lo[a2]) / s - off[1], (P[:, :, r] - lo[r]) / s
    j0, j1 = np.maximum(np.ceil(u.min(1)), 0).astype(np.int64), np.minimum(np.floor(u.max(1)), cj.max()).astype(np.int64)
    k0, k1 = np.maximum(np.ceil(v.min(1)), 0).astype(np.int64), np.minimum(np.floor(v.max(1)), ck.max()).astype(np.int64)
    t = np.flatnonzero((j0 <= j1) & (k0 <= k1))
    a, b, c, d = j0[t] // T, j1[t] // T, k0[t] // T, k1[t] // T

    def abrir(n):
        """0..n₀−1, 0..n₁−1, … seguidos, y a cuál pertenece cada uno."""
        q = np.repeat(np.arange(len(n)), n)
        return q, np.arange(len(q)) - np.repeat(np.cumsum(n) - n, n)
    q, i = abrir((b - a + 1) * (d - c + 1))
    nk = (d - c + 1)[q]
    f = fila[(a[q] + i // nk) * n2 + c[q] + i % nk]
    t, f = t[q[f >= 0]], f[f >= 0]
    cs, ws = [np.zeros(0, np.int64)], [np.zeros(0)]
    for l in np.array_split(np.arange(len(t)), int(cta[f].sum()) // 4_000_000 + 1):
        q, i = abrir(cta[f[l]])
        z = o[ini[f[l]][q] + i]
        g = t[l][q]
        m = (cj[z] >= j0[g]) & (cj[z] <= j1[g]) & (ck[z] >= k0[g]) & (ck[z] <= k1[g])
        z, g = z[m], g[m]
        x0, y0, x1, y1, x2, y2 = u[g, 0], v[g, 0], u[g, 1], v[g, 1], u[g, 2], v[g, 2]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        l0 = ((y1 - y2) * (cj[z] - x2) + (x2 - x1) * (ck[z] - y2)) / det
        l1 = ((y2 - y0) * (cj[z] - x2) + (x0 - x2) * (ck[z] - y2)) / det
        l2 = 1 - l0 - l1
        m = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        cs.append(z[m]); ws.append((l0 * w[g, 0] + l1 * w[g, 1] + l2 * w[g, 2])[m])
    cs, ws = np.concatenate(cs), np.concatenate(ws)
    W = float(ijk[:, r].max() + 2 + max(0.0, ws.max(initial=0.0)))
    llave = np.sort(cs * W + np.clip(ws, 0, W - 1e-3))
    return (np.searchsorted(llave, de * W + ijk[:, r] + 0.5) - np.searchsorted(llave, de * W)) % 2 == 1


def muestreador(P, lo, H0, m3=8, m2=16):
    """muestra(x, s, d): fracción de gas del cubo (d = None) o del cuadrado normal a d, contando puntos: m3 o m2 por lado."""
    def muestra(x, s, d):
        out, m = np.zeros(len(x)), m3 if d is None else m2
        for s_ in np.unique(s):
            q = np.flatnonzero(s == s_)
            f = s_ / m
            i0 = np.rint((x[q] - lo - 0.5 * s_ * (np.arange(3) != (-1 if d is None else d))) / f).astype(np.int64)      # esquina, en cubitos
            r = [np.arange(m) if e != d else np.array([-1, 0]) for e in range(3)]                                      # la cara se mira por los dos lados
            o = np.stack(np.meshgrid(*r, indexing="ij"), -1).reshape(-1, 3)
            for l in np.array_split(np.arange(len(q)), max(1, len(q) * len(o) // 8_000_000 + 1)):
                p = (i0[l, None] + o[None]).reshape(-1, 3)
                b = (p >= 0).all(1)
                v = np.zeros(len(p), bool)
                v[b] = dentro_dispersos(P, lo, f, p[b]) if b.any() else False
                out[q[l]] = v.reshape(len(l), -1).mean(1)
        return out
    return muestra


def fundir(vf, s, F, ap, minimo=0.5):
    """Con cuál celda se funde cada una: raiz[c] (ella misma si no se funde). Las chicas buscan la vecina que más abertura les da.
    Devuelve también cuáles se quedaron sin ninguna vecina (sobran)."""
    N = len(vf)
    V = vf * s ** 3
    raiz = np.arange(N)
    a, b, w = [], [], []
    for C, p in zip(F, ap):
        m = (C["L"] >= 0) & (C["R"] >= 0) & (p > 1e-6)
        a.append(C["L"][m]); b.append(C["R"][m]); w.append(p[m] * np.minimum(s[C["L"][m]], s[C["R"][m]]) ** 2)
    a, b, w = np.concatenate(a), np.concatenate(b), np.concatenate(w)
    a, b, w = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([w, w])

    def dueno(r):
        while True:
            r2 = r[r]
            if np.array_equal(r2, r):
                return r
            r = r2
    sola = np.zeros(N, bool)
    for _ in range(12):
        Vg = np.bincount(raiz, weights=V, minlength=N)
        smax = np.zeros(N); np.maximum.at(smax, raiz, s)
        falta = (Vg < minimo * smax ** 3) & (raiz == np.arange(N)) & ~sola
        if not falta.any():
            break
        ra, rb = raiz[a], raiz[b]
        q = np.flatnonzero(falta[ra] & (ra != rb))
        # preferencia: mucha abertura hacia una vecina grande
        nota = w[q] * np.minimum(Vg[rb[q]] / smax[rb[q]] ** 3, 1.0)
        o = np.lexsort((-nota, ra[q]))
        g, pr = np.unique(ra[q][o], return_index=True)
        hacia = np.full(N, -1); hacia[g] = rb[q][o][pr]
        sola |= falta & (hacia < 0)
        c = np.flatnonzero(hacia >= 0)
        mutua = hacia[hacia[c]] == c                           # dos chicas que se eligen una a otra: manda la de número menor
        c = c[~(mutua & (c < hacia[c]))]
        # nada de cadenas en un mismo turno: solo se une a quien en este turno no se mueve
        mueve = np.zeros(N, bool); mueve[c] = True
        fijo = c[~mueve[hacia[c]]]
        if not len(fijo):
            fijo = c[:1]
        raiz[fijo] = hacia[fijo]
        raiz = dueno(raiz)
    return raiz, sola & (raiz == np.arange(N)) & (vf < minimo)
