"""Malla de cubos de distinto tamaño (octárbol): fina en los conductos, gruesa donde hay espacio.

Cómo se numera
    La caja se divide en cubos de lado H0. Cada cubo se puede partir en 8 iguales, y esos otra vez: el nivel l tiene lado
    H0/2^l. Una celda es (nivel, i, j, k), con i, j, k contados en cubos de su nivel. Su celda madre es (l − 1, i//2, j//2, k//2):
    con eso se encuentran las vecinas sin guardar el árbol. Solo se guardan las celdas de gas que no están partidas (hojas).

Regla 2:1
    Dos celdas que se tocan por una cara difieren a lo más en un nivel. Así la cara de una celda gruesa da a una vecina igual, a
    una más gruesa, o a 4 más finas, y nada más.

Qué cambia para el flujo
    La cara que separa una celda gruesa de una fina es la cara de la fina: un solo flujo por cada una, que sale de una celda y
    entra en la otra. Por eso la masa y la energía se conservan exactamente aunque los tamaños sean distintos:
    d(U·V)/dt = −Σ F·A, y al sumar todas las celdas cada F·A aparece una vez con + y otra con −.
"""
import numpy as np

T12 = ((1, 2), (2, 0), (0, 1))          # las dos direcciones a lo largo de una cara normal a d (en el orden d, d+1, d+2 del solver)


def clave(ijk):
    """Un entero por posición (21 bits por dirección; el +1 admite la vecina de índice −1)."""
    q = np.asarray(ijk, np.int64) + 1
    return (q[..., 0] << 42) | (q[..., 1] << 21) | q[..., 2]


class Indice:
    """Encuentra la hoja que está en (nivel, i, j, k), o −1."""

    def __init__(self, nivel, ijk):
        self.t = {}
        for l in np.unique(nivel):
            q = np.flatnonzero(nivel == l)
            c = clave(ijk[q])
            o = np.argsort(c)
            self.t[int(l)] = (c[o], q[o])
        self.niveles = sorted(self.t)

    def en(self, l, ijk):
        if l not in self.t:
            return np.full(len(ijk), -1, np.int64)
        c, q = self.t[l]
        k = clave(ijk)
        i = np.minimum(np.searchsorted(c, k), len(c) - 1)
        return np.where(c[i] == k, q[i], -1)

    def punto(self, x, H0):
        """Hoja que contiene cada punto x (en las unidades de H0, desde el origen de la malla), o −1."""
        out = np.full(len(x), -1, np.int64)
        for l in self.niveles:
            f = np.flatnonzero(out < 0)
            if len(f):
                out[f] = self.en(l, np.floor(x[f] / H0 * (1 << l)).astype(np.int64))
        return out


def morton(nivel, ijk):
    """Orden de las celdas que deja juntas en memoria a las que están juntas en el espacio."""
    L = int(nivel.max())
    q = (ijk.astype(np.int64) << (L - nivel.astype(np.int64))[:, None])
    c = np.zeros(len(q), np.int64)
    for b in range(21):
        for d in range(3):
            c |= ((q[:, d] >> b) & 1) << (3 * b + 2 - d)
    return np.argsort(c, kind="stable")


def equilibrar(partidas):
    """partidas[l]: posiciones (n, 3) de las celdas de nivel l que se parten. Añade las que hagan falta para la regla 2:1.
    Si una celda de nivel l se parte, sus 6 vecinas de nivel l tienen que existir: se parten las madres de esas vecinas."""
    niveles = sorted(partidas)
    out = {l: np.unique(partidas[l], axis=0) for l in niveles}
    for l in range(max(niveles), 0, -1):
        p = out.get(l)
        if p is None or not len(p):
            continue
        v = np.concatenate([p] + [p + s * np.eye(3, dtype=np.int64)[d] for d in range(3) for s in (-1, 1)])
        out[l - 1] = np.unique(np.concatenate([out.get(l - 1, np.zeros((0, 3), np.int64)), v >> 1]), axis=0)
    return out


def hijas(p):
    """Las 8 celdas en que se parte cada una."""
    o = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], np.int64)
    return (2 * p[:, None] + o[None]).reshape(-1, 3)


def caras(nivel, ijk, ind=None):
    """Caras de la malla, una lista por dirección. Cada cara: celda del lado − (L) y del lado + (R), −1 si es pared u otro borde;
    lf, el nivel de la cara (el de la celda más fina); pos, su posición entera: plano a lo largo de d y lugar en las otras dos."""
    ind = ind or Indice(nivel, ijk)
    out = []
    for d in range(3):
        t1, t2 = T12[d]
        e = np.zeros(3, np.int64); e[d] = 1
        Ls, Rs, lf, pos = [], [], [], []

        def pon(L, R, l, p):
            Ls.append(L); Rs.append(R); lf.append(np.full(len(L), l, np.int8)); pos.append(p)
        for l in ind.niveles:
            c = ind.t[l][1]
            q = ijk[c].astype(np.int64)
            for s in (1, -1):
                nb = q + s * e
                ig = ind.en(l, nb)
                if s > 0:                                   # la vecina de igual tamaño se cuenta una sola vez
                    m = ig >= 0
                    pon(c[m], ig[m], l, nb[m])
                gr = np.where(ig < 0, ind.en(l - 1, nb >> 1), -1)
                m = gr >= 0
                pl = nb if s > 0 else q                     # el plano de la cara es el borde − de la celda del lado +
                pon(*((c[m], gr[m]) if s > 0 else (gr[m], c[m])), l, pl[m])
                r = np.flatnonzero((ig < 0) & (gr < 0))     # más finas del otro lado, o borde
                if not len(r):
                    continue
                sub = np.stack([2 * nb[r] + (0 if s > 0 else 1) * e + a * np.eye(3, dtype=np.int64)[t1] + b * np.eye(3, dtype=np.int64)[t2]
                                for a in (0, 1) for b in (0, 1)], 1)
                hay = ind.en(l + 1, sub.reshape(-1, 3)).reshape(-1, 4) >= 0
                alguna = hay.any(1)
                b = r[~alguna]
                men = np.full(len(b), -1, np.int64)
                pon(*((c[b], men) if s > 0 else (men, c[b])), l, pl[b])
                i, j = np.nonzero(alguna[:, None] & ~hay)   # el pedazo de una cara gruesa que da a metal
                p = sub[i, j].copy()
                if s < 0:
                    p[:, d] += 1
                men = np.full(len(i), -1, np.int64)
                pon(*((c[r[i]], men) if s > 0 else (men, c[r[i]])), l + 1, p)
        out.append(dict(L=np.concatenate(Ls), R=np.concatenate(Rs), lf=np.concatenate(lf), pos=np.concatenate(pos)))
    return out


def cierre(F, areas, N):
    """Suma de las áreas abiertas de cada celda como vectores hacia afuera, (3, N). En un volumen cerrado todas las áreas suman cero, así que
    lo que falta es la pared: su vector hacia afuera del gas es −cierre."""
    S = np.zeros((3, N))
    for d, (C, a) in enumerate(zip(F, areas)):
        for c, sg in ((C["L"], 1.0), (C["R"], -1.0)):
            m = c >= 0
            S[d] += np.bincount(c[m], weights=sg * a[m], minlength=N)
    return S


def _por_celda(de, N):
    """De la lista «cara → celda» a «celda → primera cara» y las que sobran (las celdas con 4 caras de un lado)."""
    f = np.flatnonzero(de >= 0)
    o = f[np.argsort(de[f], kind="stable")]
    c = de[o]
    prim = np.r_[True, c[1:] != c[:-1]] if len(c) else np.zeros(0, bool)
    una = np.full(N, -1, np.int64)
    una[c[prim]] = o[prim]
    return una, c[~prim], o[~prim]


def tablas(nivel, ijk, H0, F=None):
    """Todo lo que el solver necesita para recorrer la malla: por dirección, caras, vecinas, y qué hacer donde cambia el tamaño."""
    N = len(nivel)
    F = F or caras(nivel, ijk)
    h = H0 / (1 << nivel.astype(np.int64)).astype(float)
    out = []
    for d, C in enumerate(F):
        t = T12[d]
        L, R, lf = C["L"], C["R"], C["lf"]
        sf = H0 / (1 << lf.astype(np.int64)).astype(float)
        inter = (L >= 0) & (R >= 0)
        D = dict(L=L, R=R, lf=lf, A=sf * sf, dist=np.where(inter, 0.5 * (h[L] + h[R]), sf))
        x = C["pos"].astype(float) + 0.5
        x[:, d] = C["pos"][:, d]
        D["xf"] = x * sf[:, None]                          # centro de cada cara, desde el origen de la malla
        D["fhi"], D["xhi_c"], D["xhi_f"] = _por_celda(L, N)
        D["flo"], D["xlo_c"], D["xlo_f"] = _por_celda(R, N)
        for lado, f1, xc, xf, otra in (("lo", D["flo"], D["xlo_c"], D["xlo_f"], L), ("hi", D["fhi"], D["xhi_c"], D["xhi_f"], R)):
            v = otra[f1]
            borde = v < 0
            np.logical_or.at(borde, xc, otra[xf] < 0)      # con algo de pared de ese lado no hay pendiente
            cuantas = np.ones(N); np.add.at(cuantas, xc, 1.0)
            D["v" + lado] = np.where(borde, np.arange(N), v)
            D["c" + lado] = np.where(borde, 1.0, 1.0 / cuantas)
            D["r" + lado] = h / np.where(borde, h, 0.5 * (h + h[np.maximum(v, 0)]))      # h / distancia entre centros
            q = ~borde[xc]
            D[f"xv{lado}_c"], D[f"xv{lado}_v"] = xc[q], otra[xf[q]]
            f = np.flatnonzero(~borde & (nivel[np.maximum(v, 0)] < nivel))                # la vecina es más gruesa: su centro no está enfrente
            D["g" + lado] = f
            D["s" + lado] = 2.0 * (ijk[f][:, t] & 1) - 1.0
        for lado, c in (("L", L), ("R", R)):               # caras finas vistas desde la celda gruesa: su centro está corrido ±h/4
            q = np.flatnonzero(inter & (nivel[np.maximum(c, 0)] < lf))
            D["q" + lado] = q
            D["sq" + lado] = 2.0 * (C["pos"][q][:, t] & 1) - 1.0
        out.append(D)
    return out, h
