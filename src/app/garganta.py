"""Área de paso de la garganta: la del CAD contra la que quedó en la malla de cubos.

Por qué se mide. Con el motor en régimen sale lo que entra, y por la garganta (sónica) pasa ṁ = p_c·A_t/c*. Con el caudal dado, p_c = ṁ·c*/A_t:
si la escalera de cubos deja la garganta 17 % más chica, la presión de cámara sale 17 % más alta. Ese fue el error de una garganta de Ø14 mm con
celdas de 2 mm (128 mm² en lugar de 154); con celdas de 1 mm es de 1 %.

Cómo se mide. Un plano perpendicular al eje corta la superficie del gas en trocitos de contorno. La sección se barre con rectas paralelas, y sobre cada
una el gas está entre el cruce 1 y el 2, el 3 y el 4… (no hace falta que las caras del CAD estén bien orientadas). De esa sección solo cuenta lo que
está pegado a celdas de la malla: la holgura entre dos piezas o la ranura de un sello aparecen en el corte, pero por ahí no pasa gas.
"""
import numpy as np
from scipy import ndimage


def _segmentos(P, a, s):
    d = P @ a - s
    m = (d > 0).any(1) & (d <= 0).any(1)
    T, d = P[m], d[m]
    solo = np.where((d > 0).sum(1) == 1, np.argmax(d > 0, 1), np.argmax(d <= 0, 1))      # el vértice que quedó solo de su lado
    i = np.arange(len(T))
    v, dv = T[i, solo], d[i, solo]
    return [v + (T[i, (solo + k) % 3] - v) * (dv / (dv - d[i, (solo + k) % 3]))[:, None] for k in (1, 2)]


def seccion(P, a, s, lado_en, n):
    """Áreas en el plano x·a = s: (la del CAD por la que pasa gas, la de la malla). P: triángulos (T, 3, 3) medidos desde un punto del eje.
    lado_en(x): lado de la celda de gas que contiene cada punto, 0 si no hay. n: puntos por lado de la cuadrícula con que se mide."""
    p, q = _segmentos(P, a, s)
    if not len(p):
        return 0.0, 0.0, 0.0
    e1 = np.eye(3)[np.argmin(np.abs(a))]
    e1 = e1 - (e1 @ a) * a; e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    xp, yp, xq, yq = p @ e1, p @ e2, q @ e1, q @ e2
    x0, x1, y0, y1 = min(xp.min(), xq.min()), max(xp.max(), xq.max()), min(yp.min(), yq.min()), max(yp.max(), yq.max())
    dx = max(x1 - x0, y1 - y0) / n
    if dx <= 0:
        return 0.0, 0.0, 0.0
    x0, y0 = x0 - 0.06 * n * dx, y0 - 0.06 * n * dx                                       # margen: la escalera puede salirse del CAD
    nx, ny = int((x1 - x0) / dx + 0.06 * n) + 1, int((y1 - y0) / dx + 0.06 * n) + 1
    # cruces de cada trocito con las rectas y = y0 + (k + ½)·dx. k0 ≤ k < k1: un vértice compartido por dos trocitos cuenta una vez
    u, w = (yp - y0) / dx - 0.5, (yq - y0) / dx - 0.5
    k0, k1 = np.ceil(np.minimum(u, w)).astype(int), np.ceil(np.maximum(u, w)).astype(int)
    c = np.repeat(np.arange(len(u)), k1 - k0)
    k = k0[c] + np.arange(len(c)) - np.repeat(np.cumsum(k1 - k0) - (k1 - k0), k1 - k0)
    x = xp[c] + (xq[c] - xp[c]) * (k - u[c]) / (w[c] - u[c])
    cruces = np.zeros((ny, nx + 1), int)
    np.add.at(cruces, (k, np.clip(np.ceil((x - x0) / dx - 0.5).astype(int), 0, nx)), 1)
    cad = np.cumsum(cruces, 1)[:, :nx] % 2 == 1
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * dx, y0 + (np.arange(ny) + 0.5) * dx)
    lado = lado_en(s * a + X.reshape(-1, 1) * e1 + Y.reshape(-1, 1) * e2).reshape(ny, nx)
    malla = lado > 0
    if not malla.any():
        return 0.0, 0.0, 0.0
    h = float(lado.max())
    cerca = ndimage.distance_transform_edt(~malla) * dx <= h
    return float((cad & cerca).sum() * dx * dx), float(malla.sum() * dx * dx), h


def medir(P, tag_tri, lista, sec, lado_en, n=160):
    """La sección más chica por la que sale el gas: dict(s, area_cad, area, h, zona) en mm, o None si no hay eje, salida o estrechamiento.

    Desde la salida se camina hacia adentro guardando la menor sección vista, hasta que vuelve a crecer a 1.5 veces esa: ahí ya es la cámara."""
    eje, rec = sec.get("eje"), sec.get("recinto") or {}
    if not eje or not sec.get("semilla"):
        return None
    o, a = np.array(eje["o"], float), np.array(eje["a"], float)
    Po = P - o
    st = Po @ a
    boca = next((t for t in sec.get("tapas", []) if t["id"] == rec.get("desde")), None) if rec.get("on") else None
    sale = np.isin(tag_tri, [k for k, c in enumerate(lista, start=1) if c["t"] == "out"])
    if boca is None and not sale.any():
        return None
    s0 = float((np.array(boca["centro"], float) - o) @ a) if boca is not None else float(st[sale].mean())
    fin = float(st.min() if (np.array(sec["semilla"], float) - o) @ a < s0 else st.max())
    N = 200
    ds = (fin - s0) / N
    if abs(ds) < 1e-9:
        return None
    en = lambda x: lado_en(x + o)
    A, S = [], []
    for k in range(N):
        s = s0 + (k + 0.3) * ds
        c, m, _ = seccion(Po, a, s, en, n)
        if m <= 0:
            continue
        A.append(c); S.append(s)
        if c > 1.5 * min(A):
            break
    else:
        return None                                                          # nunca se ensancha: no hay garganta
    if len(A) < 2:
        return None
    A, S = np.array(A), np.array(S)
    q = S[A < 1.5 * A.min()]
    s_g = float(np.median(S[A <= 1.02 * A.min()]))                           # si la garganta tiene un tramo recto, a la mitad
    c, m, h = seccion(Po, a, s_g, en, 1000)
    if c <= 0:
        return None
    return dict(s=round(s_g, 2), area_cad=round(c, 2), area=round(m, 2), h=h, zona=[float(q.min()), float(q.max())])
