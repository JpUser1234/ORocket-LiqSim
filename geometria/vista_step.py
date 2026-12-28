"""Vistas en corte de las piezas del STEP, con cada cara recortable para seleccionarla en la interfaz.

La interfaz necesita dos cosas: una imagen que se entienda (la pieza cortada a la mitad, sombreada) y,
encima, la silueta exacta de cada cara para poder hacer clic en ella. Las dos salen del mismo cálculo:

1. Teselado. leer_step ya trianguló cada cara (gmsh). Aquí se pasa al marco del ensamble (z axial).
2. Corte a la mitad. Se quita la mitad del lado de la cámara de fotos (x > 0, tras girar para que el plano
   de corte sea x = 0). Los triángulos que cruzan el plano se recortan (Sutherland–Hodgman) y la cara de
   corte se rellena con la sección meridiana de cada pieza, rayada como en un plano de taller.
3. Z-buffer. Cada triángulo se proyecta (vista ortográfica girada) y, píxel a píxel, gana el más cercano.
   Se guardan tres capas: profundidad, intensidad (luz difusa con normales suavizadas por cara) y el número
   de cara. Se trabaja al doble de resolución y se promedia 2×2 para suavizar bordes.
4. Siluetas. De la capa "número de cara" sale, para cada cara, su región visible: un contorno (contourpy,
   nivel 0.5 de la máscara de esa cara). Como cada píxel pertenece a una sola cara, las regiones no se pisan
   y no hace falta ordenar nada en la interfaz: cada una es un <path> que se puede pinchar.

Uso:  python geometria/vista_step.py   → renders/geometria/*.png + resultados/geometria_vistas.json
"""
import base64
import io
import json
import math
import pathlib
import sys

import numpy as np
from contourpy import contour_generator
from matplotlib.path import Path as MPath
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import leer_step as L  # noqa: E402

RAIZ = L.RAIZ
SS = 2   # sobremuestreo


def _rot_z(phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _camara(yaw_deg, pitch_deg, vertical=False):
    """Base de pantalla: R (derecha), U (arriba), V (hacia la cámara).

    Horizontal: z axial → pantalla a la izquierda (inyector a la izquierda, salida a la derecha).
    Vertical: z axial → arriba (para el inyector: la cara que mira a la cámara queda abajo).
    """
    if vertical:
        R0, U0, V0 = np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    else:
        R0, U0, V0 = np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    V1 = math.cos(y) * V0 + math.sin(y) * R0
    R1 = math.cos(y) * R0 - math.sin(y) * V0
    V2 = math.cos(p) * V1 + math.sin(p) * U0
    U2 = math.cos(p) * U0 - math.sin(p) * V1
    return R1, U2, V2


def _normales_vertice(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], n)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N


def _recortar(V, N, T):
    """Quita x > 0. Devuelve triángulos (n, 3, 3) y normales (n, 3, 3)."""
    X = V[:, 0]
    dentro = X <= 0
    tris, nors = [], []
    todo = dentro[T].all(1)
    tris.append(V[T[todo]])
    nors.append(N[T[todo]])
    for t in T[~todo & dentro[T].any(1)]:
        poly, pn = [], []
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            if dentro[a]:
                poly.append(V[a]); pn.append(N[a])
            if dentro[a] != dentro[b]:
                w = X[a] / (X[a] - X[b])
                poly.append(V[a] + w * (V[b] - V[a])); pn.append(N[a] + w * (N[b] - N[a]))
        for i in range(1, len(poly) - 1):
            tris.append(np.array([[poly[0], poly[i], poly[i + 1]]]))
            nors.append(np.array([[pn[0], pn[i], pn[i + 1]]]))
    return np.concatenate(tris), np.concatenate(nors)


def _rasterizar(TRI, INT, IDS, W, H, zbuf, ibuf, idbuf):
    for k in range(len(TRI)):
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = TRI[k]
        xa, xb = int(max(0, math.floor(min(x0, x1, x2)))), int(min(W - 1, math.ceil(max(x0, x1, x2))))
        ya, yb = int(max(0, math.floor(min(y0, y1, y2)))), int(min(H - 1, math.ceil(max(y0, y1, y2))))
        if xb < xa or yb < ya:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        xs = np.arange(xa, xb + 1) + 0.5
        ys = np.arange(ya, yb + 1)[:, None] + 0.5
        w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) / area
        w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) / area
        w2 = 1.0 - w0 - w1
        dentro = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not dentro.any():
            continue
        z = w0 * z0 + w1 * z1 + w2 * z2
        sub = zbuf[ya:yb + 1, xa:xb + 1]
        m = dentro & (z < sub)
        if not m.any():
            continue
        i0, i1, i2 = INT[k]
        sub[m] = z[m]
        ibuf[ya:yb + 1, xa:xb + 1][m] = (w0 * i0 + w1 * i1 + w2 * i2)[m]
        idbuf[ya:yb + 1, xa:xb + 1][m] = IDS[k]


def _rdp(P, eps):
    if len(P) < 4:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    Lab = np.hypot(*ab)
    q = P - a
    d = np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / Lab if Lab > 1e-9 else np.hypot(q[:, 0], q[:, 1])
    k = int(np.argmax(d))
    if d[k] > eps:
        return np.vstack([_rdp(P[:k + 1], eps)[:-1], _rdp(P[k:], eps)])
    return np.vstack([a, b])


def vista(piezas, indices, theta_corte, yaw, pitch, W, H, nombre, tintes, margen=24, vertical=False):
    """Renderiza las piezas `indices` (ya ensambladas, con p['dz']) cortadas por el plano meridiano θ."""
    base = piezas[indices[0]]
    o = np.array(base["eje"]["punto"]); a = np.array(base["eje"]["dir"])
    e1 = np.array(base["eje"]["e1"]); e2 = np.array(base["eje"]["e2"])
    Rz = _rot_z(math.radians(90.0 - theta_corte))       # el plano de corte pasa a ser x = 0
    Rc, Uc, Vc = _camara(yaw, pitch, vertical)
    luz = L._unit(0.45 * Vc + 0.6 * Uc + 0.3 * Rc)
    luz2 = L._unit(0.6 * Vc - 0.3 * Uc - 0.5 * Rc)
    ids = []                       # (pieza, cara)
    TRI, INT, IDS = [], [], []

    def a_ensamble(P, dz):
        d = P - o
        Q = np.column_stack([d @ e1, d @ e2, d @ a + dz])
        return Q @ Rz.T

    def proyectar(P):
        return np.column_stack([P @ Rc, -(P @ Uc), -(P @ Vc)])

    def intensidad(Nn):
        Nn = np.where((Nn @ Vc)[..., None] < 0, -Nn, Nn)     # luz de dos caras: la normal mira a la cámara
        dif = np.clip(Nn @ luz, 0, 1)
        dif2 = np.clip(Nn @ luz2, 0, 1)
        h = L._unit(luz + Vc)
        esp = np.clip(Nn @ h, 0, 1) ** 40
        return 0.22 + 0.62 * dif + 0.18 * dif2 + 0.35 * esp

    caps = []
    for k in indices:
        p = piezas[k]
        tes = p["teselado"]
        for f in p["caras"]:
            T = tes["tri"][f["tag"]]
            if not len(T):
                continue
            nodos, Tl = np.unique(T.ravel(), return_inverse=True)
            Tl = Tl.reshape(-1, 3)
            V = a_ensamble(tes["xyz"][nodos], p["dz"])
            N = _normales_vertice(V, Tl)
            tri, nor = _recortar(V, N, Tl)
            if not len(tri):
                continue
            ids.append((k, f["tag"]))
            TRI.append(tri); INT.append(intensidad(nor)); IDS.append(np.full(len(tri), len(ids) - 1))
        # tapas de corte: sección meridiana en θ y θ + 180°
        for signo, th in ((1, theta_corte), (-1, (theta_corte + 180.0) % 360.0)):
            sec = L.seccion(p["ruta"], o, a, e1, e2, th, *p["s_rng"], p["r_max"], p["caras"])
            caps.append(dict(k=k, signo=signo, tramos=sec["tramos"]))
    TRI = np.concatenate(TRI); INT = np.concatenate(INT); IDS = np.concatenate(IDS)
    # encuadre: proyección de todo lo visible + tapas
    P2 = proyectar(TRI.reshape(-1, 3))
    x0, x1 = P2[:, 0].min(), P2[:, 0].max()
    y0, y1 = P2[:, 1].min(), P2[:, 1].max()
    esc = min((W - 2 * margen) / (x1 - x0), (H - 2 * margen) / (y1 - y0))
    W2, H2 = W * SS, H * SS
    ox = (W - esc * (x1 - x0)) / 2 - esc * x0
    oy = (H - esc * (y1 - y0)) / 2 - esc * y0

    def pantalla(P):
        Q = proyectar(P)
        return np.column_stack([(Q[:, 0] * esc + ox) * SS, (Q[:, 1] * esc + oy) * SS, Q[:, 2]])

    S = pantalla(TRI.reshape(-1, 3)).reshape(-1, 3, 3)
    zbuf = np.full((H2, W2), np.inf)
    ibuf = np.zeros((H2, W2))
    idbuf = np.full((H2, W2), -1, int)
    _rasterizar(S, INT, IDS, W2, H2, zbuf, ibuf, idbuf)
    # tapas: polígonos en el plano x = 0, rellenos con la regla par-impar a partir de los tramos de la sección
    yy, xx = np.mgrid[0:H2, 0:W2]
    pix = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
    # profundidad en el plano x = 0: P = (0, Y, Z) → pantalla lineal en (Y, Z)
    A = np.array([[Uc[1], Uc[2]], [Rc[1], Rc[2]]])
    for c in caps:
        segs = []
        for t in c["tramos"]:
            sr = t["sr"]
            P = np.column_stack([np.zeros(len(sr)), c["signo"] * sr[:, 1], sr[:, 0] + piezas[c["k"]]["dz"]])
            segs.append(pantalla(P)[:, :2])
        if not segs:
            continue
        # unir tramos en lazos por cercanía de extremos
        lazos = _unir(segs)
        for lz in lazos:
            path = MPath(lz)
            bx0, by0 = np.floor(lz.min(0)).astype(int)
            bx1, by1 = np.ceil(lz.max(0)).astype(int)
            bx0, by0 = max(bx0, 0), max(by0, 0)
            bx1, by1 = min(bx1, W2 - 1), min(by1, H2 - 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            sub = np.column_stack([(xx[by0:by1 + 1, bx0:bx1 + 1] + 0.5).ravel(), (yy[by0:by1 + 1, bx0:bx1 + 1] + 0.5).ravel()])
            m = path.contains_points(sub).reshape(by1 - by0 + 1, bx1 - bx0 + 1)
            # profundidad: resolver (Y, Z) desde la pantalla y d = −P·V
            sx = (sub[:, 0] / SS - ox) / esc
            sy = (sub[:, 1] / SS - oy) / esc
            YZ = np.linalg.solve(np.array([[Rc[1], Rc[2]], [-Uc[1], -Uc[2]]]), np.vstack([sx, sy]))
            d = -(YZ[0] * Vc[1] + YZ[1] * Vc[2])
            d = d.reshape(m.shape) - 1e-3
            zs = zbuf[by0:by1 + 1, bx0:bx1 + 1]
            mm = m & (d < zs)
            zs[mm] = d[mm]
            ib = ibuf[by0:by1 + 1, bx0:bx1 + 1]
            ib[mm] = 0.55
            idb = idbuf[by0:by1 + 1, bx0:bx1 + 1]
            idb[mm] = -2 - c["k"]
    # color
    tinte = np.zeros((H2, W2, 3))
    for j, (k, tag) in enumerate(ids):
        m = idbuf == j
        if m.any():
            tinte[m] = tintes[k]
    capa = idbuf <= -2
    raya = ((xx + yy) // 5) % 3 == 0
    tinte[capa] = (0.16, 0.22, 0.28)
    tinte[capa & raya] = (0.30, 0.40, 0.48)
    rgb = np.clip(tinte * np.where(capa, 1.0, ibuf)[..., None], 0, 1)
    rgb[capa] = tinte[capa]
    # aristas: cambio de cara entre píxeles vecinos
    borde = np.zeros((H2, W2), bool)
    borde[:, 1:] |= idbuf[:, 1:] != idbuf[:, :-1]
    borde[1:, :] |= idbuf[1:, :] != idbuf[:-1, :]
    fondo = idbuf == -1
    alfa = (~fondo).astype(float)
    rgb[borde & ~fondo] = rgb[borde & ~fondo] * 0.25 + 0.01
    sil = borde & fondo
    rgb[sil] = (0.02, 0.04, 0.06)
    alfa[sil] = 0.9
    # reducir 2×2 con alfa premultiplicado
    pre = rgb * alfa[..., None]
    pre = pre.reshape(H, SS, W, SS, 3).mean((1, 3))
    al = alfa.reshape(H, SS, W, SS).mean((1, 3))
    col = np.where(al[..., None] > 0, pre / np.maximum(al[..., None], 1e-6), 0)
    img = np.dstack([col, al])
    im = Image.fromarray((img * 255).round().astype(np.uint8), "RGBA")
    dest = RAIZ / "renders" / "geometria"
    dest.mkdir(parents=True, exist_ok=True)
    im.save(dest / f"{nombre}.png", optimize=True)
    buf = io.BytesIO()
    im.quantize(colors=200, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(buf, "PNG", optimize=True)
    # siluetas de cada cara
    regiones = []
    for j, (k, tag) in enumerate(ids):
        m = idbuf == j
        n_px = int(m.sum())
        if n_px < 12:
            continue
        mp = np.pad(m.astype(float), 1)
        lineas = contour_generator(z=mp).lines(0.5)
        partes = []
        for ln in lineas:
            if len(ln) < 4:
                continue
            q = (ln - 1 + 0.5) / SS                 # índices del borde → coordenadas de 1×
            q = _rdp(q, 0.45)
            if len(q) < 3:
                continue
            partes.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in q) + "Z")
        if partes:
            ys_, xs_ = np.nonzero(m)
            regiones.append(dict(id=f"{k}:{tag}", d="".join(partes), px=n_px // (SS * SS),
                                 cx=round(float(xs_.mean()) / SS, 1), cy=round(float(ys_.mean()) / SS, 1)))
    return dict(nombre=nombre, w=W, h=H, png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                bytes_png=len(buf.getvalue()), regiones=regiones)


def _unir(segs, tol=0.75):
    """Encadena tramos sueltos en lazos cerrados (por cercanía de extremos)."""
    restantes = [s.copy() for s in segs]
    lazos = []
    while restantes:
        cur = restantes.pop(0)
        cambio = True
        while cambio and restantes:
            cambio = False
            for i, s in enumerate(restantes):
                if np.hypot(*(s[0] - cur[-1])) < tol:
                    cur = np.vstack([cur, s[1:]]); restantes.pop(i); cambio = True; break
                if np.hypot(*(s[-1] - cur[-1])) < tol:
                    cur = np.vstack([cur, s[::-1][1:]]); restantes.pop(i); cambio = True; break
        lazos.append(cur)
    return lazos


def main():
    out, piezas = L.analizar()
    tintes = {0: (0.66, 0.74, 0.80), 1: (0.56, 0.64, 0.72), 2: (0.80, 0.60, 0.42), 3: (0.62, 0.70, 0.78)}
    v1 = vista(piezas, [0, 1, 2], piezas[0]["theta_limpio"], yaw=-24, pitch=20, W=1000, H=420, nombre="recamara_corte", tintes=tintes)
    iny = piezas[3]
    v2 = vista(piezas, [3], iny["theta_agujeros"] if iny["theta_agujeros"] is not None else iny["theta_limpio"],
               yaw=-28, pitch=-32, W=1000, H=420, nombre="inyector_corte", tintes=tintes, vertical=True)
    vistas = dict(recamara=v1, inyector=v2)
    (RAIZ / "resultados" / "geometria_vistas.json").write_text(json.dumps(vistas, ensure_ascii=False))
    for v in (v1, v2):
        print(f"{v['nombre']}: {len(v['regiones'])} caras visibles, PNG {v['bytes_png'] / 1024:.0f} KB, "
              f"trazos {sum(len(r['d']) for r in v['regiones']) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
