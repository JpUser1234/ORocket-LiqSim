"""Vistas del modelo genérico para la interfaz: sólido cortado a la mitad y volumen de gas, con caras clicables.

Mismo rasterizador que vista_step.py (z-buffer en numpy, luz de Gouraud, aristas por cambio de cara), pero sin
piezas: recibe mallas sueltas con un id cada una (el tag de la cara del sólido, o 'tapa:i'). Varias mallas con el
mismo id forman una sola región clicable.

Salida: renders/geometria/{solido,gas}.png y resultados/geometria_modelo_vistas.json con la imagen (data URI)
y la silueta SVG de cada cara visible.
"""
import base64
import io
import json
import math
import pathlib
import sys

import gmsh
import numpy as np
from contourpy import contour_generator
from matplotlib.path import Path as MPath
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import leer_step as L  # noqa: E402
import modelo as Mo  # noqa: E402
import vista_step as VS  # noqa: E402

SS = VS.SS
RAIZ = L.RAIZ


def _disco(centro, normal, radio, n=72):
    n_ = L._unit(normal)
    u = L._unit(np.cross(n_, [1.0, 0, 0] if abs(n_[0]) < 0.9 else [0, 1.0, 0]))
    v = np.cross(n_, u)
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    P = np.vstack([centro, centro + radio * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v))])
    T = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
    return P, T


def render(mallas, eje, theta_c, yaw, pitch, W, H, nombre, tintes, secciones=(), cortar=True, margen=20, tinte_corte=(0.16, 0.22, 0.28),
           raya_corte=(0.30, 0.40, 0.48), marcas=()):
    o, a, e1, e2 = eje["o"], eje["a"], eje["e1"], eje["e2"]
    Rz = VS._rot_z(math.radians(90.0 - theta_c))          # el plano de corte θ_c pasa a ser x = 0
    Rc, Uc, Vc = VS._camara(yaw, pitch)
    luz = L._unit(0.45 * Vc + 0.6 * Uc + 0.3 * Rc)
    luz2 = L._unit(0.6 * Vc - 0.3 * Uc - 0.5 * Rc)

    def marco(P):
        d = np.asarray(P) - o
        return np.column_stack([d @ e1, d @ e2, d @ a]) @ Rz.T

    def proyectar(P):
        return np.column_stack([P @ Rc, -(P @ Uc), -(P @ Vc)])

    def intensidad(Nn):
        Nn = np.where((Nn @ Vc)[..., None] < 0, -Nn, Nn)
        h = L._unit(luz + Vc)
        return 0.22 + 0.62 * np.clip(Nn @ luz, 0, 1) + 0.18 * np.clip(Nn @ luz2, 0, 1) + 0.35 * np.clip(Nn @ h, 0, 1) ** 40

    ids, TRI, INT, IDS = [], [], [], []
    for m in mallas:
        if not len(m["T"]):
            continue
        V = marco(m["V"])
        N = VS._normales_vertice(V, m["T"])
        if cortar:
            tri, nor = VS._recortar(V, N, m["T"])
        else:
            tri, nor = V[m["T"]], N[m["T"]]
        if not len(tri):
            continue
        if m["id"] not in ids:
            ids.append(m["id"])
        j = ids.index(m["id"])
        TRI.append(tri); INT.append(intensidad(nor)); IDS.append(np.full(len(tri), j))
    TRI = np.concatenate(TRI); INT = np.concatenate(INT); IDS = np.concatenate(IDS)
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
    VS._rasterizar(S, INT, IDS, W2, H2, zbuf, ibuf, idbuf)
    # tapas de corte: lazos (s, r) en θ_c (y > 0) y θ_c + 180° (y < 0), rellenos con la regla par-impar
    yy, xx = np.mgrid[0:H2, 0:W2]
    for signo, lazos in secciones:
        segs = [pantalla(np.column_stack([np.zeros(len(sr)), signo * sr[:, 1], sr[:, 0]]))[:, :2] for sr in lazos]
        for lz in VS._unir(segs):
            path = MPath(lz)
            bx0, by0 = np.maximum(np.floor(lz.min(0)).astype(int), 0)
            bx1, by1 = np.minimum(np.ceil(lz.max(0)).astype(int), [W2 - 1, H2 - 1])
            if bx1 <= bx0 or by1 <= by0:
                continue
            sub = np.column_stack([(xx[by0:by1 + 1, bx0:bx1 + 1] + 0.5).ravel(), (yy[by0:by1 + 1, bx0:bx1 + 1] + 0.5).ravel()])
            msk = path.contains_points(sub).reshape(by1 - by0 + 1, bx1 - bx0 + 1)
            sx = (sub[:, 0] / SS - ox) / esc
            sy = (sub[:, 1] / SS - oy) / esc
            YZ = np.linalg.solve(np.array([[Rc[1], Rc[2]], [-Uc[1], -Uc[2]]]), np.vstack([sx, sy]))
            d = (-(YZ[0] * Vc[1] + YZ[1] * Vc[2])).reshape(msk.shape) - 1e-3
            zs = zbuf[by0:by1 + 1, bx0:bx1 + 1]
            mm = msk & (d < zs)
            zs[mm] = d[mm]
            idbuf[by0:by1 + 1, bx0:bx1 + 1][mm] = -2
    tinte = np.zeros((H2, W2, 3))
    for j, i in enumerate(ids):
        tinte[idbuf == j] = tintes(i)
    capa = idbuf == -2
    raya = ((xx + yy) // 5) % 3 == 0
    tinte[capa] = tinte_corte
    tinte[capa & raya] = raya_corte
    rgb = np.clip(tinte * np.where(capa, 1.0, ibuf)[..., None], 0, 1)
    rgb[capa] = tinte[capa]
    borde = np.zeros((H2, W2), bool)
    borde[:, 1:] |= idbuf[:, 1:] != idbuf[:, :-1]
    borde[1:, :] |= idbuf[1:, :] != idbuf[:-1, :]
    fondo = idbuf == -1
    alfa = (~fondo).astype(float)
    rgb[borde & ~fondo] = rgb[borde & ~fondo] * 0.25 + 0.01
    sil = borde & fondo
    rgb[sil] = (0.02, 0.04, 0.06)
    alfa[sil] = 0.9
    pre = (rgb * alfa[..., None]).reshape(H, SS, W, SS, 3).mean((1, 3))
    al = alfa.reshape(H, SS, W, SS).mean((1, 3))
    col = np.where(al[..., None] > 0, pre / np.maximum(al[..., None], 1e-6), 0)
    im = Image.fromarray((np.dstack([col, al]) * 255).round().astype(np.uint8), "RGBA")
    dest = RAIZ / "renders" / "geometria"
    dest.mkdir(parents=True, exist_ok=True)
    im.save(dest / f"{nombre}.png", optimize=True)
    buf = io.BytesIO()
    im.quantize(colors=200, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(buf, "PNG", optimize=True)
    regiones = []
    for j, i in enumerate(ids):
        m = idbuf == j
        if m.sum() < 12:
            continue
        lineas = contour_generator(z=np.pad(m.astype(float), 1)).lines(0.5)
        partes = []
        for ln in lineas:
            if len(ln) < 4:
                continue
            q = VS._rdp((ln - 1 + 0.5) / SS, 0.45)
            if len(q) >= 3:
                partes.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in q) + "Z")
        if partes:
            regiones.append(dict(id=i, d="".join(partes)))
    pm = []
    for nombre_m, P in marcas:
        q = pantalla(marco(np.atleast_2d(P)))[0]
        pm.append(dict(n=nombre_m, x=round(float(q[0]) / SS, 1), y=round(float(q[1]) / SS, 1)))
    return dict(w=W, h=H, png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), bytes_png=len(buf.getvalue()),
                regiones=regiones, marcas=pm)


def main():
    D = Mo.main()
    M, G = D["M"], D["G"]
    eje = M["eje"]
    th = 37.5
    xyz, tri = M["xyz"], M["tri"]
    # sólido: cada cara con su malla, más las tapas como discos
    mallas = []
    for f in M["caras"]:
        T = tri[f["tag"]]
        if len(T):
            nod, Tl = np.unique(T.ravel(), return_inverse=True)
            mallas.append(dict(id=str(f["tag"]), V=xyz[nod], T=Tl.reshape(-1, 3)))
    for i, t in enumerate(D["tapas"]):
        P, T = _disco(t["centro"], t["normal"], t["radio"])
        mallas.append(dict(id=f"tapa:{i}", V=P, T=T))
    # corte del sólido para rellenar las caras de corte
    gmsh.model.setCurrent("modelo")
    vol = gmsh.model.getEntities(3)[0][1]
    s_rng = (min(f["s_rng"][0] for f in M["caras"]), max(f["s_rng"][1] for f in M["caras"]))
    r_max = max(f["r_rng"][1] for f in M["caras"])
    secs = []
    for signo, ang in ((1, th), (-1, th + 180.0)):
        sc = Mo.seccion_gas(vol, eje, ang, {}, s_rng, r_max)
        secs.append((signo, [t["sr"] for t in sc["tramos"]]))
    gris = (0.62, 0.70, 0.78)

    def tinte_sol(i):
        return (0.30, 0.86, 1.0) if i.startswith("tapa") else gris
    vs = render(mallas, eje, th, -24, 20, 1000, 420, "solido", tinte_sol, secs,
                marcas=[("semilla", D["semilla"])] + [(f"tapa:{i}", t["centro"]) for i, t in enumerate(D["tapas"])])
    print(f"sólido: {len(vs['regiones'])} caras visibles · PNG {vs['bytes_png'] // 1024} KB")
    # gas: entero, visto desde fuera
    mg = []
    for t, T in G["tri"].items():
        if len(T):
            nod, Tl = np.unique(T.ravel(), return_inverse=True)
            mg.append(dict(id=D["ident"].get(t) or f"g{t}", V=G["xyz"][nod], T=Tl.reshape(-1, 3)))

    def tinte_gas(i):
        return (0.30, 0.86, 1.0) if i.startswith("tapa") else (0.55, 0.78, 0.88)
    vg = render(mg, eje, th, -24, 20, 1000, 420, "gas", tinte_gas, cortar=False)
    print(f"gas: {len(vg['regiones'])} caras visibles · PNG {vg['bytes_png'] // 1024} KB")
    (RAIZ / "resultados" / "geometria_modelo_vistas.json").write_text(json.dumps(dict(solido=vs, gas=vg), ensure_ascii=False))
    print("escrito resultados/geometria_modelo_vistas.json")


if __name__ == "__main__":
    main()
