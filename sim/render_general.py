"""Videos del gas o de la pared sobre la geometría importada, con ParaView.

    python sim/render_general.py --proyecto proyectos/X --que gas2d|gas3d|gascuna|pared [--campo T|p|M|Y]
                                                   [--segundos 8] [--alto 1080] [--sin-orbita]
    -> proyectos/X/render/<nombre>.mp4 (para compartir), .webm (el que se ve en la ventana) y .png (portada)

QUÉ SE VE
  El motor con un cuarto quitado. En los dos planos del corte, el campo del gas; el metal cortado, en gris (o con su
  temperatura, si el video es de la pared).
  · gas2d: el corte (s, r) del CFD axisimétrico se pone igual en los dos planos. Si la corrida es un corte plano, se quita media
    pieza y el campo va en el plano en el que se calculó.
  · gas3d: los cuadros del CFD 3D guardan dos cortes perpendiculares que contienen al eje: cada plano enseña la mitad del suyo.
  · gascuna: un plano pasa por el centro de la cuña y el otro por el centro o el borde de una de sus repeticiones, lo más cerca
    posible de 90° (en una cuña de 120° los hay cada 60°: se quita un trozo de 120° en vez de un cuarto).
  · pared: temperatura de la superficie y del interior del metal.
  El aire en calma del recinto se deja transparente (Mach < 0.1, T < 330 K, presión a menos de 5 % de la ambiente…).

QUÉ INSTANTE ES CADA CUADRO
  El tiempo del video avanza parejo. Gas: se enseña el instante guardado más cercano, sin mezclar dos (mezclar dos posiciones
  de un choque dibujaría dos choques). Pared: se interpola entre cuadros, porque la temperatura cambia suavemente.

La escena está en render_escena.py: ParaView trae su propio Python (pvpython), sin los paquetes de este.
"""
import argparse
import json
import math
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parent
for d in (RAIZ, AQUI, RAIZ / "combustion", RAIZ / "geometria"):
    sys.path.insert(0, str(d))
import numpy as np  # noqa: E402

import entradas as E  # noqa: E402
import cuadros  # noqa: E402
from programa.idioma import T as tr, TM as tr_msg  # noqa: E402
from programa.trabajos import progreso  # noqa: E402

PSI = 6894.757293168
CAMPOS = {"T": ("Temperatura del gas [K]", "inferno"), "p": ("Presión [psi]", "viridis"), "M": ("Número de Mach", "plasma"), "Y": ("Fracción de productos", "cividis"), "G": ("Velocidad de giro [m/s]", "coolwarm")}
CLAVE = {"T": "T", "p": "p", "M": "M", "Y": "Yp", "G": "ut"}
QUIETO = {"T": "aire a menos de 330 K: transparente", "p": "aire a ±5 % de la ambiente: transparente", "M": "aire casi quieto (Mach < 0.1): transparente", "Y": "sin productos (< 2 %): transparente", "G": "aire que casi no gira (< 1 m/s): transparente"}


SAL_CFD = {2: "cfd", 3: "cfd3d", "cuna": "cfdcuna"}
MALLA_CFD = {2: "malla_2d.npz", 3: "malla_3d.npz", "cuna": "malla_cuna.npz"}


def marco(carpeta, dim, plano=None):
    """Sistema local: origen, X hacia la salida y las dos direcciones del corte (mm).
    plano: {theta, desfase} de un 2D de corte plano; entonces Y va por ese plano y el corte es el plano entero."""
    import cfd_general as G2
    malla, sec = G2.origen(carpeta, carpeta / SAL_CFD[dim], MALLA_CFD[dim])
    J = json.loads((sec / "gas_seccion.json").read_text()) if (sec / "gas_seccion.json").exists() else {}
    eje = J.get("eje")
    if eje:
        o, a = np.array(eje["o"], float), np.array(eje["a"], float)
    else:
        if dim != 3:
            raise SystemExit("este modelo no tiene eje: solo se puede hacer el video de la Corrida 3D")
        m = np.load(malla)
        k = int(np.argmax(m["n"]))
        a = np.eye(3)[k]
        fl = np.unpackbits(m["fluido"], count=int(np.prod(m["n"]))).reshape(m["n"]).astype(bool)
        o = m["lo"] + (np.argwhere(fl).mean(0).astype(int) + 0.5) * float(m["h"])
    # la salida a la derecha: hacia donde están las tapas de los grupos de salida
    est = json.loads((carpeta / "proyecto.json").read_text()) if (carpeta / "proyecto.json").exists() else {}
    s_de = {"tapa:" + t["id"]: float((np.array(t["centro"]) - o) @ a) for t in est.get("tapas") or [] if t.get("centro")}
    sal = [s_de[c] for g in est.get("grupos") or [] if g.get("t") == "out" for c in g.get("caras", []) if c in s_de]
    ent = [s_de[c] for g in est.get("grupos") or [] if str(g.get("t")).startswith("in") for c in g.get("caras", []) if c in s_de]
    X = a if sal and ent and np.mean(sal) > np.mean(ent) else -a
    if plano:
        from leer_step import _marco
        e1, e2 = _marco(a)
        th = np.radians(plano["theta"])
        er = np.cos(th) * e1 + np.sin(th) * e2
        return o + plano["desfase"] * np.cross(a, er), np.stack([X, er, np.cross(X, er)])
    if dim == "cuna":                                          # Y por el centro de la cuña
        m = np.load(malla)
        er = np.array([math.cos(float(m["th_ref"])), math.sin(float(m["th_ref"]))]) @ m["base"][1:]
        return o, np.stack([X, er, np.cross(X, er)])
    k = int(np.argmax(np.abs(a)))
    u0 = np.eye(3)[(k + 1) % 3]
    u0 = u0 - (u0 @ X) * X
    u0 /= np.linalg.norm(u0)
    return o, np.stack([X, u0, np.cross(X, u0)])                       # filas: X, Y, Z locales


def metal(carpeta, o, B, h_vista, plano=False, giro=90.0):
    """Superficie del metal sin el cuarto quitado (o sin la mitad, en un corte plano), y qué puntos de cada semiplano son metal."""
    from programa.mallador import dentro_de
    import termico_general as T
    cu = T.cuerpos_step(carpeta / "modelo.step")
    tri = [T.vista_triangulos(P, h_vista) for _, _, P in cu]
    P = (np.vstack(tri).reshape(-1, 3) - o) @ B.T
    # los triángulos que cruzan el borde del cuarto se parten; los de adentro se quitan
    P = _partir(P.reshape(-1, 3, 3), 2)[0] if plano else quitar_cuarto(P.reshape(-1, 3, 3), giro)
    caja = np.array([P[..., 0].min(), P[..., 0].max(), np.linalg.norm(P[..., 1:], axis=-1).max()])
    hh = max((caja[1] - caja[0]) / 1500, 0.05)
    nx, nr = int(np.ceil((caja[1] - caja[0]) / hh)), int(np.ceil(caja[2] / hh))
    S = []
    for k in (0, 1):
        m = np.zeros((nx, nr), bool)
        for _, _, Q in cu:
            q = ((Q.reshape(-1, 3) - o) @ B.T).reshape(-1, 3, 3)
            if k == 1:
                q = q * np.array([1, -1, 1.0]) if plano else q[..., [0, 2, 1]] if giro == 90 else q @ _gira(giro).T
            m |= dentro_de(q + np.array([0, 0, 0.5 * hh + 1.7e-4]), np.array([caja[0], 0.0, 0.0]), hh, np.array([nx, nr, 1]))[:, :, 0]
        S.append(m)
    return P, S, (caja[0], caja[0] + nx * hh, 0.0, nr * hh), hh


def _gira(g):
    """Matriz que lleva el semiplano que está a g grados de Y (hacia Z) sobre Y."""
    c, s = math.cos(math.radians(g)), math.sin(math.radians(g))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def quitar_cuarto(T, giro=90.0):
    """Quita lo que cae en Y > 0, Z > 0, cortando los triángulos justo en los planos Y = 0 y Z = 0. Con otro giro, lo que cae
    entre el semiplano Y y el que está a ese ángulo."""
    if giro != 90:
        G = _gira(giro) * np.array([1, 1, -1.0])[:, None]       # la tercera coordenada: > 0 del lado que se quita
        fuera, resto = _partir(T @ G.T, 2)
        return np.vstack([fuera @ G, _partir(resto @ G, 2)[0]])
    fuera, resto = _partir(T, 1)               # fuera: Y ≤ 0
    z_neg, _ = _partir(resto, 2)               # de lo que tiene Y > 0, solo Z ≤ 0
    return np.vstack([fuera, z_neg])


def _partir(T, d):
    """Separa los triángulos por el plano x_d = 0: (los de x_d ≤ 0, los de x_d > 0)."""
    s = T[..., d]
    neg, pos = T[(s <= 0).all(1)], T[(s > 0).all(1)]
    C = T[~((s <= 0).all(1) | (s > 0).all(1))]
    if not len(C):
        return neg, pos
    s = C[..., d]
    # el vértice que queda solo a un lado va primero
    lado = s > 0
    solo = np.where(lado.sum(1) == 1, lado.argmax(1), (~lado).argmax(1))
    i = np.arange(len(C))
    a, b, c = C[i, solo], C[i, (solo + 1) % 3], C[i, (solo + 2) % 3]
    f = lambda p, q: p + (p[:, d] / (p[:, d] - q[:, d]))[:, None] * (q - p)
    ab, ac = f(a, b), f(a, c)
    uno = np.stack([a, ab, ac], 1)
    dos = np.vstack([np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])
    ap = a[:, d] > 0
    ap2 = np.concatenate([ap, ap])
    return np.vstack([neg, uno[~ap], dos[ap2]]), np.vstack([pos, uno[ap], dos[~ap2]])


def giro_cuna(k):
    """Ángulo entre los dos planos del corte: el múltiplo de media cuña más cercano a 90° (son los que guarda la corrida)."""
    medio = 180.0 / k
    return medio * max(1, round(90 / medio))


class Gas:
    """Campo del gas en los dos semiplanos del corte, para cada cuadro guardado."""

    def __init__(s, carpeta, dim, campo, o, B):
        import cfd_general as G2
        s.dim, s.campo = dim, campo
        s.sal = carpeta / SAL_CFD[dim]
        if not (s.sal / "serie.json").exists():
            raise SystemExit("no hay una corrida guardada de ese CFD en este proyecto")
        s.J = json.loads((s.sal / "serie.json").read_text())
        s.t = np.array(s.J["serie"]["t_ms"])
        s.n = len(s.t)
        if campo not in s.J["info"]["rangos"]:
            raise SystemExit("esta corrida no guardó la velocidad de giro: vuelve a correrla para hacer este video")
        s.rango = s.J["info"]["rangos"][campo]
        p_amb = E.OPERACION["p_amb_psi"]
        s.calma = {"T": lambda x: x < 330, "p": lambda x: np.abs(x / p_amb - 1) < 0.05, "M": lambda x: x < 0.1, "Y": lambda x: x < 0.02, "G": lambda x: np.abs(x) < 1}[campo]
        rv = E.RENDER["r_vista_mm"]
        if dim == 2:
            malla, sec = G2.origen(carpeta, s.sal, "malla_2d.npz")
            m = np.load(malla)
            fl, h, s0 = m["fluido"].astype(bool), float(m["h"]), float(m["s0"])
            eje = json.loads((sec / "gas_seccion.json").read_text())["eje"]
            sg = 1.0 if B[0] @ np.array(eje["a"]) > 0 else -1.0
            pl = G2.mascara_pluma(dict(s0=s0 * 1e-3, nx=fl.shape[0], h=h * 1e-3, fl=fl), sec)
            s.pl = np.zeros_like(fl) if pl is None else pl
            if "plano" in m:                                 # corte plano: el lado y > 0 y el lado y < 0, contados desde el eje
                j0 = int(round(-float(m["r0"]) / h))
                nr = min(max(j0, fl.shape[1] - j0), int(np.ceil(rv / h)))
                mitad = lambda A, v: [np.pad(z[:, :nr], ((0, 0), (0, max(0, nr - z.shape[1]))), constant_values=v)[::1 if sg > 0 else -1]
                                      for z in (A[:, max(j0, 0):], A[:, :max(j0, 0)][:, ::-1])]
                s.leer = lambda A: mitad(np.where(fl, A, np.nan), np.nan)
                s.plk = mitad(s.pl, False)
            else:
                nr = min(fl.shape[1], int(np.ceil(rv / h)))
                s.leer = lambda A: [np.where(fl, A, np.nan)[::1 if sg > 0 else -1, :nr]] * 2
                s.plk = [s.pl[::1 if sg > 0 else -1, :nr]] * 2
            x = sorted([sg * s0, sg * (s0 + fl.shape[0] * h)])
            s.caja = (x[0], x[1], 0.0, nr * h)
        elif dim == "cuna":
            import cfd_general_3d as G3
            import malla_cuna as MC
            malla, sec = G2.origen(carpeta, s.sal, "malla_cuna.npz")
            M = G3.cargar_cuna(carpeta, float(s.J["info"]["of"]), malla)
            C, img = M["cil"], G3.lamina(M)[0]
            pl, hm, nc = G3.mascara_pluma(M, sec), M["h"] * 1e3, len(M["ijk"])
            sg = 1.0 if B[0] @ C["base"][0] > 0 else -1.0
            x = sorted([sg * C["s0"] * 1e3, sg * (C["s0"] * 1e3 + M["n"][0] * hm)])
            nr = int(min(M["ijk"][:, 1].max() + 1, np.ceil(rv / hm)))
            s.caja = (x[0], x[1], 0.0, nr * hm)
            X, R = np.meshgrid(x[0] + (np.arange(M["n"][0]) + 0.5) * hm, (np.arange(nr) + 0.5) * hm, indexing="ij")
            m_img = img >= 0
            guardada = np.zeros(nc + 1, bool); guardada[img[m_img]] = True
            sitios = []
            for g in (0.0, math.radians(giro_cuna(C["k"]))):
                c = np.full(X.shape, nc)
                for e in (1e-6, -1e-6):                                    # el plano cae entre dos celdas: la guardada es una de ellas
                    q = (np.stack([X, R * math.cos(g + e), R * math.sin(g + e)], -1) @ B + o - C["o"] * 1e3) @ C["base"].T * 1e-3
                    d = MC.buscar(M["num"], C["nth"], C["s0"], M["h"], C["ang"], C["th0"], q[..., 0], q[..., 1], q[..., 2])
                    c = np.where(guardada[c], c, np.where(d >= 0, d, nc))
                sitios.append(c)

            def leer(A):
                v = np.full(nc + 1, np.nan)
                v[img[m_img]] = A[m_img]
                return [v[c] for c in sitios]
            s.leer = leer
            plv = np.zeros(nc + 1, bool)
            if pl is not None:
                plv[:nc] = pl
            s.plk = [plv[c] for c in sitios]
        else:
            import cfd_general_3d as G3
            malla, sec = G2.origen(carpeta, s.sal, "malla_3d.npz")
            if s.J["info"].get("adaptativa"):
                return s._arbol(G3, sec, o, B, rv)
            M = G3.cargar(carpeta, float(s.J["info"]["of"]), malla)
            img, _, _ = G3.lamina(M)
            hm = M["h"] * 1e3
            pl = G3.mascara_pluma(M, sec)
            lo = np.load(malla)["lo"]
            # esquinas de la caja de la malla en el sistema local
            q = (np.array(np.meshgrid(*[[lo[d], lo[d] + M["n"][d] * hm] for d in range(3)])).reshape(3, -1).T - o) @ B.T
            nx, nr = int(round((q[:, 0].max() - q[:, 0].min()) / hm)), int(min(np.ceil(np.abs(q[:, 1:]).max() / hm), np.ceil(rv / hm)))
            s.caja = (q[:, 0].min(), q[:, 0].min() + nx * hm, 0.0, nr * hm)
            X, R = np.meshgrid(s.caja[0] + (np.arange(nx) + 0.5) * hm, (np.arange(nr) + 0.5) * hm, indexing="ij")
            sitios = []
            en_corte = np.zeros(len(M["ijk"]) + 1, bool); en_corte[img[img >= 0]] = True
            for k in (0, 1):
                P0 = np.stack([X, R, 0 * R] if k == 0 else [X, 0 * R, R], -1)
                mejor = np.full(X.shape, len(M["ijk"]))
                for e in (1e-3, -1e-3):                                    # el plano cae entre dos celdas: la guardada es una de ellas
                    P = P0 + e * hm * np.array([0, 0, 1.0] if k == 0 else [0, 1.0, 0])
                    i = np.floor((P @ B + o - lo) / hm).astype(int)
                    ok = ((i >= 0) & (i < M["n"])).all(-1)
                    i = np.where(ok[..., None], i, 0)
                    c = np.where(ok, M["num"][i[..., 0], i[..., 1], i[..., 2]], -1)
                    c = np.where(c >= 0, c, len(M["ijk"]))
                    mejor = np.where(en_corte[mejor], mejor, c)
                sitios.append(mejor)
            m_img = img >= 0
            nc = len(M["ijk"])

            def leer(A):
                v = np.full(nc + 1, np.nan)
                v[img[m_img]] = A[m_img]
                v[nc] = np.nan
                return [v[c] for c in sitios]
            s.leer = leer
            plv = np.zeros(nc + 1, bool)
            if pl is not None:
                plv[:nc] = pl
            s.plk = [plv[c] for c in sitios]

    def _arbol(s, G3, sec, o, B, rv):
        """Malla adaptativa: los dos cortes a lo largo son imágenes de píxel fijo; cada sitio lee el píxel en que cae."""
        C = s.J["info"]["corte"]
        a, px, lo, ini, fin = C["a"], C["px"], np.array(C["lo"]), np.array(C["ini"]), np.array(C["fin"])
        b1, b2 = (a + 1) % 3, (a + 2) % 3
        cu = lambda k: len(np.arange(ini[k] + px / 2, fin[k], px))
        na, filas = cu(a), {b1: (0, cu(b1)), b2: (cu(b1) + 4, cu(b2))}                 # primera fila y alto de cada corte en la imagen
        hm = px * 1e3
        q = (np.array(np.meshgrid(*[[(lo + ini)[d] * 1e3, (lo + fin)[d] * 1e3] for d in range(3)])).reshape(3, -1).T - o) @ B.T
        nx, nr = int(round(np.ptp(q[:, 0]) / hm)), int(min(np.ceil(np.abs(q[:, 1:]).max() / hm), np.ceil(rv / hm)))
        s.caja = (q[:, 0].min(), q[:, 0].min() + nx * hm, 0.0, nr * hm)
        X, R = np.meshgrid(s.caja[0] + (np.arange(nx) + 0.5) * hm, (np.arange(nr) + 0.5) * hm, indexing="ij")
        gas = np.load(s.sal / "campos" / "f_0000.npz")["mascara"]
        ancho = gas.shape[1]
        sitios, s.plk = [], []
        for k in (0, 1):
            P = np.stack([X, R, 0 * R] if k == 0 else [X, 0 * R, R], -1) @ B + o             # mm, en los ejes del CAD
            v = int(np.abs(B[1 + k]).argmax())                                          # cuál de los dos cortes contiene a este semiplano
            z = P * 1e-3 - lo
            col, fil = np.floor((z[..., a] - ini[a]) / px).astype(int), np.floor((z[..., v] - ini[v]) / px).astype(int)
            f0, nf = filas[v]
            ok = (col >= 0) & (col < na) & (fil >= 0) & (fil < nf)
            col, fil = np.where(C["voltear"], na - 1 - col, col), f0 + nf - 1 - fil
            i = np.where(ok, fil * ancho + col, 0)
            ok &= gas.reshape(-1)[i]
            sitios.append((i, ok))
            pl = G3.mascara_pluma(dict(x=P.reshape(-1, 3) * 1e-3), sec)
            s.plk.append(np.zeros(X.shape, bool) if pl is None else pl.reshape(X.shape))
        s.leer = lambda A: [np.where(ok, A.reshape(-1)[i], np.nan) for i, ok in sitios]

    def cuadro(s, k):
        A = cuadros.leer(s.sal / "campos" / f"f_{k:04d}.npz")["w" if s.campo == "G" and s.dim == 2 else CLAVE[s.campo]].astype(float)
        if s.campo == "p":
            A = A / PSI if np.nanmax(A) > 5e3 else A
        return [np.where(pl & s.calma(np.nan_to_num(a, nan=-1.0)), np.nan, a).astype(np.float32) for a, pl in zip(s.leer(A), s.plk)]


def barra(titulo, cmap, rango, nota, ancho):
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from PIL import Image
    fig = plt.figure(figsize=(ancho / 100, 1.05), dpi=100)
    ax = fig.add_axes([0.04, 0.50, 0.92, 0.2])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*rango), cmap=cmap), cax=ax, orientation="horizontal")
    cb.set_label(titulo, color="#e6f4fb", fontsize=12)
    cb.ax.tick_params(colors="#c3d2dd", labelsize=10)
    cb.outline.set_edgecolor("#3d5566")
    if nota:
        ax.text(0.0, 1.3, nota, transform=ax.transAxes, color="#8ea3b3", fontsize=9)
    b = io.BytesIO()
    fig.savefig(b, format="png", transparent=True)
    plt.close(fig)
    return Image.open(b).convert("RGBA")


HIJO = []


def _cortar(*_):
    """Al cancelar desde la ventana llega SIGTERM solo a este proceso: ParaView y ffmpeg se cierran desde aquí."""
    for p in HIJO:
        p.kill()
    os._exit(143)


def main():
    ap = argparse.ArgumentParser(description="Videos sobre la geometría importada")
    ap.add_argument("--proyecto", required=True)
    ap.add_argument("--que", required=True, choices=["gas2d", "gas3d", "gascuna", "pared"])
    ap.add_argument("--campo", default="T", choices=list(CAMPOS))
    ap.add_argument("--segundos", type=float, default=8.0, help="duración del video")
    ap.add_argument("--alto", type=int, default=1080, choices=[480, 720, 1080])
    ap.add_argument("--fps", type=int, default=E.RENDER["fps"])
    ap.add_argument("--sin-orbita", action="store_true")
    ap.add_argument("--cuadros", type=int, default=0, help="solo ese número de cuadros, repartidos (para probar)")
    a = ap.parse_args()
    for prog in ("pvpython", "ffmpeg"):
        if not shutil.which(prog):
            raise SystemExit(f"falta el programa {prog}" + (" (paquete paraview)" if prog == "pvpython" else ""))
    signal.signal(signal.SIGTERM, _cortar)
    carpeta = pathlib.Path(a.proyecto).resolve()
    out = carpeta / "render"
    tmp = out / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    t0 = time.time()
    W, H = a.alto * 16 // 9 // 2 * 2, a.alto
    dim = {"gas3d": 3, "gascuna": "cuna"}.get(a.que, 2)
    if a.que == "pared":
        ft = carpeta / "termico" / "serie.json"
        if not ft.exists():
            raise SystemExit("no hay un térmico calculado en este proyecto")
        dim = {"3d": 3, "cuna": "cuna"}.get(json.loads(ft.read_text())["info"]["cfd"], 2)
    giro = 90.0
    fs, plano = carpeta / SAL_CFD[dim] / "serie.json", None
    if a.que != "pared" and fs.exists():
        I_ = json.loads(fs.read_text())["info"]
        plano, giro = I_.get("plano"), giro_cuna(I_["k"]) if dim == "cuna" else 90.0
    progreso(0.02, "leyendo la geometría")
    o, B = marco(carpeta, dim, plano)
    nf = a.cuadros or max(2, int(round(a.segundos * a.fps)))

    if a.que == "pared":
        import matplotlib
        from programa import termico_vista as TV
        P, S, caja_s, hh = metal(carpeta, o, B, 2.0)
        TM, J = TV._malla(carpeta), TV.serie(carpeta)
        ts = np.array(J["serie"]["t"])
        lo_, hi_ = TV._escala(J)
        # a qué cara o celda le toca cada vértice y cada punto del corte
        from scipy.spatial import cKDTree
        V, inv = np.unique(np.round(P.reshape(-1, 3), 3), axis=0, return_inverse=True)
        arb = cKDTree(TM["v_pos"])
        cerca = arb.query(V @ B + o, workers=-1)[1]
        cara, junta, celda = TM["v_cara"][cerca], TM["v_junta"][cerca], TM["v_celda"][cerca]
        X, R = np.meshgrid(caja_s[0] + (np.arange(S[0].shape[0]) + 0.5) * hh, (np.arange(S[0].shape[1]) + 0.5) * hh, indexing="ij")
        ac = cKDTree(TM["lo"] + (TM["ijk"] + 0.5) * float(TM["h"]))
        sc = []
        for k in (0, 1):
            Q = np.stack([X, R, 0 * R] if k == 0 else [X, 0 * R, R], -1)[S[k]] @ B + o
            dd, jj = ac.query(Q, k=8, workers=-1)
            w = np.maximum(1e-9, 1 - dd / (1.8 * float(TM["h"])))              # promedio de las celdas vecinas: sin escalones
            sc.append((jj, (w / w.sum(1, keepdims=True)).astype(np.float32)))
        tv = np.linspace(0, ts[-1], nf)
        cache = {}

        def leer(k):
            if k not in cache:
                if len(cache) > 3:
                    cache.pop(min(cache))
                D = np.load(carpeta / "termico" / "campos" / f"f_{k:04d}.npz")
                cache[k] = (D["T"].astype(np.float32) / 10, D["Ts"].astype(np.float32) / 10)
            return cache[k]

        def datos(i):
            k = int(np.clip(np.searchsorted(ts, tv[i], side="right") - 1, 0, max(len(ts) - 2, 0)))
            k2 = min(k + 1, len(ts) - 1)
            f = float(np.clip((tv[i] - ts[k]) / max(ts[k2] - ts[k], 1e-12), 0, 1))
            (T1, S1), (T2, S2) = leer(k), leer(k2)
            T, Ts = T1 * (1 - f) + T2 * f, S1 * (1 - f) + S2 * f
            d = dict(Ts=np.where(junta, T[celda], Ts[cara]))
            for q, (jj, w) in enumerate(sc):
                m = np.full(S[q].shape, np.nan, np.float32)
                m[S[q]] = (T[jj] * w).sum(1)
                d[f"m{q}"] = m
            return d
        ton = J["info"]["opciones"]["t_encendido"]
        reloj = lambda i: (f"t = {tv[i]:5.2f} s", tr("encendido") if tv[i] <= ton else tr("apagado"))
        titulo, cmap, rango, nota, nombre = "Temperatura del metal [K]", "inferno", (lo_, hi_), "", "pared_T"
        colores = TV._lut()[::8] / 255.0
        cmap = matplotlib.colors.ListedColormap(TV._lut() / 255.0)
        info_txt = " · ".join(sorted({tr_msg(c["material_n"]) for c in J["info"]["cuerpos"]}))
        extra, vis = {}, []
        idx = inv.reshape(-1, 3)
    else:
        import matplotlib
        G = Gas(carpeta, dim, a.campo, o, B)
        P, S, caja_s, hh = metal(carpeta, o, B, 1e9, bool(plano), giro)
        V, inv = np.unique(np.round(P.reshape(-1, 3), 3), axis=0, return_inverse=True)
        idx = inv.reshape(-1, 3)
        tv = np.linspace(G.t[0], G.t[-1], nf)
        kk = np.abs(G.t[None] - tv[:, None]).argmin(1)
        datos = lambda i: dict(zip(("g0", "g1"), G.cuadro(int(kk[i]))))
        reloj = lambda i: (f"t = {G.t[kk[i]]:6.3f} ms", f"Pc {G.J['serie']['pc_psi'][kk[i]]:.0f} psi")
        titulo, cmap = CAMPOS[a.campo]
        rango = G.rango
        colores = matplotlib.colormaps[cmap](np.linspace(0, 1, 65))[:, :3]
        nota = tr(QUIETO[a.campo]) if any(p.any() for p in G.plk) else ""
        nombre = f"{a.que}_{a.campo}"
        info_txt = f"{tr_msg(G.J['info'].get('reaccion_n', ''))} · " + (tr("cuña de {0}°", f"{G.J['info']['angulo']:g}") if dim == "cuna" else f"CFD {dim}D") + (tr(" · corte plano a {0}°", f"{plano['theta']:g}") if plano else "")
        extra = dict(gas_caja=G.caja)
        ult_ = G.cuadro(G.n - 1)
        vis = [np.where(np.isfinite(ult_[0]), ult_[0], ult_[1]), G.caja]
    ok = ~((idx[:, 0] == idx[:, 1]) | (idx[:, 1] == idx[:, 2]) | (idx[:, 0] == idx[:, 2]))
    x0, x1, rm = V[:, 0].min(), V[:, 0].max(), np.linalg.norm(V[:, 1:], axis=1).max()
    if vis:                                                                      # que el chorro visible quepa en el cuadro
        m = np.isfinite(vis[0]); gx = np.flatnonzero(m.any(1)); gr = np.flatnonzero(m.any(0))
        if len(gx):
            dx, dr = (vis[1][1] - vis[1][0]) / m.shape[0], vis[1][3] / m.shape[1]
            x0, x1, rm = min(x0, vis[1][0] + gx[0] * dx), max(x1, vis[1][0] + (gx[-1] + 1) * dx), max(rm, (gr[-1] + 1) * dr)
    np.savez(tmp / "escena.npz", metal_P=V.astype(np.float32), metal_i=idx[ok], secc0=S[0], secc1=S[1], secc_caja=caja_s, rango=rango, colores=colores, termico=a.que == "pared", plano=bool(plano), giro=giro,
             encuadre=[(x0 + x1) / 2, x1 - x0, rm], tam=[W, H], orbita=not a.sin_orbita, **extra)
    for i in range(nf):
        np.savez(tmp / f"d_{i:04d}.npz", **datos(i))
        if i % 20 == 0:
            progreso(0.05 + 0.15 * i / nf, f"preparando el cuadro {i + 1} de {nf}")
    print(f"escena: {ok.sum():,} triángulos, {nf} cuadros de {W}×{H} · {time.time() - t0:.0f} s", flush=True)

    pv = subprocess.Popen(["pvpython", "--force-offscreen-rendering", str(AQUI / "render_escena.py"), str(tmp)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    HIJO.append(pv)
    ult = []
    for l in pv.stdout:
        ult = (ult + [l.rstrip()])[-15:]
        if l.startswith("cuadro "):
            i = int(l.split()[1].split("/")[0])
            progreso(0.2 + 0.65 * i / nf, f"ParaView: cuadro {i} de {nf}")
    if pv.wait():
        print("\n".join(ult), flush=True)
        raise SystemExit("ParaView falló: " + (ult[-1] if ult else "sin mensaje"))

    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    ttf = pathlib.Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
    k = H / 1080
    f1, f2 = ImageFont.truetype(str(ttf / "DejaVuSansMono-Bold.ttf"), int(36 * k)), ImageFont.truetype(str(ttf / "DejaVuSans.ttf"), int(21 * k))
    b = barra(tr(titulo), cmap, rango, nota, 900)
    b = b.resize((int(b.width * max(k, 0.62)), int(b.height * max(k, 0.62))), Image.LANCZOS)
    crudo = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-"]
    ff = subprocess.Popen(crudo + ["-map", "0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(tmp / "v.mp4"),
                                   "-map", "0", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", "31", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "6", "-row-mt", "1", str(tmp / "v.webm")], stdin=subprocess.PIPE)
    HIJO.append(ff)
    portada = nf - 1 if a.que != "pared" else int(np.abs(tv - ton).argmin())
    for i in range(nf):
        im = Image.open(tmp / f"c_{i:04d}.png").convert("RGBA")
        im.alpha_composite(b, ((W - b.width) // 2, H - b.height - int(14 * k)))
        d = ImageDraw.Draw(im)
        g, s = reloj(i)
        d.text((W - 40 * k, 34 * k), g, font=f1, fill="#e6f4fb", anchor="ra")
        d.text((W - 40 * k, 82 * k), s, font=f2, fill="#8ea3b3", anchor="ra")
        d.text((40 * k, 40 * k), info_txt, font=f2, fill="#8ea3b3")
        im = im.convert("RGB")
        ff.stdin.write(im.tobytes())
        if i == portada:
            im.save(tmp / "v.png")
        if i % 20 == 0:
            progreso(0.85 + 0.14 * i / nf, "escribiendo el video")
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg falló al escribir el video")
    for e in ("mp4", "webm", "png"):
        os.replace(tmp / f"v.{e}", out / f"{nombre}.{e}")
    (out / f"{nombre}.json").write_text(json.dumps(dict(nombre=nombre, titulo=titulo, que=a.que, campo=a.campo, t=time.strftime("%Y-%m-%d %H:%M:%S"), segundos=nf / a.fps, alto=H,
                                                        mb=round((out / f"{nombre}.mp4").stat().st_size / 1e6, 1)), ensure_ascii=False))
    shutil.rmtree(tmp)
    print(f"listo: {out / (nombre + '.mp4')} · {time.time() - t0:.0f} s", flush=True)
    progreso(1.0, f"listo · {nombre}.mp4 en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
