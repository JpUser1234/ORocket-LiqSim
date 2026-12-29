"""Lo que el visor 3D necesita de una corrida del CFD: el campo del gas en cualquier plano y en su superficie, cuadro por cuadro.

De dónde sale el valor de un punto (x, y, z) del CAD
  2D       el motor es de revolución: el punto está a s = (x − o)·a a lo largo del eje y a r = |x − o − s·a| de él, y vale lo que la celda (s, r).
           En un corte plano solo existe ese plano.
  3D       la celda que contiene al punto, si el cuadro guardó el volumen entero (vol_*, ver cfd_general_3d.gas_entero).
  cuña     igual, girando antes el punto hasta que caiga en la cuña: el flujo se repite en cada vuelta.
  Corridas de antes de guardar el volumen: solo hay dos cortes a lo largo por cuadro, así que solo se ven esos planos (Cortes). Su
  último instante sí está entero en estado_final.npz: reconstruir() saca de ahí T, p, Mach… con las mismas fórmulas del solver.

Giro alrededor del eje: u_θ = v · t, con t = a × r̂ (perpendicular al eje y al radio). En 2D y en la cuña ya es una de las componentes.

    python programa/gas_vista.py CARPETA_DE_LA_CORRIDA        # arma volumen_final.npz de una corrida que solo guardó cortes
"""
import base64
import collections
import hashlib
import io
import json
import math
import pathlib
import sys
import threading

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
import entradas as E  # noqa: E402
from combustion import cuadros  # noqa: E402

PSI = 6894.757293168
SAL = {"2d": "cfd", "3d": "cfd3d", "cuna": "cfdcuna"}
MALLA = {"2d": "malla_2d.npz", "3d": "malla_3d.npz", "cuna": "malla_cuna.npz"}
CLAVE = {"T": "T", "p": "p", "M": "M", "Y": "Yp"}
VEC = 8                                    # celdas que se promedian en cada punto de la superficie
SEP = 4                                    # filas vacías entre los dos cortes de la imagen (cfd_general_3d.lamina)
_CORRIDAS, _LLAVE, _ARMANDO = collections.OrderedDict(), threading.Lock(), threading.Lock()


def _combustion():
    d = str(RAIZ / "combustion")
    if d not in sys.path:
        sys.path.insert(0, d)


def b64(a, tipo):
    return base64.b64encode(np.ascontiguousarray(a).astype(tipo).tobytes()).decode()


def _lut(cmap):
    """256 colores: el 0 es «sin dato» (gris) y del 1 al 255 va la escala."""
    import matplotlib
    c = (matplotlib.colormaps[cmap](np.linspace(0, 1, 255))[:, :3] * 255).round().astype(np.uint8)
    return np.vstack([[[74, 86, 97]], c]).astype(np.uint8)


# ------------------------------------------------------------------------------------------- en qué celda cae cada punto (mm, en el CAD)
class Malla2D:
    def __init__(s, D, eje):
        s.fl, s.h, s.s0, s.r0 = D["fluido"].astype(bool), float(D["h"]), float(D["s0"]), float(D["r0"]) if "r0" in D else 0.0
        s.o, s.a = np.array(eje["o"], float), np.array(eje["a"], float)
        s.N, s.paso = s.fl.size, s.h
        s.plano = json.loads(str(D["plano"])) if "plano" in D else None
        if s.plano:
            g = np.eye(3)[np.argmin(np.abs(s.a))]             # el mismo marco que geometria/leer_step._marco
            e1 = g - (g @ s.a) * s.a
            e1 /= np.linalg.norm(e1)
            th = math.radians(s.plano["theta"])
            s.er = math.cos(th) * e1 + math.sin(th) * np.cross(s.a, e1)
            s.o = s.o + s.plano["desfase"] * np.cross(s.a, s.er)

    def sr(s, P):
        d = P - s.o
        z = d @ s.a
        if s.plano:
            q = d @ s.er
            return z, q, np.abs(((d - z[..., None] * s.a) - q[..., None] * s.er) @ np.cross(s.a, s.er)) < 0.05
        return z, np.linalg.norm(d - z[..., None] * s.a, axis=-1), True

    def celda(s, P):
        z, r, ok = s.sr(P)
        i, j = np.floor((z - s.s0) / s.h).astype(int), np.floor((r - s.r0) / s.h).astype(int)
        ok = ok & (i >= 0) & (i < s.fl.shape[0]) & (j >= 0) & (j < s.fl.shape[1])
        i, j = np.where(ok, i, 0), np.where(ok, j, 0)
        return np.where(ok & s.fl[i, j], i * s.fl.shape[1] + j, -1)

    def cercana(s, P):
        """Las VEC celdas de gas más cercanas a cada punto, y a cuántos lados de celda están."""
        from scipy.spatial import cKDTree
        if s.plano:
            return np.full((len(P), VEC), -1), np.full((len(P), VEC), np.inf)
        c = np.argwhere(s.fl)
        z, r, _ = s.sr(P)
        d, q = cKDTree(np.column_stack([s.s0 + (c[:, 0] + 0.5) * s.h, s.r0 + (c[:, 1] + 0.5) * s.h])).query(np.column_stack([z, r]), k=VEC, workers=-1)
        return c[q, 0] * s.fl.shape[1] + c[q, 1], d / s.h


class Malla3D:
    """Uniforme o adaptativa."""

    def __init__(s, D, eje, nivel=None, ijk=None):
        s.lo, s.h, s.arbol = D["lo"].astype(float), float(D["h"]), "arbol" in D
        s.eje = eje
        if s.arbol:
            _combustion()
            import arbol
            s.H0, nivel, ijk = float(D["H0"]), D["nivel"] if nivel is None else nivel, D["ijk"] if ijk is None else ijk
            s.I = arbol.Indice(nivel, ijk.astype(np.int64))
            s.hc = s.H0 / 2.0 ** nivel
            s.x = s.lo + (ijk + 0.5) * s.hc[:, None]
            s.paso = float(s.hc.min())
        else:
            s.n = D["n"].astype(int)
            s.lleno = np.flatnonzero(np.unpackbits(D["fluido"], count=int(np.prod(s.n))))      # número de cada celda de gas en la caja entera
            s.x = s.lo + (np.column_stack(np.unravel_index(s.lleno, s.n)) + 0.5) * s.h
            s.hc, s.paso = np.full(len(s.x), s.h), s.h
        s.N = len(s.x)
        s._t = None

    def celda(s, P):
        if s.arbol:
            return s.I.punto((P - s.lo).reshape(-1, 3), s.H0).reshape(P.shape[:-1])
        i = np.floor((P - s.lo) / s.h).astype(np.int64)
        ok = ((i >= 0) & (i < s.n)).all(-1)
        k = (i[..., 0] * s.n[1] + i[..., 1]) * s.n[2] + i[..., 2]
        q = np.minimum(np.searchsorted(s.lleno, k), s.N - 1)
        return np.where(ok & (s.lleno[q] == k), q, -1)

    def cercana(s, P):
        from scipy.spatial import cKDTree
        d, q = cKDTree(s.x, balanced_tree=False, compact_nodes=False).query(P, k=VEC, workers=-1)
        return q, d / s.hc[q]

    def giro(s, v):
        """u_θ de cada celda."""
        if s._t is None:
            o, a = np.array(s.eje["o"], float), np.array(s.eje["a"], float)
            r = s.x - o
            r = r - (r @ a)[:, None] * a
            s._t = (np.cross(a, r) / np.maximum(np.linalg.norm(r, axis=1), 1e-9)[:, None]).astype(np.float32)
        return (s._t * v.T).sum(1)


class MallaCuna:
    def __init__(s, D):
        _combustion()
        n = tuple(int(x) for x in D["n"])
        fl = np.unpackbits(D["fluido"], count=int(np.prod(n))).reshape(n).astype(bool)
        s.num = np.full(n, -1, np.int32)
        s.num[fl] = np.arange(fl.sum())
        s.h, s.s0, s.k, s.nth, s.th0, s.o, s.B = float(D["h"]), float(D["s0"]), int(D["k"]), D["nth"], float(D["th0"]), D["o"].astype(float), D["base"].astype(float)
        s.ang, s.ref = 2 * math.pi / s.k, float(D["th_ref"])
        s.N, s.paso = int(fl.sum()), s.h
        i = np.argwhere(fl)
        th = s.th0 + (i[:, 2] + 0.5) * s.ang / s.nth[i[:, 1]]
        r = (i[:, 1] + 0.5) * s.h
        s.xl = np.column_stack([s.s0 + (i[:, 0] + 0.5) * s.h, r * np.cos(th), r * np.sin(th)])
        s.x, s.hc = s.o + s.xl @ s.B, np.full(s.N, s.h)       # centros en el CAD

    def celda(s, P):
        import malla_cuna as MC
        q = (P - s.o) @ s.B.T
        return MC.buscar(s.num, s.nth, s.s0, s.h, s.ang, s.th0, q[..., 0], q[..., 1], q[..., 2])

    def cercana(s, P):
        from scipy.spatial import cKDTree
        q = (P - s.o) @ s.B.T
        r, th = np.hypot(q[:, 1], q[:, 2]), s.th0 + np.mod(np.arctan2(q[:, 2], q[:, 1]) - s.th0, s.ang)
        d, c = cKDTree(s.xl).query(np.column_stack([q[:, 0], r * np.cos(th), r * np.sin(th)]), k=VEC, workers=-1)
        return c, d / s.h


class Cortes:
    """Los dos cortes a lo largo que guardan los cuadros sin volumen: cada punto lee el píxel en que cae. Solo hay dato en esos planos."""

    def __init__(s, info, mascara, malla, eje, cuna):
        s.m, s.cuna, s.voltear = mascara, cuna, bool(info["voltear"])
        if cuna:
            s.c, s.nr = cuna, (mascara.shape[0] - SEP) // 4
            s.na, s.px = cuna.num.shape[0], cuna.h
            s.dirs = [math.cos(t) * cuna.B[1] + math.sin(t) * cuna.B[2] for t in cuna.ref + np.arange(2 * cuna.k) * cuna.ang / 2]
            return
        if info.get("adaptativa"):
            C = info["corte"]
            s.a, s.px, s.lo, s.ini = C["a"], C["px"] * 1e3, np.array(C["lo"]) * 1e3, np.array(C["ini"]) * 1e3
            cu = lambda k: len(np.arange(C["ini"][k] + C["px"] / 2, C["fin"][k], C["px"]))
            n = [cu(k) for k in range(3)]
        else:
            n, s.px, s.lo, s.ini = malla.n, malla.h, malla.lo, np.zeros(3)
            s.a = int(np.abs(eje["a"]).argmax()) if eje and np.abs(eje["a"]).max() > 0.999 else int(np.argmax(n))
        b1, b2 = (s.a + 1) % 3, (s.a + 2) % 3
        s.na, s.filas = int(n[s.a]), {b1: (0, int(n[b1])), b2: (int(n[b1]) + SEP, int(n[b2]))}
        s.dirs = [g * np.eye(3)[b] for b in (b1, b2) for g in (1, -1)]
        s.lados = (b1, b2)

    def celda(s, P, u):
        """u: dirección (perpendicular al eje) del plano que contiene a los puntos P; dice cuál de los dos cortes es."""
        if s.cuna:
            c = s.c
            q, d = (P - c.o) @ c.B.T, u @ c.B.T
            t = math.atan2(d[2], d[1])
            medio = int(round((t - c.ref) / (c.ang / 2)))
            r = (np.hypot(q[..., 1], q[..., 2]) * np.where((q[..., 1:] @ d[1:]) < 0, -1.0, 1.0))
            # el semiplano contrario está a media vuelta: con k par cae en el mismo corte y con k impar en el otro
            lado = lambda m: ((m % 2) * (2 * s.nr + SEP))
            col = np.floor((q[..., 0] - c.s0) / c.h).astype(int)
            j = np.floor(np.abs(r) / c.h).astype(int)
            f0 = np.where(r >= 0, lado(medio), lado(medio + c.k))
            fil = f0 + s.nr - 1 - j
            ok = (col >= 0) & (col < s.na) & (j < s.nr)
        else:
            v = s.lados[int(np.abs(u[list(s.lados)]).argmax())]
            z = P - s.lo
            col, f = np.floor((z[..., s.a] - s.ini[s.a]) / s.px).astype(int), np.floor((z[..., v] - s.ini[v]) / s.px).astype(int)
            f0, nf = s.filas[v]
            ok = (col >= 0) & (col < s.na) & (f >= 0) & (f < nf)
            fil = f0 + nf - 1 - f
        col = s.na - 1 - col if s.voltear else col
        i = np.where(ok, fil * s.m.shape[1] + col, 0)
        return np.where(ok & s.m.reshape(-1)[i], i, -1)


# ------------------------------------------------------------------------------------------- una corrida
class Corrida:
    def __init__(s, carpeta, dim):
        s.dim, s.carpeta, s.sal = dim, carpeta, carpeta / SAL[dim]
        propia = (s.sal / "malla.npz").exists()               # las corridas viejas no traen copia de su malla
        s.f_malla = s.sal / "malla.npz" if propia else carpeta / MALLA[dim]
        s.D = np.load(s.f_malla)
        s.sec = {}
        for d in (s.sal, carpeta):
            if (d / "gas_seccion.json").exists():
                s.sec = json.loads((d / "gas_seccion.json").read_text())
                break
        s.eje = s.sec.get("eje")
        s.info = json.loads((s.sal / "serie.json").read_text())["info"]
        if s.info["celdas_malla" if "celdas_malla" in s.info else "celdas"] != s._celdas():
            raise ValueError("esta corrida es de otra malla: vuelve a correrla para verla en 3D")
        s.malla = Malla2D(s.D, s.eje) if dim == "2d" else MallaCuna(s.D) if dim == "cuna" else Malla3D(s.D, s.eje)
        s.planos, s.pieles, s.rejillas, s.ultimo, s.llave = collections.OrderedDict(), {}, {}, None, threading.RLock()
        s.cortes = None
        rec, tapa = s.sec.get("recinto") or {}, None
        if rec.get("on"):
            tapa = next((t for t in s.sec.get("tapas") or [] if t["id"] == rec.get("desde")), None)
        s.boca = None
        if tapa:
            o, a = np.array(tapa["centro"], float), np.array(tapa["normal"], float)
            s.boca = (o, a * (1.0 if (np.array(s.sec["semilla"], float) - o) @ a > 0 else -1.0))
        guia = s.eje
        if guia and dim == "3d" and np.abs(guia["a"]).max() < 0.999 and not s.completos(1)[0]:
            guia = None                                       # eje inclinado y solo cortes: los cortes no van por el eje
        if guia:
            s.o, s.a = np.array(s.eje["o"], float), np.array(s.eje["a"], float)
        else:                                                 # sin eje: el lado largo, por donde pasan los cortes guardados
            x = s.malla.x
            C = s.info.get("corte")
            s.a = np.eye(3)[C["a"] if C else int(np.argmax(np.ptp(x, axis=0)))]
            s.o = np.array(C["lo"]) * 1e3 + np.array(C["c"]) * 1e3 if C else s.malla.lo + (np.floor((x.mean(0) - s.malla.lo) / s.malla.h - 0.5) + 0.5) * s.malla.h
        if dim == "2d" and s.malla.plano:
            s.o = s.malla.o
        # a apunta hacia la salida. «voltear» dice si las entradas están en la parte alta de la dirección en que la corrida cuenta
        d = s.malla.a if dim == "2d" else s.malla.B[0] if dim == "cuna" else np.eye(3)[int(np.abs(s.a).argmax())]
        s.a = s.a * (1.0 if (s.a @ d > 0) != bool(s.info.get("voltear")) else -1.0)

    def _celdas(s):
        if s.dim == "2d":
            return int(s.D["fluido"].astype(bool).sum())
        if "arbol" in s.D:
            return s.info["celdas_malla"] if s.info.get("seguir") else len(s.D["nivel"])      # la malla que sigue al flujo ya no es la del CAD
        return int(np.unpackbits(s.D["fluido"], count=int(np.prod(s.D["n"]))).sum())

    def pluma(s, P):
        """Qué puntos están del otro lado de la boca que el motor."""
        return np.zeros(P.shape[:-1], bool) if s.boca is None else (P - s.boca[0]) @ s.boca[1] < 0

    def caja(s):
        """(s mín, s máx, radio) de todo el gas, en mm desde s.o; el radio, hasta lo que se dibuja."""
        if s.dim == "2d":
            m = s.malla
            i, j = np.flatnonzero(m.fl.any(1)), np.flatnonzero(m.fl.any(0))
            z, r = m.s0 + np.array([i[0], i[-1] + 1]) * m.h, max(abs(m.r0 + j[0] * m.h), abs(m.r0 + (j[-1] + 1) * m.h))
        else:
            d = s.malla.x - s.o
            z = d @ s.a
            r = math.sqrt(max(0.0, float(((d ** 2).sum(1) - z ** 2).max()))) + s.malla.hc.max()
            z = np.array([z.min() - s.malla.hc.max() / 2, z.max() + s.malla.hc.max() / 2])
        return float(z[0]), float(z[1]), float(min(r, max(E.RENDER["r_vista_mm"], s.radio_motor())))

    def radio_motor(s):
        """Radio del gas sin contar el recinto."""
        if s.boca is None:
            return 1e9
        if s.dim == "2d":
            i, j = np.nonzero(s.malla.fl)
            z = s.malla.s0 + (i + 0.5) * s.malla.h
            m = ~s.pluma(s.malla.o + z[:, None] * s.malla.a)
            return float(np.abs(s.malla.r0 + (j[m] + 0.5) * s.malla.h).max()) if m.any() else 0.0
        d = s.malla.x[~s.pluma(s.malla.x)] - s.o
        return float(np.sqrt(np.maximum((d ** 2).sum(1) - (d @ s.a) ** 2, 0)).max()) if len(d) else 0.0

    # ------------------------------------------------------------------ los cuadros
    def archivo(s, n):
        return s.sal / "campos" / f"f_{int(n):04d}.npz"

    def final(s):
        """volumen_final.npz, si ya se armó con el estado final de ahora."""
        f, e = s.sal / "volumen_final.npz", s.sal / "estado_final.npz"
        return f if f.exists() and e.exists() and f.stat().st_mtime_ns >= e.stat().st_mtime_ns else None

    def cuadro(s, n):
        """(archivo abierto, prefijo de sus campos, malla con la que se leen, ¿entero?)."""
        D = cuadros.leer(s.archivo(n))
        if s.dim == "2d":
            if D["T"].shape != s.malla.fl.shape:
                raise ValueError("esta corrida es de otra malla: vuelve a correrla para ver sus cuadros")
            return D, "", s.malla, True
        if "vol_T" in D:
            if "vol_ijk" in D:
                return D, "vol_", s._malla_de(n, D), True
            return D, "vol_", s.malla, True
        f = s.final()
        if f:
            V = cuadros.leer(f)
            if abs(float(V["t"]) - float(D["t"])) < 1e-12:
                return V, "vol_", s._malla_de(n, V) if "vol_ijk" in V else s.malla, True
        if s.cortes is None:
            s.cortes = Cortes(s.info, D["mascara"], s.malla, s.eje, s.malla if s.dim == "cuna" else None)
        return D, "", s.cortes, False

    def _malla_de(s, n, D):
        """La malla de un cuadro, cuando cambia durante la corrida. Se guarda la última: al cambiar de campo o de corte no se rehace."""
        nivel, ijk = D["vol_nivel"], D["vol_ijk"]
        u = s.ultimo
        if u and np.array_equal(u.nivel, nivel) and np.array_equal(u.ijk, ijk):
            return u
        m = Malla3D(s.D, s.eje, nivel, ijk)
        m.nivel, m.ijk = nivel, ijk
        s.ultimo = m
        for k in [k for k in s.planos if k[0] == "suya"]:
            del s.planos[k]
        s.pieles.pop("suya", None)
        s.pieles.pop("vox_suya", None)
        return m

    def completos(s, N):
        """1 si el cuadro tiene el volumen entero, 0 si solo guardó cortes."""
        if s.dim == "2d":
            return [1] * N
        f = s.final()
        t = float(np.load(f)["t"]) if f else None
        out = []
        for n in range(N):
            k = s.archivo(n)
            q = getattr(s, "_comp", {})
            if n not in q and k.exists():
                with cuadros.leer(k) as D:
                    q[n] = (1 if "vol_T" in D else 0, float(D["t"]))
                s._comp = q
            v = q.get(n, (0, None))
            out.append(1 if v[0] or t is not None and v[1] is not None and abs(v[1] - t) < 1e-12 else 0)
        return out

    def valores(s, D, pre, malla, entero, campo):
        """El campo en cada celda (o píxel), en las unidades de su escala, y el líquido en relación con la densidad del gas."""
        if campo == "G":
            if s.dim == "2d":
                x = D["w"]
            elif not entero:
                x = D["ut"]
            elif s.dim == "cuna":
                x = D["vol_w"]
            else:
                x = malla.giro(np.stack([D["vol_" + k].astype(np.float32) for k in "uvw"]))
        else:
            x = D[pre + CLAVE[campo]]
        x = np.asarray(x, np.float32).reshape(-1)
        if campo == "p":
            x = x * (1e3 / PSI if pre else 1 / PSI)           # vol_p va en kPa; los cortes y el 2D, en Pa
        liq = None
        if pre + "liq" in D:
            ref = D["liq_ref"] if "liq_ref" in D else None
            liq = np.asarray(D[pre + "liq"], np.float32).reshape(-1) / max(float(ref) if ref is not None else 1.0, 1e-9)
        return x, liq

    def quieto(s, D, pre):
        """Aire frío y casi parado. En el recinto no se dibuja, para que se vea el chorro. Se decide igual para todos los campos: mirando solo
        el que se enseña quedaban huecos dentro del chorro, donde la presión pasa por la del ambiente o el giro cambia de signo."""
        return (np.asarray(D[pre + "T"]).reshape(-1) < 330) & (np.asarray(D[pre + "M"]).reshape(-1) < 0.1)

    # ------------------------------------------------------------------ planos
    def sitios(s, malla, entero, pl, borde):
        """Celda de cada píxel del plano, y qué píxeles están en el recinto. borde: el gas crece hasta tapar el hueco entre la escalera de
        celdas y la pared de verdad, que queda cubierto por el metal dibujado encima."""
        clave = ("suya" if malla is s.ultimo else "cortes" if not entero else "malla", *(tuple(np.round(pl[k], 4)) for k in ("o", "a", "u", "lim")), borde)
        if clave in s.planos:
            s.planos.move_to_end(clave)
            return s.planos[clave]
        o, a, u = (np.array(pl[k], float) for k in ("o", "a", "u"))
        s0, s1, q0, q1 = pl["lim"]
        celda = malla.paso if entero else malla.px
        px = max(celda, max(s1 - s0, q1 - q0) / 1500, math.sqrt((s1 - s0) * (q1 - q0) / 1.2e6))
        W, H = max(8, int(round((s1 - s0) / px))), max(8, int(round((q1 - q0) / px)))
        x, y = s0 + (np.arange(W) + 0.5) / W * (s1 - s0), q1 - (np.arange(H) + 0.5) / H * (q1 - q0)
        P = o + x[None, :, None] * a + y[:, None, None] * u
        if entero:
            e = 1e-4 * s.malla.paso * np.cross(a, u)          # el plano suele caer justo entre dos celdas: siempre se lee la misma
            c = malla.celda(P if s.dim == "2d" else P + e)
        else:
            c = malla.celda(P, u)
        if borde:
            from scipy.ndimage import distance_transform_edt
            d, (fi, co) = distance_transform_edt(c < 0, return_indices=True)
            c = np.where(d <= max(2.0, 1.8 * celda / px), c[fi, co], c)
        fuera = s.pluma(P)
        if borde:                                             # lo que creció es del lado del que salió
            fuera = fuera[fi, co]
        r = (c.astype(np.int32), fuera)
        s.planos[clave] = r
        while len(s.planos) > 24:
            s.planos.popitem(last=False)
        return r

    def imagen(s, malla, entero, campo, x, liq, quieto, pl, borde, chorro=True):
        from PIL import Image
        c, fuera = s.sitios(malla, entero, pl, borde)
        lo, hi = s.info["rangos"][campo]
        hay = c >= 0
        v = x[np.where(hay, c, 0)]
        if quieto is not None:
            hay &= ~(fuera & quieto[np.where(c >= 0, c, 0)])
        if not chorro:                                        # el chorro se dibuja en volumen: aquí solo lo de dentro del motor
            hay &= ~fuera
            c = np.where(fuera, -1, c)
        i = np.where(hay, 1 + np.clip((np.nan_to_num(v) - lo) / max(hi - lo, 1e-30) * 254, 0, 254), 0).astype(np.uint8)
        b = io.BytesIO()
        L = _lut(s.info["cmaps"][campo])
        if liq is None:                                       # imagen de paleta: el color 0 es transparente
            im = Image.fromarray(i, "P")
            im.putpalette(L.tobytes())
            im.save(b, "PNG", transparency=0, compress_level=1)
        else:                                                 # las gotas, en blanco: más blanco cuanto más líquido (gotas.pintar_gotas)
            q = np.where(c >= 0, liq[np.where(c >= 0, c, 0)], 0)
            w = np.clip(0.35 + 0.65 * q, 0, 1) * (q > 1e-4)
            im = np.zeros(i.shape + (4,), np.uint8)
            im[..., :3] = L[i] * (1 - w[..., None]) + np.array([222, 247, 255]) * w[..., None]
            im[..., 3] = np.where((i > 0) | (w > 0), 255, 0)
            Image.fromarray(im, "RGBA").save(b, "PNG", compress_level=1)
        return base64.b64encode(b.getvalue()).decode()

    # ------------------------------------------------------------------ el gas en volumen
    def rejilla(s, movil=False):
        """Rejilla regular que cubre todo el gas: a lo largo del eje (a) y en dos direcciones perpendiculares (u, w). None en un corte plano."""
        if s.dim == "2d" and s.malla.plano:
            return None
        if movil not in s.rejillas:
            s0, s1, r = s.caja()
            u = np.eye(3)[int(np.abs(s.a).argmin())]
            u = u - (u @ s.a) * s.a
            u /= np.linalg.norm(u)
            V = E.VISOR_3D
            h = max(s.malla.paso, ((s1 - s0) * (2 * r) ** 2 / V["voxeles_movil" if movil else "voxeles"]) ** (1 / 3))
            n = [max(4, math.ceil((s1 - s0) / h)), max(4, math.ceil(2 * r / h)), max(4, math.ceil(2 * r / h))]
            s.rejillas[movil] = dict(o=s.o, a=s.a, u=u, w=np.cross(s.a, u), lim=[s0, s1, r], n=n)
        return s.rejillas[movil]

    def voxeles(s, malla, R):
        """Celda de cada voxel, en orden (w, u, a), y cuáles tienen gas. Los que tocan el gas sin tenerlo toman la celda de un vecino: la
        tarjeta gráfica interpola entre los ocho voxeles que rodean cada punto y, si no, en el borde mezclaría el color con el de «sin dato»."""
        k = "vox_suya" if malla is s.ultimo else "vox"
        if k not in s.pieles:
            (n0, n1, n2), (s0, s1, r) = R["n"], R["lim"]
            x, y, z = (a + (np.arange(n) + 0.5) / n * (b - a) for n, a, b in ((n0, s0, s1), (n1, -r, r), (n2, -r, r)))
            e = 1e-4 * s.malla.paso * (R["u"] + R["w"])       # las celdas empiezan justo en el eje: siempre se lee la misma
            c = np.empty((n2, n1, n0), np.int32)
            for i in range(0, n2, 16):                        # por tandas: los puntos de una rejilla entera no caben en memoria a la vez
                P = s.o + e + x[None, None, :, None] * R["a"] + y[None, :, None, None] * R["u"] + z[i:i + 16, None, None, None] * R["w"]
                c[i:i + 16] = malla.celda(P)
            hay = c >= 0
            for eje in range(3):                              # un voxel hacia cada lado, eje por eje: así llega también a las esquinas
                v = np.moveaxis(c, eje, 0)
                antes = v.copy()
                for a, b in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                    m = v[a] < 0
                    v[a] = np.where(m, antes[b], v[a])
            s.pieles[k] = (np.maximum(c, 0), hay)
        return s.pieles[k]

    def visible(s, campo, x):
        """Cuánto se ve el gas, de 0 a 1. d es lo que el valor se aparta de la calma y d0 el umbral de los videos: por debajo, nada. Entre d0 y
        d1 va t = (d − d0)/(d1 − d0) y se usa t²(3 − 2t): es el polinomio de menor grado que vale 0 y 1 en los extremos con pendiente nula, así
        que no se nota dónde empieza ni dónde acaba."""
        V, (lo, hi), d0 = E.VISOR_3D, s.info["rangos"][campo], E.VISOR_3D["calma"][campo]
        if campo == "p":                                      # el chorro pasa por encima y por debajo de la presión ambiente
            pa = E.OPERACION["p_amb_psi"]
            d, d1 = np.abs(x / pa - 1), d0 + V["rampa"]
        elif campo == "G":
            d, d1 = np.abs(x), d0 + V["rampa"] * (max(abs(lo), abs(hi)) - d0)
        else:
            d, d1 = x, d0 + V["rampa"] * (hi - d0)
        t = np.clip((d - d0) / max(d1 - d0, 1e-9), 0, 1)
        return t * t * (3 - 2 * t)

    def volumen(s, malla, campo, x, liq):
        """Dos bytes por voxel (cuatro si hay líquido): el color, como en las imágenes de los cortes, y cuánto se ve."""
        movil = malla is s.ultimo
        R = s.rejilla(movil)
        c, hay = s.voxeles(malla, R)
        lo, hi = s.info["rangos"][campo]
        x = np.nan_to_num(x)
        ve = s.visible(campo, x)
        B = np.zeros((len(x), 2 if liq is None else 4), np.uint8)
        B[:, 0] = 1 + np.clip((x - lo) / max(hi - lo, 1e-30) * 254, 0, 254)
        if liq is not None:                                   # las gotas, en blanco, y siempre visibles (como en imagen())
            w = np.clip(0.35 + 0.65 * liq, 0, 1) * (liq > 1e-4)
            B[:, 2] = np.round(255 * w)
            ve = np.maximum(ve, w)
        B[:, 1] = np.round(255 * ve)
        V = B[c]
        V[..., 1] *= hay
        return R, V

    # ------------------------------------------------------------------ la superficie del gas
    def superficie(s):
        """Triángulos del gas dentro del motor, partidos para que el color cambie de vértice a vértice. None si no hay."""
        if s.pieles.get("tri") is None:
            f = next((d / "gas_superficie.npz" for d in (s.sal, s.carpeta) if (d / "gas_superficie.npz").exists()), None)
            if f is None or s.dim == "2d" and s.malla.plano:
                return None
            G = np.load(f)
            P = G["xyz"][G["tri"]]
            c = P.mean(1)
            m = np.array([n != "recinto" for n in G["nombres"]])[G["cara"]]
            if s.boca is not None:                            # la pared de afuera del motor, que toca el aire del recinto, no cuenta
                m &= (c - s.boca[0]) @ s.boca[1] > 1e-3
            P = P[m]
            if not len(P):
                return None
            area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum()
            P = _partir(P, max(1.5 * s.malla.paso, math.sqrt(area / 5e4)))
            v, i = np.unique(np.round(P.reshape(-1, 3), 4), axis=0, return_inverse=True)
            s.pieles["tri"] = (v, i.reshape(-1, 3))
        return s.pieles["tri"]

    def en_superficie(s, malla, campo, x):
        """Un byte por vértice: 0 = ahí la corrida no tiene gas."""
        v, _ = s.superficie()
        k = "suya" if malla is s.ultimo else "malla"
        if k not in s.pieles:
            c, d = malla.cercana(v)
            w = np.exp(-d ** 2).astype(np.float32)            # promedio de las celdas vecinas: si no, la escalera de celdas deja la pared moteada
            s.pieles[k] = (c, w / np.maximum(w.sum(1, keepdims=True), 1e-30), d[:, 0] < 2.5)
        c, w, hay = s.pieles[k]
        lo, hi = s.info["rangos"][campo]
        return np.where(hay, 1 + np.clip(((np.nan_to_num(x)[c] * w).sum(1) - lo) / max(hi - lo, 1e-30) * 254, 0, 254), 0)


def _partir(P, L):
    """Los mismos triángulos, partidos por la mitad de su lado más largo hasta que ninguno pase de L."""
    listo = []
    for _ in range(40):
        l2 = np.stack([np.linalg.norm(P[:, (i + 1) % 3] - P[:, i], axis=1) for i in range(3)], axis=1)
        k, corto = l2.argmax(1), l2.max(1) <= L
        listo.append(P[corto])
        P, k = P[~corto], k[~corto]
        if not len(P):
            break
        i = np.arange(len(P))
        a, b, c = P[i, k], P[i, (k + 1) % 3], P[i, (k + 2) % 3]
        m = 0.5 * (a + b)
        P = np.vstack([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.vstack(listo + ([P] if len(P) else []))


def corrida(carpeta, dim):
    """La corrida abierta. Se queda en memoria mientras no cambien su malla ni sus ajustes: al reproducir solo se leen los campos."""
    carpeta = pathlib.Path(carpeta)
    sal = carpeta / SAL[dim]
    if not (sal / "serie.json").exists():
        raise ValueError("no hay una corrida guardada de ese CFD en este proyecto")
    m = sal / "malla.npz" if (sal / "malla.npz").exists() else carpeta / MALLA[dim]
    if not m.exists():
        raise ValueError("falta la malla de esa corrida: vuelve a correrla para verla en 3D")
    I = json.loads((sal / "serie.json").read_text())["info"]
    sigue = bool(I.get("seguir"))                             # su malla.npz cambia en cada cuadro: no sirve para saber si es la misma corrida
    f0 = sal / "campos" / "f_0000.npz"
    clave = (str(sal), None if sigue else m.stat().st_mtime_ns, f0.stat().st_mtime_ns if f0.exists() else 0, json.dumps(I["rangos"]))
    with _LLAVE:
        c = _CORRIDAS.get(clave)
        if c is None:
            for k in [k for k in _CORRIDAS if k[0] == str(sal)]:
                del _CORRIDAS[k]
            c = _CORRIDAS[clave] = Corrida(carpeta, dim)
            c.id = hashlib.md5(json.dumps(clave).encode()).hexdigest()[:12]
            while len(_CORRIDAS) > 2:
                _CORRIDAS.popitem(last=False)
        _CORRIDAS.move_to_end(clave)
    return c


# ------------------------------------------------------------------------------------------- lo que pide la ventana
def vista(carpeta, dim):
    """Lo que no cambia de un cuadro a otro: la superficie del gas, la caja, el eje y los colores."""
    c = corrida(carpeta, dim)
    with c.llave:
        s0, s1, r = c.caja()
        t = c.superficie()
        out = dict(o=c.o.tolist(), a=c.a.tolist(), lim=[s0, s1, r], paso=c.malla.paso, lut={k: b64(_lut(m), "u1") for k, m in c.info["cmaps"].items()}, plano=None, dirs=[], giro=90.0)
        R = c.rejilla()
        if R:                                                 # largo de referencia de la transparencia: el ancho de la salida
            d = 2 * next((t["radio"] for t in c.sec.get("tapas") or [] if c.boca is not None and t["id"] == c.sec["recinto"].get("desde") and t.get("radio")), min(r, c.radio_motor()))
            out["vol"] = dict(boca=None if c.boca is None else [c.boca[0].tolist(), c.boca[1].tolist()], opaco=E.VISOR_3D["espesor"] / d)
        if t:
            v, i = t
            out.update(pos=b64(v, "<f4"), idx=b64(i, "<u4"), nv=len(v), nt=len(i))
        if dim == "2d" and c.malla.plano:
            out.update(plano=c.info["plano"], dirs=[c.malla.er.tolist(), (-c.malla.er).tolist()])
        elif dim != "2d" and not all(completos(carpeta, dim)["completos"]):
            D = cuadros.leer(c.archivo(0))
            q = Cortes(c.info, D["mascara"], c.malla, c.eje, c.malla if dim == "cuna" else None)
            out.update(dirs=[d.tolist() for d in q.dirs])
            if dim == "cuna":                                 # los planos guardados van cada media cuña: el múltiplo más cercano a 90°
                out["giro"] = 180 / c.malla.k * max(1, round(c.malla.k / 2))
    return out


def completos(carpeta, dim):
    """Qué cuadros guardaron el volumen entero, y si se puede armar el del último instante."""
    c = corrida(carpeta, dim)
    with c.llave:
        N = json.loads((c.sal / "serie.json").read_text())["info"]["cuadros"]
        L = c.completos(N)
        return dict(id=c.id, completos=L, armar=bool(N and not L[-1] and (c.sal / "estado_final.npz").exists() and not (c.sal / "volumen_final.error").exists()))


def cuadro(carpeta, dim, n, campo, planos, superficie=False, borde=True, chorro=True):
    """Un instante: la imagen de cada plano pedido y, si se pide, el color de cada vértice de la superficie."""
    c = corrida(carpeta, dim)
    if campo not in c.info["rangos"]:
        raise ValueError("esta corrida no guardó ese campo: es de antes de que se guardara")
    with c.llave:
        D, pre, malla, entero = c.cuadro(n)
        x, liq = c.valores(D, pre, malla, entero, campo)
        q = c.quieto(D, pre) if planos and c.boca is not None else None
        img = [c.imagen(malla, entero, campo, x, liq, q, p, borde, chorro or not entero) for p in planos]
        sup = b64(c.en_superficie(malla, campo, x), "u1") if superficie and entero and c.superficie() else None
        return dict(n=int(n), t=float(D["t"]), completo=entero, img=img, sup=sup)


def volumen(carpeta, dim, n, campo):
    """El gas entero de un instante, en binario: una línea JSON con la rejilla y después los voxeles. Vacío si el cuadro solo guardó cortes."""
    c = corrida(carpeta, dim)
    if campo not in c.info["rangos"]:
        raise ValueError("esta corrida no guardó ese campo: es de antes de que se guardara")
    with c.llave:
        D, pre, malla, entero = c.cuadro(n)
        if not entero or c.rejilla() is None:
            return b"{}\n"
        R, V = c.volumen(malla, campo, *c.valores(D, pre, malla, entero, campo))
    J = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in R.items()}
    return json.dumps(dict(J, canales=V.shape[-1])).encode() + b"\n" + V.tobytes()


# ------------------------------------------------------------------------------------------- corridas que solo guardaron cortes
def armar_final(carpeta, dim):
    """Arma volumen_final.npz en otro proceso (necesita el modelo de gas, que carga JAX) y espera a que termine."""
    import os
    import subprocess
    c = corrida(carpeta, dim)
    with _ARMANDO:
        if completos(carpeta, dim)["armar"]:
            r = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), str(c.sal)], capture_output=True, text=True, timeout=300, env=dict(os.environ, JAX_PLATFORMS="cpu"))
            if r.returncode:
                (c.sal / "volumen_final.error").write_text((r.stderr or r.stdout)[-2000:])
    return completos(carpeta, dim)


def reconstruir(sal):
    """El gas entero del último instante, a partir de lo que conserva el solver: masa, momento, energía y masa de cada especie por volumen.

    De ahí se despeja cada cosa por su definición. ρ es la masa por volumen; v = (ρv)/ρ y Y = (ρY)/ρ. La energía total E es térmica + de
    movimiento + química, así que la térmica es e = E − ½ρv² − ρ(Y_ox + Y_f)q. En un gas ideal e = ρ·c_v·T y p = ρRT, con c_v = R/(γ − 1): se
    divide una entre otra y queda p = (γ − 1)·e. Con p sale T = p/(ρR), y el Mach es v entre la velocidad del sonido, √(γp/ρ)."""
    _combustion()
    import cfd_general as G2
    I = json.loads((sal / "serie.json").read_text())["info"]
    S, F = np.load(sal / "estado_final.npz"), sorted((sal / "campos").glob("f_*.npz"))
    D = cuadros.leer(F[-1])
    if abs(float(S["t"]) - float(D["t"])) > 1e-12:
        raise SystemExit("el último cuadro no es el del estado final")
    g = G2.modelo_gas(I["of"], I["p_ini_psi"] * PSI, E.OPERACION["T_inyeccion_K"], I["reaccion"], tuple(I.get("liquidos") or (False, False)))
    cp, R, q = (np.array(g[k], float) for k in ("cp", "R", "q"))
    U = S["U"].astype(float)
    r = np.maximum(U[0], 1e-6)
    v = U[1:4] / r
    Yo = np.clip(U[5] / r, 0, 1)
    Yf = np.clip(U[6] / r, 0, 1 - Yo)
    Ya = np.clip(U[7] / r, 0, 1 - Yo - Yf)
    Yp = 1 - Yo - Yf - Ya
    mez = lambda c: Yo * c[0] + Yf * c[1] + Ya * c[2] + Yp * c[3]
    gm = mez(cp) / (mez(cp) - mez(R))
    v2 = (v ** 2).sum(0)
    p = np.maximum((gm - 1) * (U[4] - 0.5 * r * v2 - r * (Yo + Yf) * q), 100.0)
    V = dict(T=p / (r * mez(R)), p=p * 1e-3, M=np.sqrt(v2 * r / (gm * p)), u=v[0], v=v[1], w=v[2], Yo=Yo, Yf=Yf, Yp=Yp)
    if "gota_m" in S:                                         # el líquido de cada celda: la masa de los paquetes que están en ella
        m = np.load(sal / "malla.npz") if (sal / "malla.npz").exists() else np.load(sal.parent / MALLA["cuna" if sal.name == "cfdcuna" else "3d"])
        L = np.bincount(S["gota_c"], weights=S["gota_m"], minlength=len(r))
        if "arbol" in m:
            vol = (float(m["H0"]) * 1e-3 / 2.0 ** m["nivel"]) ** 3
            vol = vol * m["vf"] if "vf" in m else vol
        elif sal.name == "cfdcuna":
            C = MallaCuna(m)
            i = np.argwhere(C.num >= 0)
            vol = ((i[:, 1] + 0.5) * C.h * C.ang / C.nth[i[:, 1]]) * C.h ** 2 * 1e-9
        else:
            vol = np.full(len(r), (float(m["h"]) * 1e-3) ** 3)
        V["liq"] = L / vol
    if I.get("seguir"):
        m = np.load(sal / "malla.npz")
        V.update(nivel=m["nivel"], ijk=m["ijk"])
    # comprobación contra los cortes del mismo instante: si las entradas cambiaron desde la corrida, el modelo de gas ya no es el suyo
    C = Corrida(sal.parent, {"cfd3d": "3d", "cfdcuna": "cuna"}[sal.name])
    K = Cortes(C.info, D["mascara"], C.malla, C.eje, C.malla if C.dim == "cuna" else None)
    s0, s1, ra = C.caja()
    x, y = np.linspace(s0, s1, 301), np.linspace(-ra, ra, 151)
    peor = 0.0
    for u in K.dirs[:1]:
        e = 1e-4 * C.malla.paso * np.cross(C.a, u)
        P = C.o + x[None, :, None] * C.a + y[:, None, None] * u + e
        i, j = C.malla.celda(P), K.celda(P, u)
        m = (i >= 0) & (j >= 0)
        for k, esc in (("T", 1.0), ("p", 1e3), ("M", 1.0)):
            a, b = V[k][i[m]] * esc, D[k].reshape(-1)[j[m]]
            peor = max(peor, float(np.median(np.abs(a - b)) / max(np.abs(b).max(), 1e-30)))
    if peor > 0.01:
        raise SystemExit(f"no coincide con los cortes guardados ({100 * peor:.1f} %)")
    cuadros.guardar(sal / "volumen_tmp.npz", t=S["t"], **({"liq_ref": D["liq_ref"]} if "liq_ref" in D else {}), **{"vol_" + k: a if k in ("nivel", "ijk") else a.astype(np.float32) for k, a in V.items()})
    (sal / "volumen_tmp.npz").replace(sal / "volumen_final.npz")
    print(f"volumen_final.npz: {len(r):,} celdas · mediana de la diferencia con los cortes {100 * peor:.3f} %")


if __name__ == "__main__":
    reconstruir(pathlib.Path(sys.argv[1]).resolve())
