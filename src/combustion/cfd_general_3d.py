"""CFD 3D sobre la malla de vóxeles del programa (src/app/mallador.py --tipo 3d), para cualquier geometría importada.

    python src/combustion/cfd_general_3d.py --proyecto projects/<nombre> [--t-fin-ms 1] [--dt-guardar-ms 0.025]
    python src/combustion/cfd_general_3d.py --proyecto projects/<nombre> --cuna   # cuña periódica (malla_cuna.npz)
    python src/combustion/cfd_general_3d.py --pruebas          # puertas: hay que pasarlas antes de una corrida larga

Qué resuelve
    El mismo gas y la misma reacción que cfd_general.py (Euler compresible, cuatro especies con cp y R constantes,
    ω = ρ·min(Y_ox/s_ox, Y_comb/s_comb)/τ, difusión turbulenta D_t), pero en cartesianas (x, y, z) del CAD. No hace
    falta eje, ni simetría, ni variable de giro: el giro es simplemente velocidad en y y en z.

Por qué el 3D es más simple que el 2D
    Cada celda es un cubo: volumen h³ y caras h². La ecuación queda dU/dt = −(1/h)·Σ_d (F_d⁺ − F_d⁻) + fuente química.
    No hay fuentes p/r ni ρw²/r: esas salían de que la base (r, θ) gira de un punto a otro, y aquí los ejes son fijos.

Lista de celdas
    Solo se guardan las celdas de gas (la caja del motor de prueba es 73 % sólido). Cada celda sabe el número de sus
    6 vecinas y de sus 6 caras; cada cara, las dos celdas que separa. La cara entre i y j tiene un único flujo, que
    sale de una y entra en la otra: por eso la masa se conserva exactamente.

Entradas sobre una escalera de vóxeles
    Una cara inclinada se vuelve escalones. El área de los escalones es mayor que la real, pero su proyección sobre la
    normal real n no: Σ |n·e|·h² = A (la sombra de la escalera es la sombra de la cara). Por eso el caudal de cada
    escalón es G·|n·e|·h² con G = ṁ / Σ |n·e|·h²: entra exactamente ṁ, y el gas lleva la dirección real n, no la del
    escalón. Con giro, el gas gira alrededor del centro de su propia cara del CAD (cada orificio, el suyo).

Cuña periódica (--cuna)
    El mismo solver sobre un sector de 360°/k, con celdas (s, r, θ); cómo se numeran está en malla_cuna.py. Lo que cambia:
    · Las velocidades son (axial, radial, tangencial), medidas en cada celda con SUS direcciones. Como esas direcciones giran de
      una celda a la siguiente, aparecen los dos términos que en cartesianas no están. Salen de escribir la fuerza sobre una
      celda con forma de cuña: la presión empuja las dos caras θ, que no son paralelas (forman un ángulo Δθ), y su suma tiene
      una parte hacia afuera, 2·p·h²·sen(Δθ/2) ≈ p·h²·Δθ. Entre el volumen r·h²·Δθ queda p/r. Lo mismo hace el gas que cruza esas
      caras girando: ρu_θ²/r hacia afuera (centrífuga) y −ρ·u_r·u_θ/r en θ (conserva r·u_θ: al alejarse del eje, gira más lento).
    · Cada celda tiene su volumen y sus áreas: dU/dt = −Σ F·A / V + fuentes. Una celda puede tener dos caras hacia afuera.
    · Lo que entra o sale se cuenta por la vuelta completa: k veces lo de la cuña.
"""
import argparse
import functools
import json
import math
import os
import pathlib
import sys
import time
import zlib

import numpy as np
import jax
import jax.numpy as jnp

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import malla_cuna as MC  # noqa: E402
import compilado as CP  # noqa: E402
import cuadros as CU  # noqa: E402
import gotas as GO  # noqa: E402
import cfd_general as G2  # noqa: E402  (activa float64, la regla del proyecto; --precision 32 es opcional)
from cfd_general import CMAPS, CODIGO, PSI, T_AMB, contornos_al_dia, misma_reaccion, modelo_gas, parar_por_regimen, recortar  # noqa: E402
import entradas as E  # noqa: E402
from app.trabajos import progreso  # noqa: E402

NV = 8                          # ρ, u, v, w, p, Y_ox, Y_comb, Y_aire  (productos = 1 − el resto)


# ------------------------------------------------------------------------------------------- malla y contornos
def tabla(fl, h, tag, nor, cen, cont, of, eje=None, T_amb=T_AMB):
    """Lista de celdas y caras a partir de la rejilla.
    fl: (nx, ny, nz) bool. tag[d]: contorno (1..K) de cada cara normal a d, forma de fl + 1 en d. nor[d]: normal
    real del CAD en esas caras (…, 3). cen[d]: centro de la cara del CAD a la que pertenecen (para el giro)."""
    n = np.array(fl.shape)
    N = int(fl.sum())
    num_ = np.full(fl.shape, -1, np.int64)
    num_[fl] = np.arange(N)
    ijk = np.argwhere(fl)
    K = len(cont)
    cod = np.array([0] + [CODIGO.get(c["t"], 1) for c in cont])
    dirs = []
    area, area_p = np.zeros(K + 1), np.zeros(K + 1)
    for d in range(3):
        pad = [(0, 0)] * 3; pad[d] = (1, 1)
        q = np.pad(num_, pad, constant_values=-1)
        a = np.take(q, range(0, n[d] + 1), axis=d)
        b = np.take(q, range(1, n[d] + 2), axis=d)
        act = (a >= 0) | (b >= 0)
        cara_id = np.full(act.shape, -1, np.int64)
        cara_id[act] = np.arange(int(act.sum()))
        L, R = a[act], b[act]
        borde = np.flatnonzero((L < 0) | (R < 0))
        t = np.maximum(tag[d][act][borde], 1)
        lado = np.where(L[borde] < 0, 1.0, -1.0)            # +1: el gas está del lado +d
        e = np.zeros((len(borde), 3)); e[:, d] = lado        # normal del escalón, hacia dentro del gas
        nr = nor[d][act][borde].astype(float)
        nr = np.where(np.abs(np.linalg.norm(nr, axis=1, keepdims=True) - 1) < 1e-3, nr, e)
        nr = nr * np.where((nr * e).sum(1, keepdims=True) < 0, -1.0, 1.0)
        peso = np.abs((nr * e).sum(1))
        np.add.at(area, t, h * h); np.add.at(area_p, t, peso * h * h)
        fijk = np.argwhere(act)[borde]
        pos = fijk + 0.5; pos[:, d] = fijk[:, d]
        lo_, hi_ = ijk.copy(), ijk.copy(); hi_[:, d] += 1
        flo, fhi = cara_id[tuple(lo_.T)], cara_id[tuple(hi_.T)]
        dirs.append(dict(L=L, R=R, borde=borde, tag=t, lado=lado, n_in=nr, peso=peso, pos=pos * h, cen=cen[d][act][borde],
                         flo=flo, fhi=fhi, vlo=L[flo], vhi=R[fhi]))
    parametros(dirs, cont, cod, area_p, of, h, eje, T_amb)
    return dict(h=h, n=n, N=N, fl=fl, num=num_, ijk=ijk, dirs=dirs, cont=cont, K=K, cod=cod, area=area, area_p=area_p, eje=eje)


def parametros(dirs, cont, cod, area_p, of, h, eje, T_amb=T_AMB, malla="3D"):
    """Lo que cada cara de contorno necesita saber de su grupo: P1, P2, mezcla y dirección de entrada."""
    comp = [(1.0, 0.0), (0.0, 1.0), (of / (1 + of), 1 / (1 + of))]
    codt = np.where([False] + [GO.es_liquida(c) for c in cont], 1, cod)      # por una entrada líquida no pasa gas: para él es pared
    for D in dirs:
        m = len(D["borde"])
        for k in ("P1", "P2", "Yo", "Yf", "C"):
            D[k] = np.zeros(m)
        D["dirv"] = D["n_in"].copy()
        D["tipo"] = codt[D["tag"]]
    for k, c in enumerate(cont, start=1):
        t, p = c["t"], c.get("p") or {}
        g = lambda key, d: float(str(p.get(key, d)).replace(",", ".") or d)
        if t in ("in_m", "in_p") and area_p[k] <= 0:
            raise SystemExit(f"la entrada «{c['n']}» no tiene caras en la malla {malla}: ¿es más fina que h = {h * 1e3:g} mm?")
        for D in dirs:
            m = D["tag"] == k
            if not m.any():
                continue
            if t in ("in_m", "in_p"):
                D["P1"][m] = g("m", 0.5) / area_p[k] if t == "in_m" else g("p0", 300) * PSI
                D["P2"][m] = g("T", 300) if t == "in_m" else g("T0", 300)
                D["Yo"][m], D["Yf"][m] = comp[int(p.get("prop", 0))]
                d_ = int(p.get("dir", 0)) if t == "in_m" or GO.es_liquida(c) else 0
                if d_:
                    # dirección: se divide entre su componente normal, así dirv·n = 1 y el caudal no cambia
                    if d_ == 1:
                        o, ej = D["cen"][m], D["n_in"][m]
                        ca, cr, ct = 1.0, 0.0, math.tan(math.radians(g("alfa", 30)))
                    else:
                        if eje is None:
                            raise SystemExit(f"«{c['n']}»: las componentes axial/radial/tangencial necesitan un eje de revolución")
                        o, ej = np.broadcast_to(eje[0], (m.sum(), 3)), np.broadcast_to(eje[1], (m.sum(), 3))
                        ej = ej * np.where((ej * D["n_in"][m]).sum(1, keepdims=True) < 0, -1.0, 1.0)
                        ca, cr, ct = g("uax", 20), g("ur", 0), g("ut", 0)
                    r = D["pos"][m] - o
                    r = r - (r * ej).sum(1, keepdims=True) * ej
                    rn = np.linalg.norm(r, axis=1, keepdims=True)
                    r = np.where(rn > 1e-9, r / np.maximum(rn, 1e-9), 0.0)
                    # tangencial = eje × radial; el eje se toma siempre con el mismo sentido para que α > 0 gire igual en todas
                    s_ = np.where(ej[np.arange(len(ej)), np.abs(ej).argmax(1)] < 0, -1.0, 1.0)[:, None]
                    v = ca * ej + cr * r + ct * np.cross(ej * s_, r)
                    vn = (v * D["n_in"][m]).sum(1, keepdims=True)
                    if (vn <= 1e-6).any():
                        raise SystemExit(f"«{c['n']}»: la dirección pedida no entra al gas en todas sus caras")
                    D["dirv"][m] = v / vn
            elif t == "out":
                D["P1"][m] = g("p", E.OPERACION["p_amb_psi"]) * PSI
                D["P2"][m] = g("T", T_amb)
                D["C"][m] = int(p.get("cond", 0))


def cargar(carpeta, of, malla=None):
    f = malla or carpeta / "malla_3d.npz"
    D = np.load(f)
    if "arbol" in D:                                       # malla adaptativa: celdas de distinto tamaño
        import cfd_arbol
        return cfd_arbol.cargar(D, contornos_al_dia(carpeta, D), of)
    if "normales" not in D:
        raise SystemExit("la malla 3D es de una versión anterior: vuelve a mallar en 3D")
    n = tuple(int(x) for x in D["n"])
    fl = np.unpackbits(D["fluido"], count=int(np.prod(n))).reshape(n).astype(bool)
    lo, h = D["lo"] * 1e-3, float(D["h"]) * 1e-3
    c = D["caras"]
    P = (c[:, :3] + 0.5) * h
    P[np.arange(len(c)), c[:, 3]] = c[np.arange(len(c)), c[:, 3]] * h
    # centro de cada cara del CAD, medido en la malla
    q = D["de_cad"]
    cnt = np.maximum(np.bincount(q), 1)
    cc = np.stack([np.bincount(q, weights=P[:, i]) / cnt for i in range(3)], axis=1)
    tag, nor, cen = [], [], []
    for d in range(3):
        forma = list(n); forma[d] += 1
        m = c[:, 3] == d
        ix = tuple(c[m, :3].T)
        t = np.zeros(forma, np.int16); t[ix] = c[m, 5]
        a = np.zeros(forma + [3], np.float32); a[ix] = D["normales"][m]
        b = np.zeros(forma + [3], np.float32); b[ix] = cc[q[m]]
        tag.append(t); nor.append(a); cen.append(b)
    eje = (D["eje"][0] * 1e-3 - lo, D["eje"][1]) if len(D["eje"]) else None
    M = tabla(fl, h, tag, nor, cen, contornos_al_dia(carpeta, D), of, eje)
    M["lo"] = lo
    return M


def tabla_cuna(fl, nth, h, ang, th0, k, tag, nor, cen, cont, of, T_amb=T_AMB):
    """Como tabla(), para una cuña. tag[d], nor[d], cen[d]: por cara, en la numeración de malla_cuna.vecinos(); normales y centros en
    ejes fijos (s, y, z). Las normales y direcciones que salen de aquí van en las direcciones de cada celda (s, r, θ)."""
    n = np.array(fl.shape)
    N = int(fl.sum())
    num_ = np.full(fl.shape, -1, np.int64)
    num_[fl] = np.arange(N)
    ijk = np.argwhere(fl)
    if fl[:, -1].any():
        raise SystemExit("la malla de la cuña no tiene anillo de margen: vuelve a mallar")
    K = len(cont)
    cod = np.array([0] + [CODIGO.get(c["t"], 1) for c in cont])
    area, area_p = np.zeros(K + 1), np.zeros(K + 1)
    r_c, dth, V = MC.medidas(ijk, nth, h, ang)
    th_c = th0 + (ijk[:, 2] + 0.5) * dth
    a_local = lambda v, th: np.stack([v[:, 0], v[:, 1] * np.cos(th) + v[:, 2] * np.sin(th), v[:, 2] * np.cos(th) - v[:, 1] * np.sin(th)], 1)
    dirs = []
    for d, (A, B) in enumerate(MC.vecinos(num_, nth)):
        act = (A >= 0) | (B >= 0)
        cara_id = np.full(act.shape, -1, np.int64)
        cara_id[act] = np.arange(int(act.sum()))
        L, R = A[act], B[act]
        fijk = np.argwhere(act)
        s, r, th, Ar = MC.caras(d, fijk, nth, h, ang)
        th = th + th0
        borde = np.flatnonzero((L < 0) | (R < 0))
        t = np.maximum(tag[d][act][borde], 1)
        lado = np.where(L[borde] < 0, 1.0, -1.0)
        tb = th[borde]
        e = np.zeros((len(borde), 3))
        if d == 0:
            e[:, 0] = lado
        else:
            e[:, 1], e[:, 2] = (np.cos(tb) * lado, np.sin(tb) * lado) if d == 1 else (-np.sin(tb) * lado, np.cos(tb) * lado)
        nr = nor[d][act][borde].astype(float)
        nr = np.where(np.abs(np.linalg.norm(nr, axis=1, keepdims=True) - 1) < 1e-3, nr, e)
        nr = nr * np.where((nr * e).sum(1, keepdims=True) < 0, -1.0, 1.0)
        peso = np.abs((nr * e).sum(1))
        np.add.at(area, t, Ar[borde] * k); np.add.at(area_p, t, peso * Ar[borde] * k)
        i, j, q = ijk.T
        flo = cara_id[i, j, q]
        if d == 0:
            fhi = cara_id[i + 1, j, q]; fhi2 = fhi
        elif d == 1:                                          # hacia afuera: una cara, o dos si el anillo siguiente es más fino
            raz = nth[np.minimum(j + 1, len(nth) - 1)] // nth[j]
            fhi, fhi2 = cara_id[i, j + 1, q * raz], cara_id[i, j + 1, q * raz + raz - 1]
        else:
            fhi = cara_id[i, j, (q + 1) % nth[j]]; fhi2 = fhi
        dist = np.full(len(L), h) if d < 2 else r * ang / nth[fijk[:, 1]]
        D = dict(L=L, R=R, borde=borde, tag=t, lado=lado, n_in=nr, peso=peso, pos=np.column_stack([s, r * np.cos(th), r * np.sin(th)])[borde], cen=cen[d][act][borde].astype(float),
                 flo=flo, fhi=fhi, vlo=L[flo], vhi=R[fhi], fhi2=fhi2, vhi2=R[fhi2], dos=(fhi2 != fhi).astype(float), A=Ar, dist=dist)
        if d == 1:                                            # junto al eje la vecina de adentro es la del otro lado: a 180°, medio sector más allá si k es impar
            eje_ = j == 0
            q2 = (q + (nth[0] // 2 if k % 2 else 0)) % nth[0]
            D["vlo"] = np.where(eje_, num_[i, 0, q2], D["vlo"])
            D["espejo"] = np.where(eje_, -1.0, 1.0)
        dirs.append(D)
    parametros(dirs, cont, cod, area_p, of, h, (np.zeros(3), np.array([1.0, 0.0, 0.0])), T_amb, "de la cuña")
    for d, D in enumerate(dirs):
        th = np.arctan2(D["pos"][:, 2], D["pos"][:, 1])
        D["n_in"], D["dirv"] = a_local(D["n_in"], th), a_local(D["dirv"], th)
    cil = dict(k=k, nth=nth, ang=ang, th0=th0, r=r_c, dth=dth, V=V, th=th_c)
    return dict(h=h, n=n, N=N, fl=fl, num=num_, ijk=ijk, dirs=dirs, cont=cont, K=K, cod=cod, area=area, area_p=area_p,
                eje=(np.zeros(3), np.array([1.0, 0.0, 0.0])), cil=cil)


def cargar_cuna(carpeta, of, malla=None):
    D = np.load(malla or carpeta / "malla_cuna.npz")
    n = tuple(int(x) for x in D["n"])
    fl = np.unpackbits(D["fluido"], count=int(np.prod(n))).reshape(n).astype(bool)
    h, s0, k, nth, th0 = float(D["h"]) * 1e-3, float(D["s0"]) * 1e-3, int(D["k"]), D["nth"], float(D["th0"])
    o, BL, c, q = D["o"] * 1e-3, D["base"], D["caras"], D["de_cad"]
    cc = (D["centros"] * 1e-3 - o) @ BL.T
    cc[:, 0] -= s0
    tag, nor, cen = [], [], []
    for d in range(3):
        forma = (n[0] + (d == 0), n[1], n[2])
        m = c[:, 3] == d
        ix = tuple(c[m, :3].T)
        t = np.zeros(forma, np.int16); t[ix] = c[m, 4]
        a = np.zeros(forma + (3,), np.float32); a[ix] = D["normales"][m] @ BL.T
        b = np.zeros(forma + (3,)); b[ix] = cc[q[m]]
        tag.append(t); nor.append(a); cen.append(b)
    M = tabla_cuna(fl, nth, h, 2 * math.pi / k, th0, k, tag, nor, cen, contornos_al_dia(carpeta, D), of)
    C = M["cil"]
    C.update(s0=s0, o=o, base=BL, th_ref=float(D["th_ref"]))
    M["x"] = o + np.column_stack([s0 + (M["ijk"][:, 0] + 0.5) * h, C["r"] * np.cos(C["th"]), C["r"] * np.sin(C["th"])]) @ BL     # centros, en el CAD
    return M


def paredes_cuna(M, carpeta, con_q, con_r, motor):
    """Lo mismo que paredes_3d, con las áreas, las normales y las vecinas de la cuña."""
    C, h = M["cil"], M["h"]
    P = {k: [] for k in ("c", "n", "A", "tag", "pos")}
    for D in M["dirs"]:
        i = D["borde"]
        c = np.maximum(D["L"][i], D["R"][i])
        ok = (con_q | con_r)[D["tag"]] & motor[c] & (D["A"][i] > 0)
        P["c"].append(c[ok]); P["n"].append(D["n_in"][ok]); P["A"].append((D["A"][i] * D["peso"])[ok]); P["tag"].append(D["tag"][ok]); P["pos"].append(D["pos"][ok])
    P = {k: np.concatenate(v) for k, v in P.items()}
    c, n = P["c"], P["n"]
    th = C["th"][c]
    s, y, z = (M["ijk"][c, 0] + 0.5 + n[:, 0]) * h, *(C["r"][c] * f + h * (n[:, 1] * f + sg * n[:, 2] * g) for f, g, sg in ((np.cos(th), np.sin(th), -1), (np.sin(th), np.cos(th), 1)))
    m = MC.buscar(M["num"], C["nth"], 0.0, h, C["ang"], C["th0"], s, y, z)
    P["m"] = np.where((m >= 0) & motor[m], m, c)
    sec = np.bincount(M["ijk"][:, 0], weights=motor * C["V"] / h, minlength=int(M["n"][0])) * C["k"]
    P["D"] = np.sqrt(4 / np.pi * sec)[M["ijk"][c, 0]]
    x = (C["o"] + (P["pos"] + [C["s0"], 0, 0]) @ C["base"]) * 1e3 if "o" in C else P["pos"] * 1e3
    P.update(q=con_q[P["tag"]], roz=con_r[P["tag"]], Tw=G2.t_pared(carpeta, M["cont"], P["tag"], x, None))
    return P


def paredes_3d(M, carpeta):
    """Caras de pared con calor o roce, o None (el modelo está explicado en cfd_general.py)."""
    con_q, con_r = G2.pide_pared(M["cont"])
    if not (con_q | con_r).any():
        return None
    N, h = M["N"], M["h"]
    motor = np.ones(N, bool) if M.get("pluma") is None else ~np.asarray(M["pluma"])
    if M.get("cil"):
        return paredes_cuna(M, carpeta, con_q, con_r, motor)
    if M.get("arbol"):
        import cfd_arbol
        return cfd_arbol.paredes(M, carpeta, con_q, con_r, motor)
    C = {k: [] for k in ("c", "n", "A", "tag", "pos")}
    for D in M["dirs"]:
        i = D["borde"]
        c = np.maximum(D["L"][i], D["R"][i])
        ok = (con_q | con_r)[D["tag"]] & motor[c]
        C["c"].append(c[ok]); C["n"].append(D["n_in"][ok]); C["A"].append(h * h * D["peso"][ok]); C["tag"].append(D["tag"][ok]); C["pos"].append(D["pos"][ok])
    P = {k: np.concatenate(v) for k, v in C.items()}
    q = np.floor(M["ijk"][P["c"]] + 0.5 + P["n"]).astype(int)                  # una celda más adentro que la de la pared
    ok = ((q >= 0) & (q < M["n"])).all(1)
    m = np.where(ok, M["num"][tuple(np.clip(q, 0, M["n"] - 1).T)], -1)
    P["m"] = np.where((m >= 0) & motor[m], m, P["c"])
    if M["eje"] is not None:                                                    # diámetro del círculo con el área de cada sección
        s = ((M["ijk"] + 0.5) * h - M["eje"][0]) @ M["eje"][1]
        b = np.floor((s - s.min()) / h + 1e-6).astype(int)
        P["D"] = np.sqrt(4 * h * h / np.pi * np.maximum(np.bincount(b, weights=motor, minlength=b.max() + 1), 1.0))[b[P["c"]]]
    else:
        P["D"] = np.full(len(P["c"]), 4 * motor.sum() * h ** 3 / P["A"].sum())
    P.update(q=con_q[P["tag"]], roz=con_r[P["tag"]], Tw=G2.t_pared(carpeta, M["cont"], P["tag"], (P["pos"] + M.get("lo", 0.0)) * 1e3, None))
    return P


# ------------------------------------------------------------------------------------------- solver
def fisica(gas, kap, tipo):
    """Lo que no depende de la malla: mezcla de gases, estado ↔ variables, flujo entre dos celdas (HLLC) y lo que pasa en un contorno."""
    cpk, Rk = jnp.asarray(gas["cp"], tipo), jnp.asarray(gas["R"], tipo)
    q = float(gas["q"])

    def mezcla(Yo, Yf, Ya):
        Yp = 1 - Yo - Yf - Ya
        cp = Yo * cpk[0] + Yf * cpk[1] + Ya * cpk[2] + Yp * cpk[3]
        R = Yo * Rk[0] + Yf * Rk[1] + Ya * Rk[2] + Yp * Rk[3]
        return cp, R, cp / (cp - R)

    def prim(U):
        rho = jnp.maximum(U[0], 1e-6)
        ir = 1 / rho
        u, v, w = U[1] * ir, U[2] * ir, U[3] * ir
        Yo = jnp.clip(U[5] * ir, 0.0, 1.0)
        Yf = jnp.clip(U[6] * ir, 0.0, 1.0 - Yo)
        Ya = jnp.clip(U[7] * ir, 0.0, 1.0 - Yo - Yf)
        _, _, g = mezcla(Yo, Yf, Ya)
        p = (g - 1) * (U[4] - 0.5 * rho * (u * u + v * v + w * w) - rho * (Yo + Yf) * q)
        return jnp.stack([rho, u, v, w, jnp.maximum(p, 1e2), Yo, Yf, Ya])

    def energia(W, g):
        return W[4] / (g - 1) + W[0] * (W[5] + W[6]) * q + 0.5 * W[0] * (W[1] ** 2 + W[2] ** 2 + W[3] ** 2)

    def cons(W):
        g = mezcla(W[5], W[6], W[7])[2]
        r = W[0]
        return jnp.stack([r, r * W[1], r * W[2], r * W[3], energia(W, g), r * W[5], r * W[6], r * W[7]])

    # A partir de aquí, W[1] es la velocidad normal a la cara y W[2], W[3] las tangenciales.
    def hllc(WL, WR):
        def lado(W):
            g = mezcla(W[5], W[6], W[7])[2]
            return jnp.sqrt(g * W[4] / W[0]), energia(W, g)
        cL, EL = lado(WL)
        cR, ER = lado(WR)
        rL, uL, pL, rR, uR, pR = WL[0], WL[1], WL[4], WR[0], WR[1], WR[4]
        SL, SR = jnp.minimum(uL - cL, uR - cR), jnp.maximum(uL + cL, uR + cR)
        Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))
        izq = Ss >= 0
        W = jnp.where(izq, WL, WR)                            # solo hace falta el lado de donde viene el gas
        S, En = jnp.where(izq, SL, SR), jnp.where(izq, EL, ER)
        r, un, p = W[0], W[1], W[4]
        super_ = jnp.where(izq, SL >= 0, SR <= 0)
        fac = r * (S - un) / (S - Ss)
        Eest = fac * (En / r + (Ss - un) * (Ss + p / (r * (S - un))))
        m = jnp.where(super_, r * un, r * un + S * (fac - r))      # caudal; lo demás viaja con él
        Fn = jnp.where(super_, r * un * un + p, r * un * un + p + S * (fac * Ss - r * un))
        FE = jnp.where(super_, (En + p) * un, (En + p) * un + S * (Eest - En))
        return jnp.stack([m, Fn, m * W[2], m * W[3], FE, m * W[5], m * W[6], m * W[7]])

    def contorno(W, b):
        """Fantasma y flujo impuesto de cada cara de contorno. W: celda de gas; un > 0 = sale del gas."""
        rho, un_d, vt, wt, p, Yo, Yf, Ya = W
        lado = b["lado"]
        un = -lado * un_d
        pared = W.at[1].set(-un_d)
        _, Ri, gi = mezcla(b["Yo"], b["Yf"], 0.0)
        # presión total: del depósito a la presión del interior, isentrópico
        p0 = jnp.maximum(b["P1"], 1e3)
        # Por la cara de un depósito no pasa gas a más de Mach 1: para acelerarlo más hace falta un conducto que se abra. Si adentro hay menos que la
        # presión crítica p* = p0·(2/(γ+1))^(γ/(γ−1)), la cara se queda en p* y el caudal en su máximo (estrangulado), en lugar de seguir bajando.
        pe = jnp.clip(p, p0 * (2 / (gi + 1)) ** (gi / (gi - 1)), p0 * (1 - 1e-6))
        M2 = 2 / (gi - 1) * ((p0 / pe) ** ((gi - 1) / gi) - 1)
        Te = b["P2"] / (1 + 0.5 * (gi - 1) * M2)
        Ve = jnp.sqrt(M2 * gi * Ri * Te)
        cero = jnp.zeros_like(p)
        ent_p = jnp.stack([pe / (Ri * jnp.maximum(Te, 1.0)), *(Ve * b["dirv"]), pe, b["Yo"], b["Yf"], cero])
        # salida
        g = mezcla(Yo, Yf, Ya)[2]
        c = jnp.sqrt(g * p / rho)
        pa = jnp.maximum(b["P1"], 1e2)
        pn = p - kap * (p - pa)                                # no reflejante (C = 1): copia la presión y la jala poco a poco
        sale = W.at[4].set(jnp.where((un < c) & (b["C"] != 2), jnp.where(b["C"] == 1, pn, pa), p))
        ga = cpk[2] / (cpk[2] - Rk[2])
        pi = jnp.minimum(p, pa)
        M2a = 2 / (ga - 1) * ((pa / pi) ** ((ga - 1) / ga) - 1)
        Ta = jnp.maximum(b["P2"], 1.0) / (1 + 0.5 * (ga - 1) * M2a)
        Va = jnp.sqrt(M2a * ga * Rk[2] * Ta)
        entra = jnp.stack([pi / (Rk[2] * Ta), lado * Va, cero, cero, pi, cero, cero, cero + 1])
        entra = jnp.where(b["C"] == 1, jnp.stack([pn / (Rk[2] * jnp.maximum(b["P2"], 1.0)), un_d, vt, wt, pn, cero, cero, cero + 1]), entra)
        t = b["tipo"]
        G = jnp.where(t == 3, ent_p, jnp.where(t == 4, jnp.where(un >= 0, sale, entra), pared))
        # caudal impuesto: m = G·|n·e| hacia dentro; el gas lleva la velocidad real V·dirv y p del interior
        rm = p / (Ri * jnp.maximum(b["P2"], 1.0))
        V = b["P1"] / rm * b["dirv"]
        m = b["P1"] * b["peso"] * lado
        H = p / rm * gi / (gi - 1) + (b["Yo"] + b["Yf"]) * q + 0.5 * (V[0] ** 2 + V[1] ** 2 + V[2] ** 2)
        Fm = jnp.stack([m, m * V[0] + p, m * V[1], m * V[2], m * H, m * b["Yo"], m * b["Yf"], cero])
        return G, Fm

    def minmod(a, b):
        return jnp.where(a * b > 0, jnp.where(jnp.abs(a) < jnp.abs(b), a, b), 0.0)

    return dict(mezcla=mezcla, prim=prim, cons=cons, hllc=hllc, contorno=contorno, minmod=minmod, cpk=cpk, Rk=Rk, q=q)


def salida_blanda(M):
    """Cuánto jala hacia la presión ambiente la salida no reflejante: ver fantasma() en cfd_general.py."""
    return 0.25 / float(np.max(M["n"][:2] if M.get("cil") else M["n"]))


def construir(M, gas, cfl, tau, Dt=0.0, tipo=jnp.float32, liq=None):
    h, N = M["h"], M["N"]
    f_ = lambda a: jnp.asarray(a, tipo)
    i_ = lambda a: jnp.asarray(a, jnp.int32)
    Fi = fisica(gas, salida_blanda(M), tipo)
    mezcla, prim, cons, hllc, contorno, minmod, cpk, q = (Fi[k] for k in ("mezcla", "prim", "cons", "hllc", "contorno", "minmod", "cpk", "q"))
    so, sf = float(gas["so"]), float(gas["sf"])
    cil = M.get("cil")
    TOPE = []
    for d, D in enumerate(M["dirs"]):
        propia = np.arange(N)
        ok = (D["vlo"] >= 0) & (D["vhi"] >= 0)                # pendiente solo si las dos vecinas son de gas
        if cil:
            ok &= D["vhi2"] >= 0
        L, R = D["L"], D["R"]
        TOPE.append(dict(vlo=i_(np.where(ok, D["vlo"], propia)), vhi=i_(np.where(ok, D["vhi"], propia)), flo=i_(D["flo"]), fhi=i_(D["fhi"]),
                         L=i_(np.where(L < 0, R, L)), R=i_(np.where(R < 0, L, R)), inter=f_((L >= 0) & (R >= 0)),
                         borde=i_(D["borde"]), perm=np.array([0, 1 + d, 1 + (d + 1) % 3, 1 + (d + 2) % 3, 4, 5, 6, 7])))
        if cil:
            TOPE[-1].update(vhi2=i_(np.where(ok, D["vhi2"], propia)), fhi2=i_(D["fhi2"]), dos=f_(D["dos"]), A=f_(D["A"]), dist=f_(D["dist"]))
            if "espejo" in D:                                 # del otro lado del eje, las direcciones radial y tangencial apuntan al revés
                TOPE[-1]["espejo"] = f_(np.where(np.isin(np.arange(NV), [1, 3 - d])[:, None], D["espejo"], 1.0))
    if cil:
        r_c, vol = f_(cil["r"]), f_(cil["V"])
        inv_arco = f_(np.where(cil["nth"][M["ijk"][:, 1]] > 1, 1 / (cil["r"] * cil["dth"]), 0.0))      # una sola celda en θ: nada cruza en θ
        dt_dif = 0.12 * min(h, float((cil["r"] * cil["dth"])[cil["nth"][M["ijk"][:, 1]] > 1].min(initial=h))) ** 2
    B = [dict(tipo=i_(D["tipo"]), lado=f_(D["lado"]), P1=f_(D["P1"]), P2=f_(D["P2"]), Yo=f_(D["Yo"]), Yf=f_(D["Yf"]), C=f_(D["C"]),
              peso=f_(D["peso"]), dirv=f_(np.roll(D["dirv"], -d, axis=1).T)) for d, D in enumerate(M["dirs"])]

    pared = G2.fuente_pared(mezcla, M["pared"]) if M.get("pared") is not None else None

    def flujo_dir(W, T, b):
        """Flujo (en ejes x, y, z) por m² en todas las caras de una dirección."""
        Wd = W[T["perm"]]
        lo, hi = Wd[:, T["vlo"]], Wd[:, T["vhi"]]
        if cil:
            lo = lo * T["espejo"] if "espejo" in T else lo
            hi = 0.5 * (hi + Wd[:, T["vhi2"]])
        s = 0.5 * minmod(Wd - lo, hi - Wd)
        L, R, i = T["L"], T["R"], T["borde"]
        WL, WR = (Wd + s)[:, L], (Wd - s)[:, R]
        lado = b["lado"]
        Wf = Wd[:, L[i]]                                      # en el contorno L = R = la celda de gas (sin pendiente)
        G, Fm = contorno(Wf, b)
        WL = WL.at[:, i].set(jnp.where(lado > 0, G, Wf))
        WR = WR.at[:, i].set(jnp.where(lado < 0, G, Wf))
        F = hllc(WL, WR)
        F = F.at[:, i].set(jnp.where(b["tipo"] == 2, Fm, F[:, i]))
        if Dt > 0:
            cp, Rm, _ = mezcla(Wd[5], Wd[6], Wd[7])
            X = jnp.stack([Wd[4] / (Wd[0] * Rm), Wd[5], Wd[6], Wd[7]])
            XL, XR = X[:, L], X[:, R]
            kf = 0.5 * (Wd[0][L] + Wd[0][R]) * Dt / (T["dist"] if cil else h) * T["inter"]
            Tf, cpf = 0.5 * (XL[0] + XR[0]), 0.5 * (cp[L] + cp[R])
            J = -kf * (XR - XL)
            Jp = -(J[1] + J[2] + J[3])
            JE = J[1] * (cpk[0] * Tf + q) + J[2] * (cpk[1] * Tf + q) + J[3] * cpk[2] * Tf + Jp * cpk[3] * Tf + cpf * J[0]
            F = F.at[4:].add(jnp.stack([JE, J[1], J[2], J[3]]))
        return F[jnp.asarray(np.argsort(T["perm"]))]

    def rhs(U, B):
        W = prim(U)
        div = 0.0
        for T, b in zip(TOPE, B):
            F = flujo_dir(W, T, b)
            if cil:
                F = F * T["A"]
                div = div + F[:, T["fhi"]] + T["dos"] * F[:, T["fhi2"]] - F[:, T["flo"]]
            else:
                div = div + F[:, T["fhi"]] - F[:, T["flo"]]
        om = W[0] * jnp.minimum(W[5] / so, W[6] / sf) / tau
        k = -div / (vol if cil else h)
        if cil:
            k = k.at[2].add((W[4] + W[0] * W[3] ** 2) / r_c).at[3].add(-W[0] * W[2] * W[3] / r_c)
        if pared is not None:
            fz, qw = pared(W[0], W[1:4], W[4], W[5], W[6], W[7])
            k = k.at[1:4].add(fz / (vol if cil else h ** 3)).at[4].add(qw / (vol if cil else h ** 3))
        return k.at[5].add(-so * om).at[6].add(-sf * om), W

    def dt_de(W):
        g = mezcla(W[5], W[6], W[7])[2]
        c = jnp.sqrt(g * W[4] / W[0])
        if cil:
            dt = cfl / jnp.max((jnp.abs(W[1]) + jnp.abs(W[2]) + 2 * c) / h + (jnp.abs(W[3]) + c) * inv_arco)
            return jnp.minimum(dt, dt_dif / Dt) if Dt > 0 else dt
        dt = cfl * h / jnp.max(jnp.abs(W[1]) + jnp.abs(W[2]) + jnp.abs(W[3]) + 3 * c)
        return jnp.minimum(dt, 0.12 * h * h / Dt) if Dt > 0 else dt      # difusión explícita en 3D: Δt < h²/(6·D)

    @jax.jit
    def avanzar(U, n, B):
        def cuerpo(_, c):
            U, t, _ = c
            k1, W = rhs(U, B)
            dt = dt_de(W)
            U1 = U + dt * k1
            k2, _ = rhs(U1, B)
            return 0.5 * (U + U1 + dt * k2), t + dt, dt
        z = jnp.zeros((), tipo)
        return jax.lax.fori_loop(0, n, cuerpo, (U, z, z))

    gotas = GO.construir(M, liq, dict(mezcla=mezcla), dict(v=(1, 2, 3), p=4, Y=(5, 6, 7)), gas, cil["V"] * cil["k"] if cil else np.full(N, h ** 3), tipo) if liq else None

    @jax.jit
    def avanzar_g(U, P, n, B):
        """Con gotas: el gas da su paso y después las gotas el suyo, con el gas del principio del paso."""
        def cuerpo(_, c):
            U, P, t, _ = c
            k1, W = rhs(U, B)
            dt = dt_de(W)
            U1 = U + dt * k1
            k2, _ = rhs(U1, B)
            U, P = gotas["paso"](0.5 * (U + U1 + dt * k2), P, W, dt)
            return U, P, t + dt, dt
        z = jnp.zeros((), tipo)
        return jax.lax.fori_loop(0, n, cuerpo, (U, P, z, z))

    return dict(prim=prim, cons=cons, rhs=jax.jit(rhs), avanzar=avanzar, avanzar_g=avanzar_g, gotas=gotas, mezcla=mezcla, dt_de=jax.jit(dt_de),
                flujos=lambda W, B: [flujo_dir(W, T, b) for T, b in zip(TOPE, B)], todo_pared=lambda B: [dict(b, tipo=jnp.ones_like(b["tipo"])) for b in B],
                pared=pared and (lambda W, B: pared(W[0], W[1:4], W[4], W[5], W[6], W[7])), B=B, tipo=tipo)


# ------------------------------------------------------------------------------------------- estado inicial y diagnóstico
def mascara_pluma(M, carpeta):
    """Celdas del recinto (al otro lado de la boca que el motor), o None si no hay recinto."""
    f = carpeta / "gas_seccion.json"
    sec = json.loads(f.read_text()) if f.exists() else {}
    rec = sec.get("recinto") or {}
    tapa = next((t for t in sec.get("tapas", []) if t["id"] == rec.get("desde")), None)
    if not (rec.get("on") and tapa):
        return None
    x = M["x"] if "x" in M else M["lo"] + (M["ijk"] + 0.5) * M["h"]                 # en la adaptativa, el corte de la boca puede pasar por media celda: decide su centro
    o, a = np.array(tapa["centro"]) * 1e-3, np.array(tapa["normal"])
    return ((x - o) @ a) * float((np.array(sec["semilla"]) * 1e-3 - o) @ a) < 0


def estado_inicial(M, gas, S, modo, p_ini):
    N = M["N"]
    W = np.zeros((NV, N))
    pa = E.OPERACION["p_amb_psi"] * PSI
    aire = np.full(N, modo == "aire")
    if M.get("pluma") is not None:
        aire |= M["pluma"]
    W[0] = np.where(aire, pa / (gas["R"][2] * T_AMB), p_ini / (gas["R"][3] * gas["Tc"]))
    W[4] = np.where(aire, pa, p_ini)
    W[7] = np.where(aire, 1.0, 0.0)
    return S["cons"](jnp.asarray(W, S["tipo"]))


def datos_diag(M, tipo, tam=None):
    """Lo que el diagnóstico necesita de la malla: áreas, volúmenes, qué celdas son motor y qué caras son la boca. Con `tam` (malla que
    cambia durante la corrida), rellenos hasta ese tamaño con caras y celdas que no cuentan."""
    K, h, N = M["K"], M["h"], M["N"]
    cil, var = M.get("cil"), M.get("cil") or M.get("arbol")
    n = tam["N"] if tam else N
    lle = lambda a, m, v=0: jnp.asarray(np.concatenate([a, np.full(np.shape(a)[:-1] + (m - np.shape(a)[-1],), v, np.asarray(a).dtype)], -1) if tam else a)
    ents = [k for k in range(1, K + 1) if M["cod"][k] in (2, 3)]
    pegadas = np.zeros((len(ents), N), bool)
    for D in M["dirs"]:
        celda = np.where(D["L"] < 0, D["R"], D["L"])[D["borde"]]
        for j, k in enumerate(ents):
            pegadas[j, celda[D["tag"] == k]] = True
    veces = cil["k"] if cil else 1
    Z = dict(pegadas=lle(pegadas, n), et=None)
    if var:                                                    # área de cada cara y volumen de cada celda (de la vuelta completa, si es una cuña)
        Z["AR"] = [lle(D["A"] * veces, tam[f"F{d}"] if tam else 0, 0.0) for d, D in enumerate(M["dirs"])]
        Z["VO"] = lle((cil["V"] if cil else M["V"]) * veces, n, 0.0)
    if cil:
        Z["et"] = jnp.asarray(np.tile([[0.0], [0.0], [1.0]], (1, N)), tipo)
    elif M["eje"] is not None:                                 # giro alrededor del eje del motor
        x = (M["x"] - M["lo"] if M.get("arbol") else (M["ijk"] + 0.5) * h) - M["eje"][0]
        a = M["eje"][1]
        r = x - (x @ a)[:, None] * a
        Z["et"] = lle((np.cross(a, r) / np.maximum(np.linalg.norm(r, axis=1), 1e-9)[:, None]).T, n, 0.0).astype(tipo)
    # Con recinto, el empuje se mide en la boca (caras entre motor y pluma) y no en el borde lejano, y la cámara es solo el
    # lado del motor. BC[d] = (cara, +1/−1): sentido en que el gas sale del motor.
    pl = M.get("pluma")
    Z["TB"], Z["BC"] = [], []
    for d, D in enumerate(M["dirs"]):
        sal = D["tipo"] == 4
        nb, fz = (tam[f"b{d}"], tam[f"F{d}"] - 1) if tam else (0, 0)
        if pl is not None:
            sal = sal & ~pl[np.where(D["L"] < 0, D["R"], D["L"])[D["borde"]]]
            q = np.flatnonzero((D["L"] >= 0) & (D["R"] >= 0) & (pl[D["L"]] != pl[D["R"]]))
            nq = max(len(q), tam.setdefault(f"boca{d}", int(1.5 * len(q)) + 64)) if tam else 0
            Z["BC"].append((lle(q, nq, fz), lle(np.where(pl[D["R"][q]], 1.0, -1.0), nq, 0.0)))
        Z["TB"].append((lle(D["tag"], nb), lle(D["borde"], nb, fz), lle(D["lado"], nb, 1.0), lle(sal, nb, False), lle(D["P1"], nb, 0.0)))
    Z["motor"] = lle(np.ones(N, bool) if pl is None else ~pl, n, False)
    Z["real"] = lle(np.ones(N, bool), n, False)
    return Z


def construir_diag(M, S):
    K, h, N = M["K"], M["h"], M["N"]
    ents = [k for k in range(1, K + 1) if M["cod"][k] in (2, 3)]
    cil, var, pl, con_eje = M.get("cil"), bool(M.get("cil") or M.get("arbol")), M.get("pluma"), M.get("cil") or M["eje"] is not None
    p_amb = E.OPERACION["p_amb_psi"] * PSI
    if pl is not None:
        p_amb = next((float(D["P1"][D["tipo"] == 4][0]) for D in M["dirs"] if (D["tipo"] == 4).any()), p_amb)

    @jax.jit
    def diag_(U, B, Z):
        W = S["prim"](U)
        AR, VO, et, motor, pegadas = Z.get("AR"), Z.get("VO"), Z["et"], Z["motor"], Z["pegadas"]
        md, Fz, mb = jnp.zeros(K + 1), jnp.zeros(3), 0.0
        for d, ((tag, i, lado, sal, pa), F_) in enumerate(zip(Z["TB"], S["flujos"](W, B))):
            F_ = F_.astype(jnp.float64)
            F = F_[:, i]
            Ab = AR[d][i] if var else h * h
            if Z["BC"]:
                q, sg = Z["BC"][d]
                Aq = AR[d][q] if var else h * h
                mb = mb + (sg * F_[0, q] * Aq).sum() if var else mb + (sg * F_[0, q]).sum() * h * h
                Fz = Fz - ((F_[1:4, q] - jnp.zeros((3, 1)).at[d].set(1.0) * p_amb) * sg * Aq).sum(1)
            md = md.at[tag].add(lado * F[0] * Ab)
            emp = (F[1:4] - jnp.zeros((3, 1)).at[d].set(1.0) * pa) * (-lado) * Ab       # lo que se lleva el gas por la salida
            Fz = Fz - jnp.where(sal, emp, 0.0).sum(1)                                    # el motor recibe lo contrario
        if cil:                                                # sumadas las k cuñas, lo que no va por el eje se anula
            Fz = Fz * jnp.array([1.0, 0.0, 0.0])
        W = W.astype(jnp.float64)
        _, R, g = S["mezcla"](W[5], W[6], W[7])
        T = W[4] / (W[0] * R)
        Mach = jnp.sqrt((W[1] ** 2 + W[2] ** 2 + W[3] ** 2) * W[0] / (g * W[4]))
        Yp = 1 - W[5] - W[6] - W[7]
        # La cámara es donde está casi todo el gas lento. Los conductos de alimentación también tienen gas lento, a otra presión, pero poco: por eso
        # no se promedia todo, sino lo que está cerca de la mediana por volumen (la presión que deja la mitad del gas lento a cada lado).
        lento = motor & (Mach < 0.3)
        lento = jnp.where(lento.any(), lento, motor)
        orden = jnp.argsort(W[4])
        ac = jnp.cumsum(jnp.where(lento, VO if var else 1.0, 0.0)[orden])
        med = W[4][orden[jnp.searchsorted(ac, 0.5 * ac[-1])]]
        cam = lento & (jnp.abs(W[4] - med) <= 0.25 * med)
        if var:
            media = lambda m, a: jnp.sum(jnp.where(m, a * VO, 0.0)) / jnp.maximum(jnp.sum(jnp.where(m, VO, 0.0)), 1e-30)
            total = lambda a: jnp.sum(a * VO)
        else:
            media = lambda m, a: jnp.sum(jnp.where(m, a, 0.0)) / jnp.maximum(jnp.sum(m), 1)
            total = lambda a: jnp.sum(a) * h ** 3
        ut = (W[1:4] * et).sum(0) if con_eje else jnp.zeros(W.shape[1])
        return dict(mdot=md, mboca=mb, F=Fz, pc=media(cam, W[4]), p_ent=jnp.array([media(m, W[4]) for m in pegadas]) if ents else jnp.zeros(0),
                    pm=media(Z["real"], W[4]) if var else jnp.mean(W[4]), masa=total(W[0]), Tmax=jnp.max(T), Mmax=jnp.max(Mach), pmin=jnp.min(jnp.where(Z["real"], W[4], jnp.inf)),
                    M_aire=jnp.max(jnp.where(W[7] > 0.95, Mach, 0.0)), wmax=jnp.max(jnp.abs(ut)), T=T, p=W[4], M=Mach, Yp=Yp, ut=ut,
                    u=W[1], v=W[2], w=W[3], Yo=W[5], Yf=W[6], sin_quemar=total(W[0] * (W[5] + W[6])))
    def diag(U, B):
        return diag_(U, B, diag.Z)

    diag.Z = datos_diag(M, S["tipo"], S.get("tam"))
    diag.entradas = [M["cont"][k - 1]["n"] for k in ents]
    return diag


# ------------------------------------------------------------------------------------------- cortes para la interfaz
def lamina(M):
    """Dos cortes a lo largo del motor (planos perpendiculares) y, a la derecha, tres transversales.
    Devuelve el número de celda de cada píxel (−1 = no es gas) y la descripción de los cortes."""
    if M.get("cil"):
        return lamina_cuna(M)
    if M.get("arbol"):
        return lamina_arbol(M)
    fl, num_, n, h = M["fl"], M["num"], M["n"], M["h"]
    cont = np.isin(M["cod"], [2, 3])
    if M["eje"] is not None and np.abs(M["eje"][1]).max() > 0.999:
        a = int(np.abs(M["eje"][1]).argmax())
        c = np.floor(M["eje"][0] / h + 1e-6).astype(int)
    else:
        a = int(np.argmax(n))
        c = M["ijk"].mean(0).astype(int)
    b1, b2 = (a + 1) % 3, (a + 2) % 3
    xe = [D["pos"][cont[D["tag"]]][:, a] for D in M["dirs"]]
    xe = np.concatenate(xe)
    voltear = bool(len(xe) and xe.mean() > n[a] * h / 2)
    largos = []
    for fijo, vert in ((b2, b1), (b1, b2)):
        A = np.take(num_, np.clip(c[fijo], 0, n[fijo] - 1), axis=fijo)       # quedan los ejes a y vert, en orden
        A = A if vert < a else A.T
        A = A[::-1]
        largos.append(A[:, ::-1] if voltear else A)
    ac = np.cumsum(fl.sum(axis=(b1, b2)))
    sitios = [int(np.searchsorted(ac, f * ac[-1])) for f in (0.12, 0.5, 0.95)]
    if voltear:
        sitios = [int(np.searchsorted(ac, f * ac[-1])) for f in (0.88, 0.5, 0.05)]
    tr = []
    for k in sitios:
        A = np.take(num_, k, axis=a)                                          # ejes b1, b2 en orden de índice
        tr.append((A if b1 < b2 else A.T)[::-1])
    sep = 4
    izq = np.full((largos[0].shape[0] + sep + largos[1].shape[0], n[a]), -1, np.int64)
    izq[:largos[0].shape[0]] = largos[0]; izq[largos[0].shape[0] + sep:] = largos[1]
    alto = max(izq.shape[0], tr[0].shape[0])
    der = np.full((alto, sum(t.shape[1] for t in tr) + sep * 3), -1, np.int64)
    x0, y0 = sep, (alto - tr[0].shape[0]) // 2
    for t in tr:
        der[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
        x0 += t.shape[1] + sep
    if izq.shape[0] < alto:
        izq = np.vstack([izq, np.full((alto - izq.shape[0], izq.shape[1]), -1)])
    e = "xyz"
    pos = [round(float((M["lo"][a] + (k + 0.5) * h) * 1e3), 1) for k in sitios] if "lo" in M else sitios
    txt = (f"Izquierda: dos cortes a lo largo de {e[a]} (vertical {e[b1]} arriba, {e[b2]} abajo). "
           f"Derecha: cortes transversales en {e[a]} = {', '.join(map(str, pos))} mm.")
    return np.hstack([izq, der]), voltear, txt


def lamina_cuna(M):
    """Lo mismo para la cuña, con la vuelta completa: a lo largo, por el centro y por el borde de la cuña; a la derecha, tres
    transversales. Los píxeles son cuadrados de lado h, y cada uno enseña la celda en la que cae."""
    C, h, (nx, nr, _) = M["cil"], M["h"], M["n"]
    en = lambda s, y, z: MC.buscar(M["num"], C["nth"], 0.0, h, C["ang"], C["th0"], s, y, z)
    con = np.isin(M["cod"], [2, 3])
    xe = np.concatenate([D["pos"][con[D["tag"]]][:, 0] for D in M["dirs"]])
    voltear = bool(len(xe) and xe.mean() > nx * h / 2)
    nr = int(M["ijk"][:, 1].max()) + 2
    s, y = (np.arange(nx) + 0.5) * h, (nr - np.arange(2 * nr) - 0.5) * h
    if voltear:
        s = s[::-1]
    Y, S_ = np.meshgrid(y, s, indexing="ij")
    ref = C.get("th_ref", C["th0"] + C["ang"] / 2)
    sep = 4
    largos = [en(S_, Y * np.cos(t), Y * np.sin(t)) for t in (ref, ref + C["ang"] / 2)]
    izq = np.vstack([largos[0], np.full((sep, nx), -1), largos[1]])
    ac = np.cumsum(np.bincount(M["ijk"][:, 0], weights=C["V"], minlength=nx))
    sitios = [int(np.searchsorted(ac, f * ac[-1])) for f in ((0.88, 0.5, 0.05) if voltear else (0.12, 0.5, 0.95))]
    Yt, Zt = np.meshgrid(y, -y, indexing="ij")
    der = np.full((izq.shape[0], 3 * (2 * nr + sep)), -1, np.int64)
    y0 = (izq.shape[0] - 2 * nr) // 2
    for i, k in enumerate(sitios):
        x0 = sep + i * (2 * nr + sep)
        der[y0:y0 + 2 * nr, x0:x0 + 2 * nr] = en(np.full(Yt.shape, (k + 0.5) * h), Yt, Zt)
    pos = [round((C.get("s0", 0.0) + (k + 0.5) * h) * 1e3, 1) for k in sitios]
    txt = (f"Izquierda: dos cortes a lo largo del eje, por el centro de la cuña (arriba, θ = {math.degrees(ref) % 360:.0f}°) y por su borde (abajo). "
           f"Derecha: cortes transversales en s = {', '.join(map(str, pos))} mm. Se calcula una cuña de {360 / C['k']:g}° y se dibuja la vuelta completa.")
    return np.hstack([izq, der]), voltear, txt


def corte_arbol(M):
    """Qué cortes se dibujan de una malla adaptativa: tamaño de píxel, caja, eje largo, centro y sitios de los cortes transversales (m, desde la
    esquina de la malla). Se decide una vez y se guarda con la corrida: la malla puede cambiar y la imagen sigue siendo la misma vista."""
    x, hc, n = M["x"] - M["lo"], M["hc"], M["n"] * M["h"]
    ini, fin = (x - hc[:, None] / 2).min(0), (x + hc[:, None] / 2).max(0)
    if M["eje"] is not None and np.abs(M["eje"][1]).max() > 0.999:
        a, c = int(np.abs(M["eje"][1]).argmax()), np.array(M["eje"][0])
    else:
        a, c = int(np.argmax(fin - ini)), np.average(x, axis=0, weights=M["V"])
    b1, b2 = (a + 1) % 3, (a + 2) % 3
    px = max((fin[a] - ini[a]) / 1100, hc.min())
    con = np.isin(M["cod"], [2, 3])
    xe = np.concatenate([D["pos"][con[D["tag"]]][:, a] for D in M["dirs"]])
    voltear = bool(len(xe) and xe.mean() > 0.5 * (ini[a] + fin[a]))
    o = np.argsort(x[:, a])
    acm = np.cumsum((M["V"] * (1.0 if M.get("pluma") is None else ~M["pluma"]))[o])
    s = [float(x[o[np.searchsorted(acm, f * acm[-1])], a]) for f in ((0.98, 0.5, 0.02) if voltear else (0.02, 0.5, 0.98))]
    e = "xyz"
    txt = (f"Izquierda: dos cortes a lo largo de {e[a]} (vertical {e[b1]} arriba, {e[b2]} abajo). "
           f"Derecha: cortes transversales en {e[a]} = {', '.join(f'{(M['lo'][a] + q) * 1e3:.1f}' for q in s)} mm.")
    # el eje cae justo entre dos celdas: el corte pasa un pelo al lado
    return dict(a=a, px=float(px), ini=ini.tolist(), fin=fin.tolist(), c=(c + 1e-3 * hc.min()).tolist(), sitios=s, voltear=voltear, lo=M["lo"].tolist()), voltear, txt


def pixeles(C):
    """Posición (alto, ancho, 3) de cada píxel del corte C de corte_arbol(); NaN = nada. Las filas de arriba son el primer corte a lo largo."""
    a, px, ini, fin, c, s, voltear = (C[k] for k in ("a", "px", "ini", "fin", "c", "sitios", "voltear"))
    b1, b2 = (a + 1) % 3, (a + 2) % 3
    A_ = np.arange(ini[a] + px / 2, fin[a], px)
    A_ = A_[::-1] if voltear else A_
    en = lambda k: np.arange(ini[k] + px / 2, fin[k], px)

    def plano(i, u, j, v, k, w):
        P = np.zeros((len(v), len(u), 3))
        P[..., i], P[..., j], P[..., k] = u[None], v[:, None], w
        return P
    izq = [plano(a, A_, b1, en(b1)[::-1], b2, c[b2]), plano(a, A_, b2, en(b2)[::-1], b1, c[b1])]
    der = [plano(min(b1, b2), en(min(b1, b2)), max(b1, b2), en(max(b1, b2))[::-1], a, q) for q in s]
    sep = 4
    nada = lambda f, g: np.full((f, g, 3), np.nan)
    I = np.concatenate([izq[0], nada(sep, len(A_)), izq[1]], 0)
    alto = max(len(I), len(der[0]))
    D = nada(alto, sum(q.shape[1] for q in der) + sep * 3)
    x0, y0 = sep, (alto - len(der[0])) // 2
    for q in der:
        D[y0:y0 + len(q), x0:x0 + q.shape[1]] = q
        x0 += q.shape[1] + sep
    if len(I) < alto:
        I = np.concatenate([I, nada(alto - len(I), I.shape[1])], 0)
    return np.concatenate([I, D], 1)


def celdas_de(M, P):
    """Celda de cada píxel, −1 = no es gas."""
    import cfd_arbol
    img = np.full(P.shape[:2], -1, np.int64)
    m = np.isfinite(P[..., 0])
    img[m] = cfd_arbol.buscar(M, P[m])
    return img


def lamina_arbol(M):
    C, voltear, txt = corte_arbol(M)
    return celdas_de(M, pixeles(C)), voltear, txt


def volumenes(M):
    """Volumen de cada celda (del motor entero, si es una cuña)."""
    return M["cil"]["V"] * M["cil"]["k"] if M.get("cil") else M["V"] if M.get("arbol") else np.full(M["N"], M["h"] ** 3)


def gas_entero(M, d, tipo, rho_l=None, P=None, malla=False):
    """El gas de todas las celdas en un instante, para guardarlo en su cuadro (vol_*): T [K], p [kPa], Mach, velocidad [m/s] y fracciones de
    oxidante, combustible y productos (el resto es aire). Velocidad: x, y, z del CAD; en la cuña, axial, radial y de giro de cada celda.
    p va en kPa. Con líquido: vol_liq [kg/m³] y las gotas, una columna por paquete (gota_X en mm del CAD,
    gota_m: masa del paquete, gota_n: cuántas gotas son, gota_T, gota_v). malla: también las celdas, si la malla cambia durante la corrida."""
    N = M["N"]
    V = {"vol_" + k: (np.asarray(d[k])[:N] * (1e-3 if k == "p" else 1.0)).astype(tipo) for k in ("T", "p", "M", "u", "v", "w", "Yo", "Yf", "Yp")}
    if malla:
        V.update(vol_nivel=M["nivel"].astype(np.int8), vol_ijk=M["ijk"].astype(np.int32))
    if rho_l is not None:
        V["vol_liq"] = np.asarray(rho_l)[:N].astype(tipo)
        q = np.flatnonzero(np.asarray(P["m"]) > 0)
        X, C = np.asarray(P["X"])[:, q].T, M.get("cil")
        X = C["o"] + (X + [C["s0"], 0, 0]) @ C["base"] if C else X + M["lo"]
        V.update(gota_X=(X.T * 1e3).astype(np.float32), gota_g=np.asarray(P["g"])[q].astype(np.int8),
                 **{"gota_" + k: np.asarray(P[k])[..., q].astype(np.float32) for k in ("m", "n", "T", "v")})
    return V


def pintar(img, campo, rango, cmap, liq=None):
    import matplotlib
    lo, hi = rango
    x = np.clip((np.asarray(campo) - lo) / max(hi - lo, 1e-30), 0, 1)
    rgba = (matplotlib.colormaps[cmap](x) * 255).astype(np.uint8)
    out = np.zeros(img.shape + (4,), np.uint8)
    m = img >= 0
    out[m] = rgba[img[m]]
    if liq is not None:
        out[m] = GO.pintar_gotas(out[m], liq[0][img[m]], liq[1])
    return out


# ------------------------------------------------------------------------------------------- pruebas de puerta
def _caja(n, h, tipos=None, of=2.0, eje=None, params=None):
    """Caja recta de gas; tipos = {(dirección, extremo 0|1): (tipo, parámetros)}; lo demás, pared."""
    fl = np.ones(n, bool)
    cont, tag, nor, cen = [dict(n="pared", t="wall", p={})], [], [], []
    for d in range(3):
        f = list(n); f[d] += 1
        t = np.zeros(f, np.int16)
        for (dd, ex), (tt, pp) in (tipos or {}).items():
            if dd == d:
                cont.append(dict(n=f"{tt}{len(cont)}", t=tt, p=pp))
                sl = [slice(None)] * 3; sl[d] = -ex if ex == 0 else n[d]
                t[tuple(sl)] = len(cont)
        tag.append(t); nor.append(np.zeros(f + [3], np.float32)); cen.append(np.zeros(f + [3], np.float32))
    return tabla(fl, h, tag, nor, cen, cont, of, eje)


def _sod_exacto(x, t, g=1.4):
    from scipy.optimize import brentq
    r1, p1, r4, p4 = 1.0, 1e5, 0.125, 1e4
    c1, c4 = math.sqrt(g * p1 / r1), math.sqrt(g * p4 / r4)
    u_r = lambda p: 2 * c1 / (g - 1) * (1 - (p / p1) ** ((g - 1) / (2 * g)))
    u_s = lambda p: (p - p4) * math.sqrt(2 / (r4 * ((g + 1) * p + (g - 1) * p4)))
    ps = brentq(lambda p: u_r(p) - u_s(p), p4, p1)
    us = u_r(ps)
    r2 = r1 * (ps / p1) ** (1 / g)
    r3 = r4 * ((g + 1) * ps + (g - 1) * p4) / ((g - 1) * ps + (g + 1) * p4)
    vs, c2 = r3 * us / (r3 - r4), c1 - (g - 1) / 2 * us
    s = x / t
    rab = r1 * (2 / (g + 1) - (g - 1) / ((g + 1) * c1) * s) ** (2 / (g - 1))
    return np.where(s < -c1, r1, np.where(s < us - c2, rab, np.where(s < us, r2, np.where(s < vs, r3, r4))))


def pruebas(tipo):
    gas = dict(cp=[900.0, 1700.0, 1004.5, 1900.0], R=[189.0, 190.0, 287.0, 330.0], q=3e6, so=2 / 3, sf=1 / 3, Tc=2200.0)
    f64 = tipo == jnp.float64
    malas = 0

    def dice(ok, txt):
        nonlocal malas
        malas += not ok
        print(("  ok    " if ok else "  FALLA ") + txt, flush=True)

    # 1 · conservación en una caja cerrada con un salto fuerte, reacción y difusión: ρ, E y átomos no cambian
    M = _caja((16, 12, 10), 1e-3)
    S = construir(M, gas, 0.4, 3e-5, 0.01, tipo)
    W = np.zeros((NV, M["N"]))
    x = M["ijk"] / M["n"]
    W[0], W[4] = np.where(x[:, 0] < 0.4, 8.0, 1.0), np.where(x[:, 1] < 0.5, 2e6, 2e5)
    W[1:4] = 200 * np.sin(2 * np.pi * x.T + 1.0)
    W[5], W[6] = np.where(x[:, 2] < 0.5, 0.8, 0.1), np.where(x[:, 2] < 0.5, 0.05, 0.6)
    U0 = S["cons"](jnp.asarray(W, tipo))
    U, t, _ = S["avanzar"](U0, 200, S["B"])
    s0, s1 = np.asarray(U0, float).sum(1), np.asarray(U, float).sum(1)
    e = max(abs(s1[0] / s0[0] - 1), abs(s1[4] / s0[4] - 1))
    dice(e < (1e-12 if f64 else 2e-5), f"caja cerrada, 200 pasos: masa y energía cambian {e:.1e}")
    dif = (s0[5] - s1[5]) / gas["so"] - (s0[6] - s1[6]) / gas["sf"]
    dice(abs(dif) / s0[0] < (1e-12 if f64 else 5e-5) and s1[5] < s0[5],
         f"se quema en proporción O/F: desajuste {abs(dif) / s0[0]:.1e}; quemado {100 * (1 - (s1[5] + s1[6]) / (s0[5] + s0[6])):.0f} %")

    # 1b · tubo recto de un depósito a la atmósfera: sale estrangulado (Mach 1), con ṁ = A·p0·√(γ/RT0)·(2/(γ+1))^((γ+1)/(2(γ−1))); y con poca
    #      diferencia de presión, el caudal isentrópico
    p0, T0, R_, g_ = 400 * PSI, 300.0, gas["R"][0], gas["cp"][0] / (gas["cp"][0] - gas["R"][0])
    for p_s, nom in ((14.7, "a la atmósfera"), (360.0, "con 0.9 de p0 a la salida")):
        M = _caja((40, 3, 3), 1e-3, {(0, 0): ("in_p", dict(p0="400", T0="300", T="300", prop=0)), (0, 1): ("out", dict(p=str(p_s), T="284"))})
        S = construir(M, gas, 0.4, 3e-5, 0.0, tipo)
        W = np.zeros((NV, M["N"])); W[4] = p_s * PSI; W[5] = 1.0; W[0] = W[4] / (R_ * T0)
        U, t, _ = S["avanzar"](S["cons"](jnp.asarray(W, tipo)), 6000, S["B"])
        Wf = np.asarray(S["prim"](U), float)
        md, pc = float((Wf[0] * Wf[1]).mean()), p0 * (2 / (g_ + 1)) ** (g_ / (g_ - 1))
        x = max(p_s * PSI, pc) / p0
        ex = p0 / math.sqrt(R_ * T0) * x ** (1 / g_) * math.sqrt(2 * g_ / (g_ - 1) * (1 - x ** ((g_ - 1) / g_)))
        dice(abs(md / ex - 1) < 0.02, f"entrada a presión, tubo recto {nom}: {md:.0f} kg/s·m² contra {ex:.0f} ({100 * (md / ex - 1):+.1f} %), a {float(t) * 1e3:.2f} ms")

    # 1c · la presión de cámara no se deja llevar por los conductos: 10 % del gas a 390 psi, quieto y sin quemar, y el resto a 16
    M = _caja((40, 4, 4), 1e-3)
    S = construir(M, gas, 0.4, 3e-5, 0.0, tipo)
    W = np.zeros((NV, M["N"])); W[7] = 1.0; W[4] = np.where(M["ijk"][:, 0] < 4, 390.0, 16.0 + 0.02 * M["ijk"][:, 0]) * PSI; W[0] = W[4] / (287.0 * 300)
    pc = float(construir_diag(M, S)(S["cons"](jnp.asarray(W, tipo)), S["B"])["pc"]) / PSI
    dice(abs(pc - 16.43) < 0.05, f"presión de cámara con la alimentación llena y nada quemado: {pc:.2f} psi (16.43 en la cámara, 390 en los conductos)")

    # 2 · tubo de choque de Sod en x, y, z: contra la solución exacta, e igual en las tres direcciones
    L1, perfiles = [], []
    for d in range(3):
        n = [3, 3, 3]; n[d] = 200
        M = _caja(tuple(n), 5e-3)
        S = construir(M, dict(gas, q=0.0), 0.4, 1.0, 0.0, tipo)
        xc = (M["ijk"][:, d] + 0.5) * M["h"] - 0.5
        W = np.zeros((NV, M["N"])); W[7] = 1.0
        W[0], W[4] = np.where(xc < 0, 1.0, 0.125), np.where(xc < 0, 1e5, 1e4)
        U, t = S["cons"](jnp.asarray(W, tipo)), 0.0
        while t < 6e-4:
            U, dt, _ = S["avanzar"](U, 5, S["B"]); t += float(dt)
        ga = 1004.5 / (1004.5 - 287.0)
        r = np.asarray(U[0], float)
        L1.append(np.abs(r - _sod_exacto(xc, t, ga)).mean())
        perfiles.append(r[np.argsort(xc, kind="stable")].reshape(200, 9))
    dice(max(L1) < 0.012, f"tubo de Sod, 200 celdas: error medio en ρ {max(L1):.4f} (sobre 1.0)")
    iso = max(np.abs(perfiles[0].mean(1) - q_.mean(1)).max() for q_ in perfiles[1:])
    dice(iso < (1e-11 if f64 else 2e-4), f"isotropía x/y/z: diferencia {iso:.1e}")

    # 3 · entrada de caudal con cono de giro + salida: entra justo ṁ y entra justo el momento angular
    al = 35.0
    M = _caja((20, 20, 24), 1e-3, {(2, 0): ("in_m", dict(m="0.05", T="300", prop=0, dir=1, alfa=str(al))), (2, 1): ("out", dict(p="100", T="284"))},
              eje=(np.array([0.01, 0.01, 0.0]), np.array([0.0, 0.0, 1.0])))
    for D in M["dirs"]:
        D["cen"][:] = [0.01, 0.01, 0.0]
    M = tabla(M["fl"], M["h"], [np.where(t_ > 0, t_, 0) for t_ in _tags(M)], _campo(M, 0), _campo(M, [0.01, 0.01, 0.0]), M["cont"], 2.0, M["eje"])
    S = construir(M, gas, 0.4, 1.0, 0.0, tipo)
    W = np.zeros((NV, M["N"])); W[4] = 100 * PSI; W[0] = W[4] / (330.0 * 2200)
    U = S["cons"](jnp.asarray(W, tipo))
    dg = construir_diag(M, S)
    md = np.asarray(dg(U, S["B"])["mdot"])
    dice(abs(md[2] / 0.05 - 1) < (1e-12 if f64 else 1e-6), f"entrada de caudal: {md[2]:.8f} kg/s pedidos 0.05")
    k, _ = S["rhs"](U, S["B"])
    x = (M["ijk"] + 0.5) * M["h"] - 0.01
    k = np.asarray(k, float) * M["h"] ** 3
    par = float((x[:, 0] * k[2] - x[:, 1] * k[1]).sum())                       # d(L_z)/dt en el gas
    rho_in = 100 * PSI / (189.0 * 300)
    rr = np.hypot(x[:400 * 24:24, 0], x[:400 * 24:24, 1])
    esp = 0.05 * (0.05 / (400e-6 * rho_in)) * math.tan(math.radians(al)) * rr.mean()
    dice(abs(par / esp - 1) < (1e-9 if f64 else 5e-3), f"par del giro: {par:.6e} N·m, esperado ṁ·V·tan α·r̄ = {esp:.6e}")
    m0 = float(np.asarray(U[0], float).sum())
    ac = 0.0
    for _ in range(20):
        a = np.asarray(dg(U, S["B"])["mdot"]).sum()
        U, dt, _ = S["avanzar"](U, 1, S["B"]); ac += a * float(dt)
    dm = (float(np.asarray(U[0], float).sum()) - m0) * M["h"] ** 3
    dice(abs(dm / ac - 1) < 0.05, f"la masa que gana el gas es la que cruza los contornos: {dm:.3e} kg contra {ac:.3e}")
    dice(bool(np.isfinite(np.asarray(U)).all()), "sin NaN")
    pruebas_cuna(tipo, gas, dice)
    if f64 and CP.sirve():
        pruebas_compilado(gas, dice)
    print("todas las puertas pasan" if not malas else f"{malas} puerta(s) fallan", flush=True)
    return malas


def _tubo(nx, nr, h):
    """Tubo escalonado (cámara, cuello, salida) visto en (s, r): celdas de gas, y contorno de las caras s y r.
    1 pared, 2 entrada con giro, 3 salida, 4 eje."""
    j = np.arange(nr)[None]
    R = np.select([np.arange(nx) < nx // 6, np.arange(nx) < nx // 2, np.arange(nx) < 2 * nx // 3], [nr // 3, nr - 2, nr // 4], nr // 2)
    fl = j < R[:, None]
    fx = np.pad(fl, ((1, 1), (0, 0)))
    bx = (fx[1:] != fx[:-1]).astype(int)
    bx[0][bx[0] > 0], bx[-1][bx[-1] > 0] = 2, 3
    fr = np.pad(fl, ((0, 0), (1, 1)))
    br = (fr[:, 1:] != fr[:, :-1]).astype(int)
    br[:, 0] = np.where(fl[:, 0], 4, 0)
    cont = [dict(n="pared", t="wall", p={}), dict(n="entra", t="in_m", p=dict(m="0.4", T="300", prop=2, dir=1, alfa="35")), dict(n="sale", t="out", p=dict(p="60", T="284")),
            dict(n="eje", t="eje", p={})]
    return fl, bx, br, cont


def _cuna_de(fl, bx, br, cont, k, h, of=2.0, th0=0.3, cerrada=False):
    """El mismo tubo como cuña de 360°/k: todo se repite en θ."""
    ang = 2 * math.pi / k
    nth = MC.anillos(fl.shape[1], ang)
    g3 = fl[:, :, None] & MC.validas(len(fl), nth)
    nt = g3.shape[2]
    tag = [np.repeat(bx[:, :, None], nt, 2), np.repeat(np.where(br == 4, 0, br)[:, :-1, None], nt, 2), np.zeros(g3.shape, int)]
    if cerrada:
        tag = [np.minimum(t, 1) for t in tag]
    return tabla_cuna(g3, nth, h, ang, th0, k, tag, [np.zeros(t.shape + (3,), np.float32) for t in tag], [np.zeros(t.shape + (3,)) for t in tag], cont[:1] if cerrada else cont[:3], of)


def pruebas_cuna(tipo, gas, dice):
    import tempfile
    f64 = tipo == jnp.float64
    nx, nr, h = 48, 18, 1e-3
    fl, bx, br, cont = _tubo(nx, nr, h)
    # 1 · con un estado que no depende de θ, la cuña tiene que dar la misma dU/dt que el solver 2D axisimétrico
    s, r = (np.arange(nx) + 0.5)[:, None] / nx, (np.arange(nr) + 0.5)[None] / nr
    W2 = np.stack([4 + np.sin(9 * s + 3 * r), 300 * np.sin(7 * s) * np.cos(2 * r), 90 * r * np.sin(11 * s + r), 1e6 * (1 + 0.3 * np.sin(8 * s - 4 * r)),
                   0.3 + 0.2 * np.sin(5 * s + r), 0.2 + 0.1 * np.cos(6 * s + r), 0.1 + 0 * s * r, 150 * r * np.cos(4 * s)])
    W2[4:7] = np.clip(W2[4:7], 0, 1)
    ar = np.array([0] + [2 * math.pi * h * h * ((np.arange(nr) + 0.5)[None] * (bx == k)).sum() * 1e6 for k in (1, 2, 3)] + [0])
    with tempfile.TemporaryDirectory() as d:
        np.savez(pathlib.Path(d) / "malla_2d.npz", h=h * 1e3, nx=nx, nr=nr, fluido=fl, bx=bx, br=br, area=ar, s0=0.0, contornos=json.dumps(cont))
        M2 = G2.cargar(pathlib.Path(d), 2.0, T_AMB)
    S2 = G2.construir(M2, gas, 0.4, 3e-5, 0.01)
    k2 = np.asarray(S2["rhs"](S2["cons"](jnp.asarray(W2)), G2.a_jnp(M2["Bc"]))[0])
    orden = [0, 1, 2, 7, 3, 4, 5, 6]                             # del orden del 2D al de aquí
    peor = 0.0
    for k in (2, 3, 4, 7):
        M = _cuna_de(fl, bx, br, cont, k, h)
        S = construir(M, gas, 0.4, 3e-5, 0.01, tipo)
        i, j = M["ijk"][:, 0], M["ijk"][:, 1]
        k3 = np.asarray(S["rhs"](S["cons"](jnp.asarray(W2[orden][:, i, j], tipo)), S["B"])[0], float)
        esc = np.abs(k2[orden]).max((1, 2))
        peor = max(peor, float((np.abs(k3 - k2[orden][:, i, j]).max(1) / esc).max()))
    dice(peor < (1e-11 if f64 else 2e-3), f"cuña con un estado axisimétrico: igual que el solver 2D ({peor:.1e}), con giro, reacción y difusión")
    # 2 · presión uniforme y gas quieto: nada se mueve
    M = _cuna_de(fl, bx, br, cont, 4, h, cerrada=True)
    S = construir(M, gas, 0.4, 3e-5, 0.01, tipo)
    W = np.zeros((NV, M["N"])); W[0], W[4] = 1.5, 1e6
    res = float(jnp.max(jnp.abs(S["rhs"](S["cons"](jnp.asarray(W, tipo)), S["B"])[0][1:4])) * h / 1e6)
    dice(res < (1e-12 if f64 else 1e-5), f"cuña con presión uniforme y gas quieto: residuo {res:.1e}")
    # 3 · un estado que se repite cada 90°: la cuña de 180° y la de 90° son la misma malla y tienen que dar lo mismo. Con los
    #     mismos Δt: junto al eje la de 90° tiene una sola celda en θ, que no limita el paso, y podría elegir otro
    U, tot, dts = {}, {}, []
    for k in (2, 4):
        M = _cuna_de(fl, bx, br, cont, k, h, cerrada=True)
        S = construir(M, gas, 0.4, 3e-5, 0.01, tipo)
        C, x = M["cil"], M["ijk"]
        q = np.cos(4 * (C["th"] - 0.3) + 0.4) * (C["r"] / (nr * h))      # el 0.4 evita que valga 0 en el centro de alguna celda: ahí decidiría el redondeo
        W = np.zeros((NV, M["N"]))
        W[0], W[4] = np.where(x[:, 0] < nx * 0.4, 6.0, 1.0) * (1 + 0.4 * q), np.where(q > 0.2, 2e6, 3e5)
        W[1], W[2], W[3] = 150 * q, 80 * np.sin(4 * C["th"]) * C["r"] / (nr * h), 200 * C["r"] / (nr * h)
        W[5], W[6] = np.where(q > 0, 0.7, 0.1), np.where(q > 0, 0.1, 0.5)
        U0 = S["cons"](jnp.asarray(W, tipo))
        U1 = U0
        for n in range(100):
            k1, W1 = S["rhs"](U1, S["B"])
            if k == 2:
                dts.append(float(S["dt_de"](W1)))
            Up = U1 + dts[n] * k1
            U1 = 0.5 * (U1 + Up + dts[n] * S["rhs"](Up, S["B"])[0])
        a, b = np.asarray(U0, float), np.asarray(U1, float)
        U[k] = (M, b)
        tot[k] = max(abs((b[v] * C["V"]).sum() / (a[v] * C["V"]).sum() - 1) for v in (0, 4))
    dice(max(tot.values()) < (1e-12 if f64 else 3e-5), f"cuña cerrada, 100 pasos: masa y energía cambian {max(tot.values()):.1e}")
    (M4, b4), (M2_, b2) = U[4], U[2]
    n4 = M4["cil"]["nth"]
    ig = M4["num"][M2_["ijk"][:, 0], M2_["ijk"][:, 1], M2_["ijk"][:, 2] % n4[M2_["ijk"][:, 1]]]
    d = float((np.abs(b2 - b4[:, ig]).max(1) / np.maximum(np.abs(b4).max(1), 1e-30)).max())
    dice(np.array_equal(M2_["cil"]["nth"], 2 * n4) and d < (1e-9 if f64 else 1e-2), f"cuña de 180° contra la de 90° con el mismo gas: diferencia {d:.1e}")


def pruebas_compilado(gas, dice):
    """El paso compilado para el procesador (compilado.py) contra el de JAX: 40 pasos desde el mismo estado, con todo lo que puede haber en un contorno."""
    import tempfile
    tipo = jnp.float64

    def compara(nom, p, S, B, U0):
        V, tj = S["avanzar"](jnp.asarray(U0), 40, B)[:2] if U0.ndim == 2 else S["avanzar"](jnp.asarray(U0), 0.0, 40, B)[:2]
        U, t, _ = p.avanzar(U0, 40)
        V = np.asarray(V).reshape(NV, -1)
        esc = np.abs(V).max(1)
        d = float((np.abs(U.reshape(NV, -1) - V).max(1) / np.maximum(esc, 1e-3 * esc.max() if U0.ndim == 2 else 1e-3)).max())
        dice(d < 1e-10 and abs(t / float(tj) - 1) < 1e-12, f"compilado contra JAX, {nom}: diferencia {d:.1e}")
        malo = np.array(U0); malo.reshape(NV, -1)[4, np.flatnonzero(np.asarray(U0[0]).ravel())[7]] = np.nan
        return not np.isfinite(p.avanzar(malo, 2)[1])

    def estado(N, x):
        W = np.stack([4 + np.sin(9 * x[0] + 3 * x[1]), 300 * np.sin(7 * x[0]) * np.cos(2 * x[1]), 90 * np.sin(11 * x[0] + x[2]), 80 * np.cos(5 * x[1] + x[2]),
                      8e5 * (1 + 0.5 * np.sin(8 * x[0] - 4 * x[1] + 3 * x[2])), 0.3 + 0.2 * np.sin(5 * x[0] + x[1]), 0.2 + 0.1 * np.cos(6 * x[0] + x[2]), np.full(N, 0.1)])
        return W

    def pared(c, n, cm):
        k = np.arange(len(c))
        return dict(c=c, m=cm, n=n, A=np.full(len(c), 1e-6), D=np.full(len(c), 0.02), Tw=300.0 + k % 500, q=k % 3 > 0, roz=k % 2 > 0)

    para = []
    for cond in (0, 1, 2):
        M = _caja((14, 11, 9), 1e-3, {(0, 0): ("in_p", dict(p0="400", T0="300", T="300", prop=0)), (1, 1): ("in_m", dict(m="0.05", T="300", prop=1)),
                                      (0, 1): ("out", dict(p="60", T="284", cond=cond)), (2, 0): ("out", dict(p="300", T="284", cond=cond))})
        c = np.flatnonzero(M["ijk"][:, 2] == 8)
        M["pared"] = pared(c, np.tile([0.0, 0.0, -1.0], (len(c), 1)), c - 1)
        S = construir(M, gas, 0.4, 3e-5, 0.01, tipo)
        U0 = np.asarray(S["cons"](jnp.asarray(estado(M["N"], (M["ijk"] / M["n"]).T))))
        para.append(compara(f"3D, salida tipo {cond}", CP.de_3d(M, gas, 0.4, 3e-5, 0.01, salida_blanda(M)), S, S["B"], U0))
    nx, nr, h = 48, 18, 1e-3
    fl, bx, br, cont = _tubo(nx, nr, h)
    M = _cuna_de(fl, bx, br, cont, 3, h)
    c = np.flatnonzero(M["ijk"][:, 1] == 3)
    M["pared"] = pared(c, np.tile([0.0, -1.0, 0.0], (len(c), 1)), c)
    S = construir(M, gas, 0.4, 3e-5, 0.01, tipo)
    U0 = np.asarray(S["cons"](jnp.asarray(estado(M["N"], (M["ijk"] / M["n"][:3]).T))))
    para.append(compara("cuña", CP.de_3d(M, gas, 0.4, 3e-5, 0.01, salida_blanda(M)), S, S["B"], U0))
    ar = np.array([0] + [2 * math.pi * h * h * ((np.arange(nr) + 0.5)[None] * (bx == k)).sum() * 1e6 for k in (1, 2, 3)] + [0])
    for nom, plano in (("2D", None), ("corte plano", dict(prof=10.0, prof_auto=10.0))):
        if plano:                                              # en un corte plano, la primera fila siempre es sólida
            fl[:, 0], bx[:, 0], br[:, 0], br[:, 1] = False, 0, 0, fl[:, 1]
        with tempfile.TemporaryDirectory() as d:
            extra = dict(plano=json.dumps(plano), r0=0.0) if plano else {}
            np.savez(pathlib.Path(d) / "malla_2d.npz", h=h * 1e3, nx=nx, nr=nr, fluido=fl, bx=bx, br=br, area=ar, s0=0.0, contornos=json.dumps(cont),
                     apx=np.where(bx == 2, 0.6, 1.0), apr=np.ones(br.shape), **extra)
            M = G2.cargar(pathlib.Path(d), 2.0, T_AMB)
        c = np.flatnonzero((fl & (np.arange(nr) == 3)).ravel())
        M["pared"] = pared(c, np.tile([0.0, -1.0, 0.0], (len(c), 1)), c)
        S = G2.construir(M, gas, 0.4, 3e-5, 0.01)
        i, j = np.indices(fl.shape)
        W = estado(fl.size, (i.ravel() / nx, j.ravel() / nr, 0 * i.ravel())).reshape(NV, nx, nr)[[0, 1, 2, 4, 5, 6, 7, 3]]
        U0 = np.asarray(S["cons"](jnp.asarray(W))) * fl
        para.append(compara(nom, CP.Paso2D(M, gas, 0.4, 3e-5, 0.01, G2.salida_blanda(M)), S, G2.a_jnp(M["Bc"]), U0))
    dice(all(para), "un NaN en una celda llega al tiempo y para la corrida")


def _tags(M):
    out = []
    for d, D in enumerate(M["dirs"]):
        f = list(M["n"]); f[d] += 1
        t = np.zeros(f, np.int16)
        q = np.round(D["pos"] / M["h"] - 0.5 + 0.5 * (np.arange(3) == d)).astype(int)
        t[tuple(q.T)] = D["tag"]
        out.append(t)
    return out


def _campo(M, v):
    out = []
    for d in range(3):
        f = list(M["n"]); f[d] += 1
        out.append(np.broadcast_to(np.asarray(v, np.float32), f + [3]).copy())
    return out


# ------------------------------------------------------------------------------------------- corrida
def main():
    with CU.Escritor() as escribir:                          # al salir, también por un fallo, se termina de escribir lo pendiente
        _main(escribir)


def _main(escribir):
    O = E.OPERACION
    ap = argparse.ArgumentParser()
    ap.add_argument("--proyecto")
    ap.add_argument("--cuna", action="store_true", help="resolver la cuña periódica de malla_cuna.npz")
    ap.add_argument("--pruebas", action="store_true")
    ap.add_argument("--banco", type=int, default=0, help="solo medir: da N pasos, dice cuánto tarda y sale")
    ap.add_argument("--precision", type=int, default=64, choices=[32, 64])
    ap.add_argument("--t-fin-ms", type=float, default=1.0)
    ap.add_argument("--dt-guardar-ms", type=float, default=0.025)
    ap.add_argument("--cfl", type=float, default=E.CFD["cfl"])
    ap.add_argument("--tau-ms", type=float, default=O.get("tau_combustion_ms", 0.3))
    ap.add_argument("--of", type=float, default=O["OF"])
    ap.add_argument("--reaccion", default=E.REACCIONES["activa"], help="preset de entradas.REACCIONES")
    ap.add_argument("--p-ini-psi", type=float, default=O["Pc_psi"])
    ap.add_argument("--inicial", default="camara", choices=["camara", "aire"])
    ap.add_argument("--d-turb", type=float, default=0.01)
    X = E.MALLA_ADAPTATIVA
    ap.add_argument("--seguir", type=float, default=0.0, metavar="MM", help="con malla adaptativa: partir celdas durante la corrida, donde el gas cambia bruscamente, hasta este lado; 0 = no")
    ap.add_argument("--seguir-cada", type=int, default=X["seguir_cada"])
    ap.add_argument("--seguir-umbral", type=float, default=X["seguir_umbral"])
    ap.add_argument("--seguir-max", type=float, default=X["seguir_max"], help="tope de celdas")
    ap.add_argument("--continuar", action="store_true")
    ap.add_argument("--volumen", type=int, default=int(E.CFD["volumen_por_cuadro"]), choices=[0, 1], help="guardar en cada cuadro el gas de todas las celdas (1) o solo los cortes (0)")
    ap.add_argument("--parar-regimen", type=float, default=0.0, metavar="TOL", help="terminar antes de t-fin si el motor ya está estable (p. ej. 0.01 = 1 %%); 0 = no")
    a = ap.parse_args()
    tipo = jnp.float32 if a.precision == 32 else jnp.float64
    if a.pruebas:
        sys.exit(1 if pruebas(tipo) else 0)
    if not a.proyecto:
        ap.error("falta --proyecto")
    carpeta = pathlib.Path(a.proyecto)
    sal, malla = (carpeta / "cfdcuna", "malla_cuna.npz") if a.cuna else (carpeta / "cfd3d", "malla_3d.npz")
    t0 = time.time()
    progreso(0.0, "equilibrio químico")
    p_ini = a.p_ini_psi * PSI
    M = base = (cargar_cuna if a.cuna else cargar)(carpeta, a.of)
    if a.seguir and not M.get("arbol"):
        raise SystemExit("para que la malla siga al flujo hace falta una malla 3D adaptativa: vuelve a mallar con esa opción")
    huella = zlib.crc32(M["ijk"].tobytes(), zlib.crc32(M["nivel"].tobytes())) if M.get("arbol") else 0
    if a.continuar and M.get("arbol") and (sal / "estado_final.npz").exists():
        # la malla de una corrida puede haber cambiado sobre la marcha: se sigue con la última, si salió de la misma malla del CAD
        if int(np.load(sal / "estado_final.npz").get("base", -1)) != huella:
            raise SystemExit("la malla cambió desde la corrida anterior: lanza una nueva en vez de continuar")
        M = cargar(carpeta, a.of, sal / "malla.npz")
    gas = modelo_gas(a.of, p_ini, O["T_inyeccion_K"], a.reaccion, GO.lados_liquidos(M["cont"]))
    if a.continuar and (sal / "serie.json").exists():
        misma_reaccion(json.loads((sal / "serie.json").read_text())["info"], gas)
    print(f"gas: {gas['nombre']} · Tc {gas['Tc']:.0f} K · γ productos {gas['gamma_p']:.3f} · q {gas['q'] / 1e6:.2f} MJ/kg", flush=True)
    cil = M.get("cil")
    M["pluma"] = mascara_pluma(M, carpeta)
    if cil:
        print(f"cuña de {360 / cil['k']:g}° · {cil['k']} por vuelta · los caudales, la masa y el empuje son los del motor entero", flush=True)
    arb = bool(M.get("arbol"))
    print(f"malla: {' × '.join(map(str, M['n']))} · h {M['h'] * 1e3:g} mm · {M['N']:,} celdas de gas" + (f" de {M['hc'].min() * 1e3:g} a {M['hc'].max() * 1e3:g} mm" if arb else "")
          + f" · float{a.precision}", flush=True)
    for k, c in enumerate(M["cont"], start=1):
        if c["t"] == "eje":
            continue
        print(f"  contorno {k}: {c['n']} ({c['t']}) · {M['area_p'][k] * 1e6:.1f} mm² vistos según su normal real", flush=True)
    M["pared"] = paredes_3d(M, carpeta)
    if M["pared"] is not None:
        P = M["pared"]
        print(f"pared: {len(P['c']):,} caras con {' y '.join(t for t, x in (('roce', P['roz'].any()), ('calor', P['q'].any())) if x)}"
              + (f" · T_pared {P['Tw'][P['q']].min():.0f} a {P['Tw'][P['q']].max():.0f} K" if P["q"].any() else ""), flush=True)
    liq = GO.preparar(M, gas, E.REACCIONES["presets"][gas["clave"]], p_ini, carpeta, print)
    AD = tam = None
    if arb:
        import cfd_arbol as CA
        if a.seguir:
            AD = CA.Adaptador(base, carpeta, a.seguir * 1e-3, a.seguir_umbral, a.seguir_umbral / 4, X["seguir_capas"], a.seguir_max)
            M["Lmax"] = max(AD.Lmax, int(M["nivel"].max()))
            AD.fijo["Lmax"] = M["Lmax"]
            tam = CA.reservar(M)
            print(f"la malla sigue al flujo: cada {a.seguir_cada} pasos, celdas de hasta {M['H0'] * 1e3 / 2 ** AD.Lmax:g} mm, tope {AD.max_celdas:,}", flush=True)
    armar_S = lambda M, liq: CA.construir(M, gas, a.cfl, a.tau_ms * 1e-3, a.d_turb, tipo, liq, tam) if arb else construir(M, gas, a.cfl, a.tau_ms * 1e-3, a.d_turb, tipo, liq)
    S = armar_S(M, liq)
    P = S["gotas"]["iniciar"]() if liq else None
    diario = GO.Diario(S["gotas"]) if liq else None
    B = S["B"]
    diag = construir_diag(M, S)
    progreso(0.02, "compilando (JAX)")

    # comprobación 1: presión uniforme y gas quieto, todo pared
    Wq = np.zeros((NV, tam["N"] if tam else M["N"])); Wq[0], Wq[4] = 1e6 / (gas["R"][3] * 2000.0), 1e6
    k, _ = S["rhs"](S["cons"](jnp.asarray(Wq, tipo)), S["todo_pared"](B))
    res = float(jnp.max(jnp.abs(k[1:4])) * M["h"] / 1e6)
    tol = 1e-10 if a.precision == 64 else 1e-5
    print(f"prueba de equilibrio (p uniforme, gas quieto, todo pared): residuo {res:.1e} (debe ser < {tol:.0e} en float{a.precision})", flush=True)

    U = estado_inicial(M, gas, S, a.inicial, p_ini)
    if M.get("corte"):
        U = jnp.asarray(CA.fundir(M, U), tipo)
    if tam:
        U = jnp.asarray(CA.rellenar(U, tam["N"]), tipo)

    cpu = CP.sirve() and jax.devices()[0].platform == "cpu" and a.precision == 64 and not arb
    cpu = CP.de_3d(M, gas, a.cfl, a.tau_ms * 1e-3, a.d_turb, salida_blanda(M)) if cpu else None
    if cpu:
        print("sin GPU: el paso va compilado para el procesador (numba)", flush=True)
    cpu_g = CP.con_gotas(cpu, S) if cpu and liq else None

    def avanzar(U, P, n):
        if cpu_g:
            return cpu_g(U, P, n)
        if cpu:
            U, tj, dtj = cpu.avanzar(U, n)
            return jnp.asarray(U), None, tj, dtj
        return S["avanzar_g"](U, P, n, B) if liq else (lambda r: (r[0], None, r[1], r[2]))(S["avanzar"](U, n, B))

    if a.banco:
        U, P, _, _ = avanzar(U, P, a.banco); jax.block_until_ready(U)
        t1 = time.time()
        U, P, tj, _ = avanzar(U, P, a.banco); jax.block_until_ready(U)
        s = (time.time() - t1) / a.banco
        dt = float(tj) / a.banco
        print(f"banco: {s * 1e3:.1f} ms por paso · Δt {dt * 1e9:.1f} ns · {s / dt * 1e-3 / 60:.1f} min por ms simulado", flush=True)
        return

    (sal / "campos").mkdir(parents=True, exist_ok=True)
    if not a.continuar:
        for f in (sal / "campos").glob("*.npz"):
            f.unlink()
        G2.guardar_origen(carpeta, sal, malla)
    t = 0.0
    salidas = [c["n"] for c in M["cont"] if c["t"] in ("in_m", "in_p", "out")]
    serie = {k: [] for k in ("t_ms", "pc_psi", "pm_psi", "empuje_N", "Tmax", "Mmax", "M_aire", "masa_g", "sin_quemar_g", "wmax", "pmin_psi")}
    serie.update(mdot={n: [] for n in salidas}, p_entrada={n: [] for n in diag.entradas})
    if M.get("pluma") is not None:
        serie["mdot_boca"] = []
    if M["pared"] is not None:
        serie.update(Q_pared_kW=[], F_roce_N=[])
    if liq:
        serie["liquido"] = GO.Diario.vacia(liq)
    if arb:
        serie["celdas"] = []
    cambios = 0
    if a.continuar:
        f = sal / "estado_final.npz"
        if not f.exists():
            raise SystemExit("no hay una corrida anterior para continuar")
        D = np.load(f)
        if D["U"].shape[1] != M["N"] or (arb and not np.array_equal(D["nivel"], M["nivel"])) or not np.array_equal(D["n"], M["n"]) or float(D["h"]) != M["h"] or (cil and (int(D["k"]) != cil["k"] or float(D["th0"]) != cil["th0"])):
            raise SystemExit("la malla cambió desde la corrida anterior: lanza una nueva en vez de continuar")
        P = GO.de_disco(D, P)
        U, t = jnp.asarray(CA.rellenar(D["U"], tam["N"]) if tam else D["U"], tipo), float(D["t"])
        if liq:
            diario.seguir(P, t)
        vieja = json.loads((sal / "serie.json").read_text())["serie"]
        if set(vieja) != set(serie) or set(vieja["mdot"]) != set(serie["mdot"]):
            raise SystemExit("los grupos cambiaron desde la corrida anterior: lanza una nueva en vez de continuar")
        serie = recortar(vieja, t, sal)
        if (json.loads((sal / "serie.json").read_text())["info"].get("regimen") or {}).get("ok"):
            a.parar_regimen = 0.0                             # ya estaba estable: si se continúa es para ver más tiempo
        print(f"continuando desde t = {t * 1e3:.3f} ms", flush=True)
    t_fin, dtg = a.t_fin_ms * 1e-3 + t, a.dt_guardar_ms * 1e-3
    if arb:
        corte, voltear, txt = corte_arbol(M)
        px = pixeles(corte)
        img = celdas_de(M, px)
    else:
        img, voltear, txt = lamina(M)
    rangos = dict(T=[250.0, float(math.ceil(1.25 * gas["Tc"] / 100) * 100)], p=[0.0, float(p_ini * 1.8) / PSI], M=[0.0, 3.5], Y=[0.0, 1.0])
    if M["eje"] is not None or cil:
        rangos["G"] = list(E.RENDER["giro_escala"])
    info = dict(dispositivo=jax.devices()[0].platform, reaccion=gas["clave"], reaccion_n=gas["nombre"], dim="cuna" if cil else 3, dir=sal.name, vista=txt, Tc=gas["Tc"], of=a.of, tau_ms=a.tau_ms, cfl=a.cfl, d_turb=a.d_turb, p_ini_psi=a.p_ini_psi,
                inicial=a.inicial, h_mm=M["h"] * 1e3, n=[int(x) for x in M["n"]], celdas=M["N"], celdas_malla=base["N"], residuo_equilibrio=res, tol_equilibrio=tol,
                precision=a.precision, gas=dict(composicion=gas["composicion"], gamma_p=gas["gamma_p"], MW_p=gas["MW_p"]),
                contornos=[dict(n=c["n"], t=c["t"], c=c.get("c")) for c in M["cont"] if c["t"] != "eje"], rangos=rangos, voltear=voltear,
                cmaps=CMAPS, t_fin_ms=t_fin * 1e3)
    if cil:
        info.update(k=cil["k"], angulo=360 / cil["k"])
    if arb:
        info.update(adaptativa=True, corte=corte, h_min_mm=float(M["hc"].min() * 1e3), h_max_mm=float(M["hc"].max() * 1e3))
    if liq:
        info.update(liquido=GO.resumen(S["gotas"], liq), liquidos=gas["liquidos"])
    m_img = img >= 0

    def cuadro_a_disco(M, img, m_img, d, t, n, P, gl, txt):
        """Lo lento de guardar un cuadro. Va en otro hilo (cuadros.Escritor); la serie se escribe al final, cuando su cuadro ya está."""
        from PIL import Image
        cortes = {}
        for k in ("T", "p", "M", "Yp", "u", "v", "w", *(["ut"] if "G" in rangos else [])):
            cortes[k] = np.zeros(img.shape, np.float32)
            cortes[k][m_img] = d[k][img[m_img]]
        if gl:
            cortes.update(liq=np.where(m_img, gl[0][img], 0).astype(np.float32), liq_ref=gl[1])
        tipo_v = E.CFD["volumen_tipo"]
        todo = gas_entero(M, d, np.dtype("float32" if tipo_v == "compacto" else tipo_v), gl and gl[0], P, bool(AD)) if a.volumen else {}
        CU.guardar(sal / "campos" / f"f_{n:04d}.npz", compacto=tipo_v == "compacto", t=t, mascara=m_img, **cortes, **todo)
        for k, campo in (("T", d["T"]), ("p", d["p"] / PSI), ("M", d["M"]), ("Y", d["Yp"]), *([("G", d["ut"])] if "G" in rangos else [])):
            Image.fromarray(pintar(img, campo, rangos[k], CMAPS[k], gl), "RGBA").save(sal / f"vivo_{k}.png")
        (sal / "serie.json.tmp").write_text(txt)
        os.replace(sal / "serie.json.tmp", sal / "serie.json")

    def estado_a_disco(M, U, t, P):
        if AD:                                                 # el estado y la malla en que está, siempre juntos
            np.savez(sal / "malla_tmp.npz", **CA.a_disco(M))
            os.replace(sal / "malla_tmp.npz", sal / "malla.npz")
        np.savez(sal / "estado_tmp.npz", U=U, t=t, n=M["n"], h=M["h"], **(dict(k=cil["k"], th0=cil["th0"]) if cil else dict(nivel=M["nivel"], base=huella) if arb else {}), **P)
        os.replace(sal / "estado_tmp.npz", sal / "estado_final.npz")

    def guardar(U, P, t, pasos, dt):
        d = {k: np.asarray(v) for k, v in diag(U, B).items()}
        md_l, F_l, rho_l = diario.anotar(P, S["prim"](U), t, serie) if liq else ({}, np.zeros(3), None)
        d["F"] = d["F"] - (F_l * [1, 0, 0] if cil else F_l)          # el motor recibe lo contrario de lo que se llevan las gotas
        F = float(d["F"] @ M["eje"][1]) if M["eje"] is not None else float(np.linalg.norm(d["F"]))
        for k, v, nd in (("t_ms", t * 1e3, 5), ("pc_psi", d["pc"] / PSI, 3), ("pm_psi", d["pm"] / PSI, 3), ("empuje_N", abs(F), 3), ("Tmax", d["Tmax"], 1),
                         ("Mmax", d["Mmax"], 3), ("M_aire", d["M_aire"], 3), ("masa_g", d["masa"] * 1e3, 5), ("sin_quemar_g", d["sin_quemar"] * 1e3, 5),
                         ("wmax", d["wmax"], 2), ("pmin_psi", d["pmin"] / PSI, 3)):
            serie[k].append(round(float(v), nd))
        if "mdot_boca" in serie:
            serie["mdot_boca"].append(round(float(d["mboca"]), 5))
        for n_, v_ in zip(diag.entradas, d["p_ent"]):
            serie["p_entrada"][n_].append(round(float(v_) / PSI, 3))
        for k, c in enumerate(M["cont"], start=1):
            if c["n"] in serie["mdot"]:
                serie["mdot"][c["n"]].append(round(md_l.get(c["n"], float(d["mdot"][k])), 5))
        if M["pared"] is not None:
            W = S["prim"](U)
            fz, qw = S["pared"](W, B)
            veces = cil["k"] if cil else 1
            fz = np.asarray(fz, float).sum(1) * veces
            serie["Q_pared_kW"].append(round(-float(np.asarray(qw, float).sum()) * veces / 1e3, 4))
            serie["F_roce_N"].append(round(float(abs(fz @ M["eje"][1]) if M["eje"] is not None else np.linalg.norm(fz)), 4))
        n = len(serie["t_ms"]) - 1
        if arb:
            serie["celdas"].append(M["N"])
        if AD:
            info.update(celdas=M["N"], h_min_mm=float(M["hc"].min() * 1e3), seguir=dict(hasta_mm=a.seguir, cada=a.seguir_cada, umbral=a.seguir_umbral, cambios=cambios))
        info.update(t_ms=t * 1e3, pasos=pasos, dt_ns=dt * 1e9, seg=round(time.time() - t0, 1), cuadros=n + 1)
        gl = (rho_l, float(np.asarray(U[0])[:M["N"]].mean())) if liq else None
        d = {k: v.astype(np.float32) if v.ndim and v.shape[-1] >= M["N"] else v for k, v in d.items()}      # lo que se guarda; la mitad de memoria mientras espera
        escribir(functools.partial(cuadro_a_disco, M, img, m_img, d, t, n, P, gl, json.dumps(dict(info=info, serie=serie), ensure_ascii=False)))
        md = " · ".join(f"{k} {v[-1]:+.3f}" for k, v in serie["mdot"].items())
        md += "".join(f" · p {k} {v[-1]:.1f} psi" for k, v in serie["p_entrada"].items())
        md += GO.texto(serie)
        print(f"t {t * 1e3:7.4f} ms · Pc {serie['pc_psi'][-1]:7.2f} psi · F {serie['empuje_N'][-1]:7.1f} N · Tmax {serie['Tmax'][-1]:5.0f} K"
              f" · Mmax {serie['Mmax'][-1]:.2f} · p mín {serie['pmin_psi'][-1]:.2f} psi · ṁ(kg/s, + entra) {md}", flush=True)
        if d["pmin"] <= 101.0:
            print("  aviso: la presión tocó el piso de 100 Pa (estado no físico; lección 14)", flush=True)
        progreso(min(1.0, t / t_fin), f"t = {t * 1e3:.3f} de {t_fin * 1e3:.2f} ms · Pc {serie['pc_psi'][-1]:.1f} psi", t_ms=t * 1e3, cuadro=n)

    if not a.continuar:
        guardar(U, P, 0.0, 0, 0.0)
    vol_motor = volumenes(M) * (1.0 if M.get("pluma") is None else ~np.asarray(M["pluma"]))
    pasos, dt = 0, float(S["dt_de"](S["prim"](U)))
    t_sig, revisa = t + dtg, 0
    while t < t_fin - 1e-12:
        if AD and pasos >= revisa:
            revisa = pasos + (a.seguir_cada if pasos else min(20, a.seguir_cada))      # al arrancar, los saltos apenas se forman
            M2, V, partidas, juntas = AD(S, M, U)
            if partidas or juntas:
                M2["Lmax"] = M["Lmax"]
                M, cambios = M2, cambios + 1
                if not CA.cabe(M, tam):
                    tam = CA.reservar(M)
                    print(f"  la malla creció a {M['N']:,} celdas: se vuelve a compilar", flush=True)
                    S = armar_S(M, dict(liq, tabla=GO._tabla(M)) if liq else None)
                    diag = construir_diag(M, S)
                else:
                    S["B"].update(zip(("G", "b"), CA.arreglos(M, tipo, tam)))
                    diag.Z = datos_diag(M, tipo, tam)
                B = S["B"]
                if liq:
                    P = S["gotas"]["cambiar"](M, np.pad(M["V"], (0, tam["N"] - M["N"]), constant_values=1.0), P)
                    B["mz"] = S["gotas"]["mz"]
                    diario.D = S["gotas"]
                U = jnp.asarray(CA.rellenar(V, tam["N"]), tipo)
                img = celdas_de(M, px)
                vol_motor = volumenes(M) * (1.0 if M.get("pluma") is None else ~np.asarray(M["pluma"]))
        n = int(min(100, max(1, (min(t_sig, t_fin) - t) / max(dt, 1e-12) + 1)))
        if AD:
            n = min(n, revisa - pasos)
        t1 = time.time()
        U, P, tj, dtj = avanzar(U, P, n)
        t, dt = t + float(tj), float(dtj)
        if pasos:                                             # la primera tanda incluye la compilación
            info["s_paso"] = round((time.time() - t1) / n, 4)
        pasos += n
        if not (np.isfinite(t) and dt > 0 and bool(jnp.isfinite(U).all())):
            raise SystemExit(f"la solución divergió cerca de t = {t * 1e3:.4f} ms (el último estado bueno está en estado_final.npz)")
        progreso(min(1.0, t / t_fin), f"t = {t * 1e3:.4f} de {t_fin * 1e3:.2f} ms · paso {pasos}")
        if t >= t_sig - 1e-12 or t >= t_fin - 1e-12:
            guardar(U, P, t, pasos, dt)
            t_sig += dtg
            escribir(functools.partial(estado_a_disco, M, np.asarray(U)[:, :M["N"]], t, GO.a_disco(P)))
            if parar_por_regimen(a.parar_regimen, serie, U[:, :M["N"]] if AD else U, vol_motor, info):
                break
    escribir.esperar()
    info["estado"] = "ok"
    (sal / "serie.json").write_text(json.dumps(dict(info=info, serie=serie), ensure_ascii=False))
    print(f"listo: {pasos} pasos en {time.time() - t0:.1f} s", flush=True)
    progreso(1.0, f"listo · {pasos} pasos en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
