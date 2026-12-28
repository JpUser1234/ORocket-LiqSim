"""Mallador: del volumen de gas y sus grupos de contorno a una malla que un solver pueda leer.

    python -m programa.mallador --proyecto proyectos/<nombre> --tipo 2d|3d|cuna|tetra --h 0.5 [--k 4]

2D (axisimétrico, celdas cartesianas en (s, r))
    El corte meridiano del gas son polígonos cerrados en el plano (s, r). Una celda es de gas si su centro cae
    dentro (regla par-impar: un punto está dentro si una semirrecta que sale de él cruza el borde un número impar
    de veces). Las caras entre una celda de gas y una que no lo es forman el contorno; cada una toma el grupo del
    tramo del corte más cercano (el tramo sabe de qué cara del CAD viene, y la cara sabe a qué grupo pertenece).
    Volumen de la malla: cada celda es un anillo de sección h² a radio r, así que V = 2π Σ r h² (teorema de Pappus).
    Si el gas es de revolución, este volumen tiene que dar el del sólido de gas: es la primera comprobación.

2D plano (el proyecto trae corte2d)
    Las mismas celdas, pero en el plano entero (s, y), con los dos lados del eje y sin suponer simetría: se ve lo que el
    plano cruza, tal cual está. Una celda ya no es un anillo sino un prisma de base h² y profundidad L: V = L·Σ h².
    L no sale del corte; por defecto es V_gas/A_corte, la que da al corte el volumen de gas del motor de verdad.

3D (vóxeles cartesianos de lado h)
    Rayos paralelos a la dirección más larga, uno por columna de celdas. Cada triángulo de la superficie del gas
    que un rayo atraviesa suma un cruce; contando cruces a lo largo del rayo, las celdas con un número impar
    quedan dentro. Las caras de contorno toman el grupo del triángulo más cercano, y también su normal verdadera:
    la escalera de vóxeles solo tiene normales ±x, ±y, ±z, y una entrada inclinada necesita la dirección real.
    Si el gas tiene eje paralelo a x, y o z, la rejilla se centra en él: así la malla no rompe la simetría.

CUÑA (celdas en s, r, θ; la numeración está en combustion/malla_cuna.py)
    Un sector de 360°/k. Los rayos van a lo largo del eje, uno por cada (r, θ), y se cuentan cruces como en 3D. Antes de darla
    por buena se comprueba que la pieza de verdad se repita: el mismo sector, girado 360°/k, 2·360°/k… tiene que dar las mismas
    celdas, y cada entrada o salida tiene que estar repartida por igual.

TETRA (gmsh)
    El sólido de gas se rehace con las tapas y la semilla del proyecto, cada grupo pasa a ser un grupo físico y gmsh
    lo malla con tetraedros. Sale un .msh (formato 2.2, el que leen meshio y gmshToFoam) y un .vtu para ParaView. Es
    una malla para exportar a otros solvers: los del proyecto usan las de celdas (2d) y vóxeles (3d).
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
from scipy import ndimage

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from programa import garganta as GA  # noqa: E402
from programa.idioma import T as tr  # noqa: E402
from programa.trabajos import progreso  # noqa: E402

COL_PARED = "#e6f1f8"


def contornos(estado, ids_presentes):
    """Lista de contornos (grupos del usuario) y el mapa id de cara → índice de contorno (1..n)."""
    grupos = estado.get("grupos") or [dict(id="g0", n="pared", t="wall", caras=[], c=COL_PARED, p={})]
    lista = [dict(n=g["n"], t=g["t"], p=g.get("p", {}), c=g.get("c", COL_PARED), id=g["id"]) for g in grupos]
    mapa = {}
    for k, g in enumerate(grupos):
        if k == 0:
            continue
        for cid in g.get("caras", []):
            mapa[cid] = k + 1
    # con recinto, la condición de la tapa de salida pasa al borde del recinto: la boca queda abierta y ya no es un borde
    rec = estado.get("recinto") or {}
    if rec.get("on") and "recinto" not in mapa:
        k = mapa.get(f"tapa:{rec.get('desde')}")
        if k and lista[k - 1]["t"] == "out":
            mapa["recinto"] = k
    abierto = None
    for cid in ids_presentes:
        if cid in mapa:
            continue
        if cid == "recinto":
            if abierto is None:
                lista.append(dict(n="recinto (abierto)", t="out", p={}, c="#4de1ff", id="recinto"))
                abierto = len(lista)
            mapa[cid] = abierto
        else:
            mapa[cid] = 1
    lista.append(dict(n="eje", t="eje", p={}, c="#3d5566", id="eje"))
    return lista, mapa, len(lista)


def asignacion(lista, mapa, ids):
    """{id de cara: id de grupo} de las caras presentes: con esto se sabe si la malla sigue valiendo tras editar grupos."""
    return {c: lista[mapa.get(c, 1) - 1]["id"] for c in sorted(ids)}


def huella_gas(carpeta):
    f = carpeta / "gas.json"
    return json.loads(f.read_text())["r"].get("huella") if f.exists() else None


def _seccion_plana(tri, c, n, e1, e2):
    """Polígonos (en coordenadas e1, e2 desde c) que deja la superficie `tri` al cortarla con el plano por c normal a n."""
    import modelo as Mo
    d = (tri - c) @ n
    m = (d.min(1) < 0) & (d.max(1) > 0)
    segs = []
    for t, q in zip(tri[m], d[m]):
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            if q[i] * q[j] < 0:
                X = t[i] + q[i] / (q[i] - q[j]) * (t[j] - t[i]) - c
                pts.append([X @ e1, X @ e2])
        if len(pts) == 2:
            segs.append(np.array(pts))
    return [z for z in Mo._lazos(segs) if len(z) > 3] if segs else []


def _area_centro(z):
    x, y = z[:, 0], z[:, 1]
    k = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = k.sum() / 2
    if abs(A) < 1e-12:
        return 0.0, z.mean(0)
    return abs(A), np.array([((x + np.roll(x, -1)) * k).sum(), ((y + np.roll(y, -1)) * k).sum()]) / (6 * A)


def _conducto(tri, c, n, largo, o, a):
    """Sigue el conducto que empieza en la tapa (centro c, sentido n hacia el gas) hasta `largo`, justo antes de la pared
    de la cámara. Devuelve [(área, centro 3D)] de sus orificios ahí. Es lo que decide el caudal con p₀ dada, no la tapa:
    un puerto Ø8 que acaba en un orificio Ø3 deja pasar lo que cabe por el de Ø3."""
    from matplotlib.path import Path as MPath
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    eje2 = np.array([(o - c) @ e1, (o - c) @ e2])
    previos, sigue = None, []
    for d in np.linspace(min(0.05, largo / 2), largo, max(2, min(80, int(largo / 0.2) + 1))):
        zs = [z for z in _seccion_plana(tri, c + d * n, n, e1, e2)]
        if previos is None:
            nuevos = [z for z in zs if MPath(z).contains_point((0, 0))]
        else:
            nuevos = [z for z in zs if any(MPath(z).contains_points(q).any() or MPath(q).contains_points(z).any() for q in previos)]
        if not nuevos or abs(n @ a) > 0.95 and any(MPath(z).contains_point(eje2) for z in nuevos):
            break                                       # el conducto terminó, o ya se juntó con el hueco central
        previos = nuevos
        sigue = [(A, c + d * n + q[0] * e1 + q[1] * e2) for A, q in map(_area_centro, nuevos)]
    return sigue


def _anillos(sec, lista, mapa, presentes, bx, br, s0, h, tri):
    """Tapas fuera del eje en 2D: el corte no las ve, así que su orificio se reparte en un anillo de la misma área.

    Girar el corte alrededor del eje convierte cada tramo de pared en un anillo, y uno de ancho w a radio r mide
    A = 2π·r·w. Con las mismas condiciones, el mismo caudal pide la misma área: w = A/(2π·r). A es la del orificio que
    da a la cámara (se sigue el conducto desde la tapa) y r su distancia al eje.
    Si w es menor que las celdas que lo cubren (área A_c), la cara queda abierta solo en la fracción φ = A/A_c: el solver
    toma φ·(flujo de entrada) + (1 − φ)·(flujo de pared). Devuelve (fichas, φ en las caras x, φ en las caras r)."""
    fx_, fr_ = np.ones(bx.shape, np.float32), np.ones(br.shape, np.float32)
    eje, out = sec.get("eje"), []
    if not eje:
        return out, fx_, fr_
    o, a = np.array(eje["o"], float), np.array(eje["a"], float)
    sem = np.array(sec["semilla"], float)
    rec = sec.get("recinto") or {}
    pared = np.array([False] + [c["t"] == "wall" for c in lista])
    for t in sec.get("tapas", []):
        cid = "tapa:" + str(t["id"])
        k = mapa.get(cid)
        if cid in presentes or k is None or lista[k - 1]["t"] not in ("in_m", "in_p", "out"):
            continue
        if rec.get("on") and rec.get("desde") == t["id"]:
            continue
        c = np.array(t["centro"], float)
        s = float((c - o) @ a)
        rv = c - o - s * a
        r = float(np.linalg.norm(rv))
        n = np.array(t["normal"], float)
        n /= np.linalg.norm(n)
        axial = abs(float(n @ a)) >= 0.95
        A_tapa = math.pi * float(t["radio"]) ** 2
        ficha = dict(n=lista[k - 1]["n"], tapa=cid, r=round(r, 3), area_tapa=round(A_tapa, 2), area_cad=round(A_tapa, 2), caras=0, area=0.0)
        out.append(ficha)
        if not axial and abs(float(n @ a)) > 0.3:
            ficha["motivo"] = "la tapa está inclinada respecto del eje"
            continue

        def pared_frente(s_, r_):
            """Índice de la cara de pared más cercana a la tapa, en la columna (axial) o la fila (radial) del orificio."""
            if axial:
                q = min(int(r_ / h), bx.shape[1] - 1)
                cand = np.flatnonzero(pared[bx[:, q]])
                return q, (int(cand[np.argmin(np.abs(s0 + cand * h - s))]) if len(cand) else None)
            q = min(max(int((s_ - s0) / h), 0), br.shape[0] - 1)
            cand = np.flatnonzero(pared[br[q]])
            return q, (int(cand[np.argmin(np.abs(cand * h - r))]) if len(cand) else None)

        q, p = pared_frente(s, r)
        if p is None:
            ficha["motivo"] = "no hay pared del corte frente a la tapa"
            continue
        # sentido hacia el gas y distancia hasta esa pared
        largo = abs(s0 + p * h - s) if axial else abs(p * h - r)
        n = (n if (n @ a) * (s0 + p * h - s) > 0 else -n) if axial else (n if n @ rv < 0 else -n)
        orif = _conducto(tri, c, n, largo - max(0.6 * h, 0.1), o, a) if largo > max(1.2 * h, 0.3) else []
        A, s_o, r_o = A_tapa, s, r
        if orif:
            A = float(sum(x for x, _ in orif))
            s_o = float(sum(x * ((y - o) @ a) for x, y in orif) / A)
            r_o = float(sum(x * np.linalg.norm(y - o - ((y - o) @ a) * a) for x, y in orif) / A)
            q, p2 = pared_frente(s_o, r_o)
            p = p if p2 is None else p2
        if axial:
            T, F = bx.T, fx_.T                          # vistas: T[radio, posición]
            areas = 2 * np.pi * (np.arange(T.shape[0]) + 0.5) * h * h
            centro = r_o / h - 0.5
        else:
            T, F = br, fr_                              # T[posición, radio]
            areas = np.full(T.shape[0], 2 * np.pi * p * h * h)
            centro = (s_o - s0) / h - 0.5
        lo = hi = q
        suma = areas[q]
        while suma < A:                                 # caras vecinas, hacia el lado más cercano al centro, hasta cubrir A
            op = [z for z in (lo - 1, hi + 1) if 0 <= z < T.shape[0] and pared[T[z, p]]]
            if not op:
                break
            z = min(op, key=lambda z: abs(z - centro))
            suma += areas[z]
            lo, hi = min(lo, z), max(hi, z)
        T[lo:hi + 1, p] = k                             # T y F son vistas: queda escrito en bx o br y en la apertura
        F[lo:hi + 1, p] = min(1.0, A / suma)
        ficha.update(caras=hi - lo + 1, area_cad=round(A, 2), area=round(float(min(A, suma)), 2), r=round(r_o, 3), orificios=len(orif),
                     w=round(A / (2 * math.pi * (r_o if axial else p * h)), 4), apertura=round(float(min(1.0, A / suma)), 4))
    return out, fx_, fr_


def _seg_cercano(P, A, B, chunk=4000):
    """Índice del segmento AB más cercano a cada punto de P."""
    out = np.empty(len(P), int)
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-30)
    for i in range(0, len(P), chunk):
        p = P[i:i + chunk, None, :]
        t = np.clip(((p - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
        q = A[None] + t[..., None] * AB[None]
        out[i:i + chunk] = np.argmin(((p - q) ** 2).sum(2), axis=1)
    return out


# ------------------------------------------------------------------------------------------- 2D

def malla_2d(carpeta, estado, h):
    sec = json.loads((carpeta / "gas_seccion.json").read_text())
    tramos = [t for t in sec["tramos"] if t["id"] != "eje"]
    if not tramos:
        raise SystemExit("el corte del gas está vacío")
    from matplotlib.path import Path as MPath
    sys.path.insert(0, str(RAIZ / "geometria"))
    import modelo as Mo
    lazos = Mo._lazos([np.array(t["sr"]) for t in sec["tramos"]])
    S = np.concatenate([np.array(t["sr"])[:, 0] for t in sec["tramos"]])
    R = np.concatenate([np.array(t["sr"])[:, 1] for t in sec["tramos"]])
    s0 = math.floor((S.min() - h) / h) * h
    s1 = math.ceil((S.max() + h) / h) * h
    r1 = math.ceil((R.max() + h) / h) * h
    pl = sec.get("plano")
    r0 = math.floor((R.min() - h) / h) * h if pl else 0.0
    nx, nr = int(round((s1 - s0) / h)), int(round((r1 - r0) / h))
    progreso(0.1, f"rejilla {nx} × {nr}")
    sc = s0 + (np.arange(nx) + 0.5) * h
    rc = r0 + (np.arange(nr) + 0.5) * h
    SC, RC = np.meshgrid(sc, rc, indexing="ij")
    pts = np.column_stack([SC.ravel(), RC.ravel()])
    dentro = np.zeros(len(pts), bool)
    for lz in lazos:
        if len(lz) >= 3:
            dentro ^= MPath(lz).contains_points(pts)
    fl = dentro.reshape(nx, nr)
    # solo el trozo conectado más grande (lo demás quedó aislado por ser más fino que una celda)
    lab, n = ndimage.label(fl)
    removidas = 0
    if n > 1:
        tam = ndimage.sum(fl, lab, range(1, n + 1))
        k = int(np.argmax(tam)) + 1
        removidas = int(fl.sum() - tam[k - 1])
        fl = lab == k
    progreso(0.4, "contornos")
    ids = sorted({t["id"] for t in tramos if t["id"]})
    lista, mapa, k_eje = contornos(estado, ids)
    A, B, quien = [], [], []
    for t in tramos:
        P = np.array(t["sr"])
        A.append(P[:-1]); B.append(P[1:]); quien += [t["id"]] * (len(P) - 1)
    A, B = np.vstack(A), np.vstack(B)
    tag_seg = np.array([mapa.get(q, 1) for q in quien], np.int16)
    # caras x (entre i-1 e i): fuera de la rejilla cuenta como sólido
    flp = np.zeros((nx + 2, nr), bool)
    flp[1:-1] = fl
    bx_m = flp[:-1] != flp[1:]                       # (nx+1, nr)
    ix, jx = np.where(bx_m)
    Px = np.column_stack([s0 + ix * h, r0 + (jx + 0.5) * h])
    bx = np.zeros((nx + 1, nr), np.int16)
    if len(Px):
        bx[ix, jx] = tag_seg[_seg_cercano(Px, A, B)]
    # caras r (entre j-1 y j); j = 0 es el eje
    flr = np.zeros((nx, nr + 2), bool)
    flr[:, 1:-1] = fl
    br_m = flr[:, :-1] != flr[:, 1:]                 # (nx, nr+1)
    br_m[:, 0] = False
    ir, jr = np.where(br_m)
    Pr = np.column_stack([s0 + (ir + 0.5) * h, r0 + jr * h])
    br = np.zeros((nx, nr + 1), np.int16)
    if len(Pr):
        br[ir, jr] = tag_seg[_seg_cercano(Pr, A, B)]
    rec = sec.get("recinto") or {}
    boca = rec.get("desde") if rec.get("on") else None
    if pl:                                          # sin eje ni anillos: solo cuentan las caras que el plano cruza
        anillos, fx_, fr_ = [], np.ones(bx.shape, np.float32), np.ones(br.shape, np.float32)
        asigna = asignacion(lista, mapa, set(ids))
    else:
        br[fl[:, 0], 0] = k_eje
        D3 = np.load(carpeta / "gas_superficie.npz")
        anillos, fx_, fr_ = _anillos(sec, lista, mapa, set(ids), bx, br, s0, h, D3["xyz"][D3["tri"]])
        asigna = asignacion(lista, mapa, set(ids) | {f"tapa:{t['id']}" for t in sec.get("tapas", []) if t["id"] != boca})
    # áreas por contorno (anillos): cara x a radio r_c → 2π r_c h; cara r a radio r_f → 2π r_f h
    area = np.zeros(len(lista) + 1)
    np.add.at(area, bx[ix, jx], 2 * np.pi * (jx + 0.5) * h * h * fx_[ix, jx])
    np.add.at(area, br[ir, jr], 2 * np.pi * jr * h * h * fr_[ir, jr])
    vol = float(2 * np.pi * (RC * fl).sum() * h * h)
    fuera = []
    if pl:                                          # por unidad de profundidad: el largo de cada contorno en el corte
        area[:] = 0.0
        np.add.at(area, bx[ix, jx], h)
        np.add.at(area, br[ir, jr], h)
        prof = float(str((estado.get("corte2d") or {}).get("prof") or pl["prof_auto"]).replace(",", "."))
        vol = float(fl.sum() * h * h * prof)
        en_corte = {k for k in range(1, len(lista) + 1) if area[k] > 0}
        for t in sec.get("tapas", []):              # entradas y salidas que este plano no cruza
            k = mapa.get(f"tapa:{t['id']}", 1)
            if t["id"] != boca and lista[k - 1]["t"] in ("in_m", "in_p", "out") and (f"tapa:{t['id']}" not in ids or k not in en_corte):
                fuera.append(dict(tapa=t.get("nombre", t["id"]), n=lista[k - 1]["n"]))
    progreso(0.7, "guardando")
    np.savez_compressed(carpeta / "malla_2d.npz", s0=s0, h=h, nx=nx, nr=nr, fluido=fl, bx=bx, br=br, apx=fx_, apr=fr_,
                        contornos=json.dumps(lista, ensure_ascii=False), area=area, **(dict(r0=r0, plano=json.dumps(pl)) if pl else {}))
    por = []
    for k, c in enumerate(lista, start=1):
        nc = int((bx == k).sum() + (br == k).sum())
        por.append(dict(n=c["n"], t=c["t"], c=c["c"], id=c["id"], caras=nc, area=round(float(area[k]), 2)))
    info = dict(tipo="2d", h=h, nx=nx, nr=nr, celdas=int(nx * nr), fluido=int(fl.sum()), removidas=removidas,
                volumen=round(vol, 1), volumen_gas=sec.get("volumen"), s_rng=[s0, s1], r_max=r1, contornos=por,
                anillos=anillos, asigna=asigna, gas=huella_gas(carpeta), corte=pl and dict(theta=pl["theta"], desfase=pl["desfase"]),
                cerradas=sorted(set(asigna) - set(ids) - {q["tapa"] for q in anillos}),      # tapas laterales que eran pared: sin anillo
                t=time.strftime("%Y-%m-%d %H:%M"))
    if pl:
        info.update(r_min=r0, prof=prof, prof_auto=pl["prof_auto"], fuera=fuera, volumen_gas=pl["area"] * prof if not rec.get("on") else None)
    _vista_2d(carpeta, fl, bx, br, lista, s0, h, info, r0)
    (carpeta / "malla_2d.json").write_text(json.dumps(info, ensure_ascii=False))
    return info


def _vista_2d(carpeta, fl, bx, br, lista, s0, h, info, r0=0.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    nx, nr = fl.shape
    asp = (nr * h) / (nx * h)
    W = 12.0
    fig = plt.figure(figsize=(W, max(2.2, W * asp * 1.05)), dpi=110)
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.9])
    fig.patch.set_facecolor("#05080d"); ax.set_facecolor("#05080d")
    ax.imshow(np.where(fl.T, 1.0, np.nan), origin="lower", extent=[s0, s0 + nx * h, r0, r0 + nr * h], cmap="Blues", vmin=0, vmax=3,
              interpolation="nearest", alpha=0.9)
    if nx * nr < 250_000:   # líneas de la rejilla solo si se distinguen
        gx = [[(s0 + i * h, r0), (s0 + i * h, r0 + nr * h)] for i in range(nx + 1)]
        gr = [[(s0, r0 + j * h), (s0 + nx * h, r0 + j * h)] for j in range(nr + 1)]
        ax.add_collection(LineCollection(gx + gr, colors="#4de1ff", linewidths=0.15, alpha=0.18))
    for k, c in enumerate(lista, start=1):
        ii, jj = np.where(bx == k)
        segs = [[(s0 + i * h, r0 + j * h), (s0 + i * h, r0 + (j + 1) * h)] for i, j in zip(ii, jj)]
        ii, jj = np.where(br == k)
        segs += [[(s0 + i * h, r0 + j * h), (s0 + (i + 1) * h, r0 + j * h)] for i, j in zip(ii, jj)]
        if segs:
            ax.add_collection(LineCollection(segs, colors=c["c"], linewidths=2.2 if c["t"] not in ("wall", "eje") else 1.2,
                                             linestyles="dashed" if c["t"] == "eje" else "solid"))
    ax.set_xlim(s0, s0 + nx * h); ax.set_ylim(r0 - 0.5 * h, r0 + nr * h)
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.0, -0.04, tr("malla 2D · h {0} mm · {1} celdas de gas · ", h, f"{info['fluido']:,}") + (tr("corte plano θ {0}° · V = L Σ h² = {1} cm³ con L {2} mm", f"{info['corte']['theta']:g}", f"{info['volumen'] / 1000:.1f}", f"{info['prof']:.1f}")
            if info.get("corte") else f"V = 2π Σ r h² = {info['volumen'] / 1000:.1f} cm³"),
            transform=ax.transAxes, color="#8ea3b3", fontsize=9, family="monospace", va="top")
    fig.savefig(carpeta / "malla_2d.png", facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------------------------------- 3D

def dentro_de(P, lo, h, n, avance=lambda f: None):
    """Celdas (n[0], n[1], n[2]) cuyo centro queda dentro de la superficie cerrada P (T, 3, 3), por cruces de rayos."""
    d_ray = int(np.argmax(n))                               # rayos a lo largo de la dirección más larga
    a1, a2 = [d for d in range(3) if d != d_ray]
    # pequeño desplazamiento irracional: un rayo nunca pasa exacto por una arista o un vértice
    off = np.array([0.5 + 1e-7 * math.pi, 0.5 + 1e-7 * math.e])
    u = (P[:, :, a1] - lo[a1]) / h - off[0]
    v = (P[:, :, a2] - lo[a2]) / h - off[1]
    w = (P[:, :, d_ray] - lo[d_ray]) / h - 0.5
    j0 = np.clip(np.ceil(u.min(1)), 0, n[a1] - 1).astype(int); j1 = np.clip(np.floor(u.max(1)), -1, n[a1] - 1).astype(int)
    k0 = np.clip(np.ceil(v.min(1)), 0, n[a2] - 1).astype(int); k1 = np.clip(np.floor(v.max(1)), -1, n[a2] - 1).astype(int)
    nj, nk = np.maximum(j1 - j0 + 1, 0), np.maximum(k1 - k0 + 1, 0)
    cnt = np.zeros((n[a1], n[a2], n[d_ray] + 1), np.int16)
    tri_ids = np.arange(len(P))
    total = int((nj * nk).sum())
    hecho = 0
    for lote in np.array_split(tri_ids, max(1, total // 2_000_000 + 1)):
        rep = (nj * nk)[lote]
        t = np.repeat(lote, rep)
        if not len(t):
            continue
        base = np.repeat(np.cumsum(rep) - rep, rep)
        loc = np.arange(len(t)) - base
        jj = j0[t] + loc // nk[t]
        kk = k0[t] + loc % nk[t]
        # coordenadas baricéntricas del punto (jj, kk) en la proyección del triángulo
        x0, y0 = u[t, 0], v[t, 0]
        x1, y1 = u[t, 1], v[t, 1]
        x2, y2 = u[t, 2], v[t, 2]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        l0 = ((y1 - y2) * (jj - x2) + (x2 - x1) * (kk - y2)) / det
        l1 = ((y2 - y0) * (jj - x2) + (x0 - x2) * (kk - y2)) / det
        l2 = 1 - l0 - l1
        dentro = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        wz = l0 * w[t, 0] + l1 * w[t, 1] + l2 * w[t, 2]
        ic = np.clip(np.ceil(wz[dentro]), 0, n[d_ray]).astype(int)
        np.add.at(cnt, (jj[dentro], kk[dentro], ic), 1)
        hecho += len(t)
        avance(hecho / max(total, 1))
    fl = (np.cumsum(cnt, axis=2)[:, :, :-1] % 2 == 1)
    return np.transpose(fl, np.argsort([a1, a2, d_ray]))     # a (x, y, z)


def puntos_superficie(P, h):
    """Puntos repartidos por los triángulos, normal unitaria y área de cada uno, y de qué triángulo es cada punto.
    En un triángulo grande el centro puede quedar lejos de sus bordes: por eso se reparten varios."""
    nv = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a_tri = 0.5 * np.linalg.norm(nv, axis=1)
    nv = nv / np.maximum(2 * a_tri, 1e-30)[:, None]
    lado_max = np.max([np.linalg.norm(P[:, i] - P[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    m_sub = np.clip(np.ceil(lado_max / h), 1, 40).astype(int)
    pts, de = [], []
    for m in np.unique(m_sub):
        ts = np.flatnonzero(m_sub == m)
        ij = np.array([(i, j) for i in range(m) for j in range(m - i)], float)
        l1, l2 = (ij[:, 0] + 1 / 3) / m, (ij[:, 1] + 1 / 3) / m
        Q = P[ts, 0][:, None] * (1 - l1 - l2)[None, :, None] + P[ts, 1][:, None] * l1[None, :, None] + P[ts, 2][:, None] * l2[None, :, None]
        pts.append(Q.reshape(-1, 3)); de.append(np.repeat(ts, len(ij)))
    return np.vstack(pts), np.concatenate(de), nv, a_tri


def malla_3d(carpeta, estado, h):
    from scipy.spatial import cKDTree
    D = np.load(carpeta / "gas_superficie.npz")
    xyz, tri, cara, nombres = D["xyz"], D["tri"], D["cara"], [str(n) for n in D["nombres"]]
    lista, mapa, _ = contornos(estado, nombres)
    tag_tri = np.array([mapa.get(nombres[c], 1) for c in cara], np.int16)
    lo = xyz.min(0) - h
    hi = xyz.max(0) + h
    sec = carpeta / "gas_seccion.json"
    sec = json.loads(sec.read_text()) if sec.exists() else {}
    eje = sec.get("eje")
    if eje and np.abs(eje["a"]).max() > 1 - 1e-6:
        for d in range(3):
            if d != int(np.argmax(np.abs(eje["a"]))):       # el eje cae justo entre dos celdas
                lo[d] = eje["o"][d] - math.ceil((eje["o"][d] - lo[d]) / h) * h
    n = np.ceil((hi - lo) / h - 1e-9).astype(int)
    ntot = int(np.prod(n))
    progreso(0.05, f"rejilla {n[0]}×{n[1]}×{n[2]} = {ntot / 1e6:.2f} M celdas")
    if ntot > 60e6:
        raise SystemExit(f"{ntot / 1e6:.0f} M celdas: demasiadas para una malla uniforme. Usa la adaptativa (fina solo en los conductos), o sube h")
    P = xyz[tri]                                            # (T, 3, 3)
    fl = dentro_de(P, lo, h, n, lambda f: progreso(0.05 + 0.5 * f, "contando cruces de rayos"))
    progreso(0.6, "trozos aislados")
    lab, nl = ndimage.label(fl)
    removidas = 0
    if nl > 1:
        tam = ndimage.sum(fl, lab, range(1, nl + 1))
        k = int(np.argmax(tam)) + 1
        removidas = int(fl.sum() - tam[k - 1])
        fl = lab == k
    del lab
    progreso(0.7, "caras de contorno")
    pts, de, nv, a_tri = puntos_superficie(P, h)
    arbol = cKDTree(pts)
    caras, normales, de_cad = [], [], []
    area_cad = np.zeros(len(lista) + 1)
    np.add.at(area_cad, tag_tri, a_tri)
    area = np.zeros(len(lista) + 1)
    for d in range(3):
        pad = [(0, 0)] * 3
        pad[d] = (1, 1)
        fp = np.pad(fl, pad)
        sl0 = [slice(None)] * 3; sl0[d] = slice(0, -1)
        sl1 = [slice(None)] * 3; sl1[d] = slice(1, None)
        borde = fp[tuple(sl0)] != fp[tuple(sl1)]
        idx = np.argwhere(borde)                            # índice de cara a lo largo de d: 0..n_d
        c = lo + (idx + 0.5) * h
        c[:, d] = lo[d] + idx[:, d] * h
        _, it = arbol.query(c, workers=1)
        it = de[it]
        tg = tag_tri[it]
        normales.append(nv[it]); de_cad.append(cara[it])
        lado = fp[tuple(sl1)][tuple(idx.T)]                 # True: el gas está del lado +d de la cara
        caras.append(np.column_stack([idx, np.full(len(idx), d), np.where(lado, 1, -1), tg]).astype(np.int32))
        np.add.at(area, tg, h * h)
    caras = np.vstack(caras)
    normales, de_cad = np.vstack(normales).astype(np.float32), np.concatenate(de_cad).astype(np.int32)
    # área vista a lo largo de la normal real: Σ |n·e| h². Para una cara plana, la escalera proyectada mide lo mismo que la cara
    area_p = np.zeros(len(lista) + 1)
    np.add.at(area_p, caras[:, 5], np.abs(normales[np.arange(len(caras)), caras[:, 3]]) * h * h)
    vol = float(fl.sum() * h ** 3)
    progreso(0.85, "guardando")
    np.savez_compressed(carpeta / "malla_3d.npz", lo=lo, h=h, n=n, fluido=np.packbits(fl.ravel()), caras=caras,
                        normales=normales, de_cad=de_cad, nombres=np.array(nombres),
                        eje=np.array([eje["o"], eje["a"]], float) if eje else np.zeros((0, 3)),
                        contornos=json.dumps(lista, ensure_ascii=False))
    por = [dict(n=c["n"], t=c["t"], c=c["c"], id=c["id"], caras=int((caras[:, 5] == k).sum()), area=round(float(area[k]), 2),
                area_p=round(float(area_p[k]), 2), area_cad=round(float(area_cad[k]), 2))
           for k, c in enumerate(lista, start=1) if c["t"] != "eje"]
    vgas = sec.get("volumen")

    def lado_en(x):
        i = np.floor((x - lo) / h).astype(int)
        ok = ((i >= 0) & (i < n)).all(1)
        ok[ok] = fl[tuple(i[ok].T)]
        return np.where(ok, h, 0.0)
    info = dict(tipo="3d", garganta=GA.medir(P.astype(float), tag_tri, lista, sec, lado_en), h=h, n=n.tolist(), celdas=ntot, fluido=int(fl.sum()), removidas=removidas, volumen=round(vol, 1),
                volumen_gas=vgas, contornos=por, caras=int(len(caras)), asigna=asignacion(lista, mapa, set(nombres)), gas=huella_gas(carpeta), t=time.strftime("%Y-%m-%d %H:%M"),
                # medido con 0.30 y 1.66 M de celdas: ~600 MB de base (Python + JAX) y 1.76 kB por celda en float64, 1.03 en float32
                memoria_solver_mb=round(600 + int(fl.sum()) * 1.76e-3), memoria_solver_mb_32=round(600 + int(fl.sum()) * 1.03e-3))
    _vista_3d(carpeta, fl, caras, lista, lo, h, info)
    (carpeta / "malla_3d.json").write_text(json.dumps(info, ensure_ascii=False))
    return info


# ------------------------------------------------------------------------------------------- cuña periódica

def dentro_columnas(P, y, z, s0, h, nx):
    """Qué celdas quedan dentro de la superficie P (T, 3, 3, en ejes s, y, z), en columnas paralelas a s por los puntos (y, z)."""
    from scipy.spatial import cKDTree
    y, z = y + 1e-6 * math.pi, z + 1e-6 * math.e                    # que ningún rayo pase justo por una arista
    Q = P[..., 1:]
    c = 0.5 * (Q.min(1) + Q.max(1))
    rad = np.linalg.norm(Q - c[:, None], axis=2).max(1)
    L = cKDTree(np.column_stack([y, z])).query_ball_point(c, rad * (1 + 1e-9), workers=-1)
    t = np.repeat(np.arange(len(P)), [len(x) for x in L])
    cnt = np.zeros((len(y), nx + 1), np.int32)
    if len(t):
        q = np.concatenate([np.asarray(x, int) for x in L if len(x)])
        x0, y0, x1, y1, x2, y2 = Q[t, 0, 0], Q[t, 0, 1], Q[t, 1, 0], Q[t, 1, 1], Q[t, 2, 0], Q[t, 2, 1]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        l0 = ((y1 - y2) * (y[q] - x2) + (x2 - x1) * (z[q] - y2)) / det
        l1 = ((y2 - y0) * (y[q] - x2) + (x0 - x2) * (z[q] - y2)) / det
        l2 = 1 - l0 - l1
        d = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        w = (l0 * P[t, 0, 0] + l1 * P[t, 1, 0] + l2 * P[t, 2, 0])[d]
        np.add.at(cnt, (q[d], np.clip(np.ceil((w - s0) / h - 0.5), 0, nx).astype(int)), 1)
    return np.cumsum(cnt, axis=1)[:, :-1] % 2 == 1


def malla_cuna(carpeta, estado, h, k):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    for d in ("geometria", "combustion"):
        sys.path.insert(0, str(RAIZ / d))
    import malla_cuna as MC
    from leer_step import _marco
    if not 2 <= k <= 72:
        raise SystemExit("la cuña necesita entre 2 y 72 repeticiones por vuelta")
    sec = json.loads((carpeta / "gas_seccion.json").read_text()) if (carpeta / "gas_seccion.json").exists() else {}
    if not sec.get("eje"):
        raise SystemExit("la cuña necesita un eje: elígelo en Geometría → Eje")
    o, a = np.array(sec["eje"]["o"], float), np.array(sec["eje"]["a"], float)
    BL = np.stack([a, *_marco(a)])                          # filas: s, y, z (θ = 0 en y)
    D = np.load(carpeta / "gas_superficie.npz")
    cara, nombres = D["cara"], [str(n) for n in D["nombres"]]
    lista, mapa, k_eje = contornos(estado, nombres)
    tag_tri = np.array([mapa.get(nombres[c], 1) for c in cara], np.int16)
    P = ((D["xyz"] - o) @ BL.T)[D["tri"]]                     # (T, 3, 3) en (s, y, z)
    ang = 2 * math.pi / k
    # la cuña se centra en la primera entrada (o agujero) fuera del eje: así sale entera en los cortes
    G = json.loads((carpeta / "gas.json").read_text())["r"] if (carpeta / "gas.json").exists() else {}
    th_ref = 0.0
    con = [t for t in sec.get("tapas", []) if lista[mapa.get(f"tapa:{t['id']}", 1) - 1]["t"] != "wall"]
    for c in [BL[1:] @ (np.array(t["centro"], float) - o) for t in con]:
        if np.hypot(*c) > 0.05:
            th_ref = math.atan2(c[1], c[0])
            break
    else:
        if G.get("rasgos"):
            th_ref = math.radians(G["rasgos"][0]["th"])
    th0 = th_ref - ang / 2
    s0 = math.floor((P[..., 0].min() - h) / h) * h
    nx = int(math.ceil((P[..., 0].max() + h - s0) / h - 1e-9))
    nr = int(math.ceil(np.linalg.norm(P[..., 1:], axis=2).max() / h - 1e-9)) + 1
    nth = MC.anillos(nr, ang)
    nt = int(nth.max())
    progreso(0.05, f"rejilla {nx} × {nr} × {nt}")
    if nx * int(nth.sum()) > 60e6:
        raise SystemExit(f"{nx * int(nth.sum()) / 1e6:.0f} M celdas: demasiadas para esta máquina; sube h")
    jq = np.argwhere(MC.validas(1, nth)[0])                   # columnas (anillo, ángulo)
    r_c, th_c = (jq[:, 0] + 0.5) * h, th0 + (jq[:, 1] + 0.5) * ang / nth[jq[:, 0]]

    def sector(m):
        t = th_c + m * ang
        f = np.zeros((nx, nr, nt), bool)
        f[:, jq[:, 0], jq[:, 1]] = dentro_columnas(P, r_c * np.cos(t), r_c * np.sin(t), s0, h, nx).T
        return f

    def numerar(f):
        n_ = np.full(f.shape, -1, np.int64)
        n_[f] = np.arange(int(f.sum()))
        return n_
    fl = sector(0)
    V = lambda f: float((f * ((np.arange(nr) + 0.5) * h * h * h * ang / nth)[None, :, None]).sum())
    # ---- ¿la pieza se repite? Diferencias de una celda en los bordes son del teselado; algo más grueso es otra geometría
    peor = 0.0
    for m in range(1, k):
        progreso(0.1 + 0.4 * m / k, f"comprobando la repetición {m} de {k - 1}")
        dif = fl ^ sector(m)
        if dif.any():
            hondo = dif.copy()
            for L, R in MC.vecinos(np.where(dif, 1, -1), nth):
                if L.shape[0] == nx + 1:
                    hondo &= (L[:-1] > 0) & (R[1:] > 0)
            for j, n in enumerate(nth):
                if n > 2:
                    hondo[:, j, :n] &= np.roll(dif[:, j, :n], 1, 1) & np.roll(dif[:, j, :n], -1, 1)
                if 0 < j < nr - 1:
                    a_, b_ = nth[j] // nth[j - 1], nth[j + 1] // nth[j]
                    q = np.arange(n)
                    hondo[:, j, :n] &= dif[:, j - 1, q // a_] & dif[:, j + 1, q * b_]
            peor = max(peor, V(dif) / max(V(fl), 1e-9))
            if hondo.any() or peor > 0.03:
                i, j, q = np.argwhere(hondo if hondo.any() else dif)[0]
                raise SystemExit(f"la pieza no se repite cada {360 / k:g}°: cerca de s = {s0 + i * h:.1f} mm, r = {(j + 0.5) * h:.1f} mm hay algo que no está igual "
                                 f"al girar {360 * m / k:g}°. Usa otro ángulo o la malla 3D")
    # ---- solo el trozo conectado más grande
    num = numerar(fl)
    removidas = 0
    if fl.any():
        pares = [(L[(L >= 0) & (R >= 0)], R[(L >= 0) & (R >= 0)]) for L, R in MC.vecinos(num, nth)]
        i, j = np.concatenate([p[0] for p in pares]), np.concatenate([p[1] for p in pares])
        N = int(fl.sum())
        nl, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(N, N)), directed=False)
        if nl > 1:
            q = lab == np.bincount(lab).argmax()
            removidas = int(N - q.sum())
            fl[fl] = q
            num = numerar(fl)
    progreso(0.6, "caras de contorno")
    pts, de, nv, a_tri = puntos_superficie(P, h)
    arbol = cKDTree(pts)
    K = len(lista)
    area, area_p, area_cad = np.zeros(K + 1), np.zeros(K + 1), np.zeros(K + 1)
    np.add.at(area_cad, tag_tri, a_tri)
    caras, normales, de_cad, giradas = [], [], [], np.zeros((K + 1, 2))
    for d, (L, R) in enumerate(MC.vecinos(num, nth)):
        idx = np.argwhere((L >= 0) != (R >= 0))
        if d == 1:
            idx = idx[idx[:, 1] > 0]                          # sobre el eje no hay pared: esa cara mide cero
        s, r, th, A = MC.caras(d, idx, nth, h, ang)
        th = th + th0
        X = np.column_stack([s0 + s, r * np.cos(th), r * np.sin(th)])
        t = de[arbol.query(X, workers=-1)[1]]
        tg = tag_tri[t]
        cs, sn, cero = np.cos(th), np.sin(th), np.zeros(len(th))
        e = np.stack([np.ones(len(th)), cero, cero] if d == 0 else [cero, cs, sn] if d == 1 else [cero, -sn, cs], 1)
        w = np.abs((nv[t] * e).sum(1))
        np.add.at(area, tg, A); np.add.at(area_p, tg, w * A)
        caras.append(np.column_stack([idx, np.full(len(idx), d), tg]).astype(np.int32))
        normales.append(nv[t] @ BL); de_cad.append(cara[t])   # la normal se guarda en ejes del CAD
        abre_ = np.array([False] + [c["t"] in ("in_m", "in_p", "out") for c in lista])[tg]
        for m in range(1, k):                                 # la misma cara, girada: ¿es del mismo grupo?
            t_ = th[abre_] + m * ang
            g2 = tag_tri[de[arbol.query(np.column_stack([X[abre_, 0], r[abre_] * np.cos(t_), r[abre_] * np.sin(t_)]), workers=-1)[1]]]
            np.add.at(giradas, tg[abre_], np.stack([A[abre_] * (g2 == tg[abre_]), A[abre_]], 1))
    area, area_p = area * k, area_p * k                       # de la vuelta completa, para comparar con el CAD
    rec = sec.get("recinto") or {}
    boca = f"tapa:{rec.get('desde')}" if rec.get("on") else None
    for g in range(1, K + 1):
        if lista[g - 1]["t"] not in ("in_m", "in_p", "out") or lista[g - 1]["id"] == "recinto" or area_cad[g] <= 0:
            continue
        q = area_p[g] / area_cad[g]
        if q < 0.6 or giradas[g, 1] > 0 and giradas[g, 0] < 0.7 * giradas[g, 1] or q > 1.6:
            raise SystemExit(f"«{lista[g - 1]['n']}» no se repite cada {360 / k:g}°: en la cuña mide {area_p[g]:.1f} mm² por vuelta y en el CAD {area_cad[g]:.1f}. "
                             "O no está repartida por igual, o es más fina que las celdas: usa otro ángulo, otro h o la malla 3D")
    progreso(0.85, "guardando")
    # centro de cada cara del CAD (para el giro de las entradas), en mm y ejes del CAD
    peso = a_tri[de] / np.bincount(de, minlength=len(a_tri))[de]
    tot = np.maximum(np.bincount(cara[de], weights=peso, minlength=len(nombres)), 1e-30)
    cen = np.stack([np.bincount(cara[de], weights=peso * pts[:, i], minlength=len(nombres)) / tot for i in range(3)], 1) @ BL + o
    np.savez_compressed(carpeta / "malla_cuna.npz", h=h, s0=s0, k=k, th0=th0, th_ref=th_ref, nth=nth, n=np.array([nx, nr, nt]), fluido=np.packbits(fl.ravel()), o=o, base=BL,
                        caras=np.vstack(caras), normales=np.vstack(normales).astype(np.float32), de_cad=np.concatenate(de_cad).astype(np.int32), centros=cen,
                        contornos=json.dumps(lista, ensure_ascii=False))
    por = [dict(n=c["n"], t=c["t"], c=c["c"], id=c["id"], area=round(float(area[g]), 2), area_p=round(float(area_p[g]), 2), area_cad=round(float(area_cad[g]), 2))
           for g, c in enumerate(lista, start=1) if c["t"] != "eje"]
    N = int(fl.sum())
    info = dict(tipo="cuna", h=h, k=k, angulo=360 / k, th0=math.degrees(th0) % 360, n=[nx, nr, nt], celdas=int(nx * nth.sum()), fluido=N, removidas=removidas, desigual=round(peor, 5),
                volumen=round(V(fl) * k, 1), volumen_gas=sec.get("volumen"), contornos=por, asigna=asignacion(lista, mapa, set(nombres)), gas=huella_gas(carpeta),
                t=time.strftime("%Y-%m-%d %H:%M"), memoria_solver_mb=round(600 + N * 2.0e-3), memoria_solver_mb_32=round(600 + N * 1.2e-3))
    _vista_cuna(carpeta, num, np.vstack(caras), lista, dict(nth=nth, s0=s0, h=h, ang=ang, th0=th0, th_ref=th_ref), info)
    (carpeta / "malla_cuna.json").write_text(json.dumps(info, ensure_ascii=False))
    return info


def _vista_cuna(carpeta, num, caras, lista, C, info):
    """Un corte a lo largo por el centro de la cuña y otro por su borde, y dos transversales con la vuelta completa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    import malla_cuna as MC
    h, nth, (nx, nr, _) = C["h"], C["nth"], num.shape
    N = int(num.max()) + 1
    col = np.tile([0.16, 0.36, 0.48], (N + 1, 1)); col[N] = [0.02, 0.03, 0.05]
    for d, (L, R) in enumerate(MC.vecinos(num, nth)):          # las celdas pegadas a una entrada o salida, del color de su grupo
        q = caras[caras[:, 3] == d]
        q = q[np.array([False] + [c["t"] not in ("wall", "eje") for c in lista])[q[:, 4]]]
        ix = tuple(q[:, :3].T)
        col[np.maximum(L[ix], R[ix])] = [to_rgb(lista[g - 1]["c"]) for g in q[:, 4]] if len(q) else np.zeros((0, 3))
    celda = lambda s, y, z: MC.buscar(num, nth, C["s0"], h, C["ang"], C["th0"], s, y, z)
    s1, R_ = C["s0"] + nx * h, nr * h
    S, Y = np.meshgrid(np.arange(C["s0"] + h / 2, s1, h), np.arange(-R_ + h / 2, R_, h), indexing="ij")
    ac = np.cumsum((num >= 0).sum((1, 2)))
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.4), dpi=100, gridspec_kw=dict(width_ratios=[1.4, 1.4, 1, 1]))
    fig.patch.set_facecolor("#05080d")
    for ax, th, t in ((axs[0], C["th_ref"], "a lo largo, por el centro (θ {0}°)"), (axs[1], C["th_ref"] + C["ang"] / 2, "a lo largo, por el borde (θ {0}°)")):
        ax.imshow(np.transpose(col[celda(S, Y * np.cos(th), Y * np.sin(th))], (1, 0, 2)), origin="lower", interpolation="nearest", extent=[C["s0"], s1, -R_, R_])
        ax.set_title(tr(t, f"{math.degrees(th) % 360:.0f}"), color="#8ea3b3", fontsize=9, family="monospace")
    y = np.arange(-R_ + h / 2, R_, h / 2)
    Y, Z = np.meshgrid(y, y, indexing="ij")
    con = np.unique(caras[np.isin(caras[:, 4], [g for g, c in enumerate(lista, 1) if c["t"] in ("in_m", "in_p")]), 0])
    s_in = C["s0"] + (np.median(con) + 0.5) * h if len(con) else C["s0"] + (np.searchsorted(ac, 0.1 * ac[-1]) + 0.5) * h
    for ax, s in ((axs[2], s_in), (axs[3], C["s0"] + (np.searchsorted(ac, 0.5 * ac[-1]) + 0.5) * h)):
        ax.imshow(np.transpose(col[celda(np.full(Y.shape, s), Y, Z)], (1, 0, 2)), origin="lower", interpolation="nearest", extent=[-R_, R_, -R_, R_])
        for th in (C["th0"], C["th0"] + C["ang"]):
            ax.plot([0, R_ * np.cos(th)], [0, R_ * np.sin(th)], color="#4de1ff", lw=1)
        ax.set_title(tr("transversal en s = {0} mm", f"{s:.1f}"), color="#8ea3b3", fontsize=9, family="monospace")
    for ax in axs:
        ax.set_facecolor("#05080d"); ax.tick_params(colors="#3d5566", labelsize=7)
        for q in ax.spines.values():
            q.set_color("#1d2a35")
    fig.suptitle(tr("cuña de {0}° ({1} por vuelta) · h {2} mm · {3} celdas de gas · V = {4} cm³ por vuelta", f"{info['angulo']:g}", info["k"], h, f"{info['fluido']:,}", f"{info['volumen'] / 1000:.1f}"),
                 color="#bfeefa", fontsize=10, family="monospace")
    fig.savefig(carpeta / "malla_cuna.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def _vista_3d(carpeta, fl, caras, lista, lo, h, info):
    """Tres cortes por el centro del gas, con las caras de contorno coloreadas por grupo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    n = np.array(fl.shape)
    cm = np.argwhere(fl).mean(0).astype(int) if fl.any() else n // 2
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), dpi=100)
    fig.patch.set_facecolor("#05080d")
    cols = np.array([to_rgb(c["c"]) for c in lista])
    nombres = "xyz"
    for a, d in zip(axs, range(3)):
        o = [k for k in range(3) if k != d]
        sl = [slice(None)] * 3; sl[d] = cm[d]
        img = np.zeros((n[o[0]], n[o[1]], 3)) + np.array([0.02, 0.03, 0.05])
        img[fl[tuple(sl)]] = [0.16, 0.36, 0.48]
        # caras de contorno en el plano del corte (las paralelas a los otros dos ejes)
        m = (caras[:, d] == cm[d]) & (caras[:, 3] != d)
        for i0, i1, i2, dd, lado, tg in caras[m]:
            ijk = np.array([i0, i1, i2])
            if lado < 0:
                ijk[dd] -= 1
            ijk[dd] = min(max(ijk[dd], 0), n[dd] - 1)
            img[ijk[o[0]], ijk[o[1]]] = cols[tg - 1]
        a.imshow(np.transpose(img, (1, 0, 2)), origin="lower", interpolation="nearest",
                 extent=[lo[o[0]], lo[o[0]] + n[o[0]] * h, lo[o[1]], lo[o[1]] + n[o[1]] * h])
        a.set_title(tr("corte {0} = {1} mm", nombres[d], f"{lo[d] + (cm[d] + 0.5) * h:.1f}"), color="#8ea3b3", fontsize=9, family="monospace")
        a.set_facecolor("#05080d"); a.tick_params(colors="#3d5566", labelsize=7)
        for s in a.spines.values():
            s.set_color("#1d2a35")
    fig.suptitle(tr("malla 3D cartesiana · h {0} mm · {1} M celdas de gas · V = {2} cm³", h, f"{info['fluido'] / 1e6:.2f}", f"{info['volumen'] / 1000:.1f}"),
                 color="#bfeefa", fontsize=10, family="monospace")
    fig.savefig(carpeta / "malla_3d.png", facecolor=fig.get_facecolor())
    plt.close(fig)


# ------------------------------------------------------------------------------------------- tetra (gmsh)

def malla_tetra(carpeta, estado, h):
    import gmsh
    sys.path.insert(0, str(RAIZ / "geometria"))
    import modelo as Mo
    import leer_step as L
    import fusionar as Fu
    step = Fu.preparado(carpeta / "modelo.step")
    if step.name.endswith("_sin_fusionar.brep"):
        raise SystemExit("los cuerpos de este archivo no se pudieron fusionar: no hay volumen de gas que mallar")
    tapas = [dict(centro=np.array(t["centro"]), normal=np.array(t["normal"]), radio=float(t["radio"]), id=t["id"])
             for t in estado.get("tapas", []) if t.get("on", True)]
    sem = (estado.get("semilla") or {}).get("punto")
    if sem is None:
        raise SystemExit("falta la semilla (Geometría → Volumen de gas)")
    progreso(0.05, "rehaciendo el sólido")
    L._ini()
    gmsh.option.setNumber("General.Terminal", 1)
    Mo.preparar(step, "modelo", divisiones=estado.get("divisiones", []))
    M = Mo.analizar_caras(h_malla=max(h, 1.0))
    progreso(0.2, "volumen de gas")
    G = Mo.extraer_gas(step, estado.get("divisiones", []), tapas, sem, mallar=False)
    if G.get("fuga") is not False:
        raise SystemExit("el gas no está cerrado: revisa tapas y semilla")
    G = Mo.extraer_gas(step, estado.get("divisiones", []), tapas, sem, mallar=True, h_malla=max(h, 1.0))
    ident = Mo.identificar(G["caras"], G["xyz"], G["tri"], M["caras"], tapas)
    gmsh.model.setCurrent("gas")
    ids = {}
    for tag, v in ident.items():
        if v is not None and v.startswith("tapa:"):
            v = "tapa:" + tapas[int(v.split(":")[1])]["id"]
        ids[tag] = v or f"g{tag}"
    lista, mapa, _ = contornos(estado, sorted(set(ids.values())))
    gmsh.model.mesh.clear()
    por_grupo = {}
    for tag, v in ids.items():
        por_grupo.setdefault(mapa.get(v, 1), []).append(tag)
    for k, tags in por_grupo.items():
        pg = gmsh.model.addPhysicalGroup(2, tags)
        gmsh.model.setPhysicalName(2, pg, lista[k - 1]["n"])
    pv = gmsh.model.addPhysicalGroup(3, [G["vol_tag"]])
    gmsh.model.setPhysicalName(3, pv, "gas")
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h / 10)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)          # HXT: paralelo y rápido
    gmsh.option.setNumber("General.NumThreads", 4)
    progreso(0.35, "mallando superficies")
    gmsh.model.mesh.generate(2)
    progreso(0.55, "mallando el volumen (tetraedros)")
    gmsh.model.mesh.generate(3)
    progreso(0.85, "escribiendo")
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)      # el formato por defecto (4.x) no lo entiende meshio
    gmsh.write(str(carpeta / "malla_tetra.msh"))
    tipos, etags, _ = gmsh.model.mesh.getElements(3)
    n_tet = int(sum(len(e) for e in etags))
    n_nod = len(gmsh.model.mesh.getNodes()[0])
    # Calidad SICN de TODOS los tetraedros: 1 = regular, 0 = aplastado (volumen nulo), < 0 = invertido.
    q = np.concatenate([gmsh.model.mesh.getElementQualities(e, "minSICN") for t, e in zip(tipos, etags) if t == 4 and len(e)]
                       or [np.zeros(0)])
    error_vtu = None
    (carpeta / "malla_tetra.vtu").unlink(missing_ok=True)       # que no quede el de una malla anterior
    try:
        import meshio
        m = meshio.read(carpeta / "malla_tetra.msh")
        meshio.write(carpeta / "malla_tetra.vtu", m)
    except Exception as e:                                      # la malla .msh ya está bien: se avisa y se sigue
        error_vtu = f"{type(e).__name__}: {e}"
        print(f"AVISO: no se pudo escribir malla_tetra.vtu ({error_vtu})", flush=True)
    info = dict(tipo="tetra", h=h, nodos=n_nod, tetraedros=n_tet, calidad_min=round(float(q.min()), 3) if len(q) else None,
                calidad_media=round(float(q.mean()), 3) if len(q) else None, malos=int((q < 0.1).sum()),
                vtu=error_vtu is None, error_vtu=error_vtu,
                contornos=[dict(n=lista[k - 1]["n"], t=lista[k - 1]["t"], c=lista[k - 1]["c"], caras_cad=len(v)) for k, v in sorted(por_grupo.items())],
                t=time.strftime("%Y-%m-%d %H:%M"))
    (carpeta / "malla_tetra.json").write_text(json.dumps(info, ensure_ascii=False))
    gmsh.finalize()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proyecto", required=True)
    ap.add_argument("--tipo", default="2d", choices=["2d", "3d", "cuna", "tetra"])
    ap.add_argument("--k", type=int, default=2, help="cuña: cuántas veces se repite la pieza en una vuelta")
    ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--n-dh", type=float, default=None)
    ap.add_argument("--adaptativa", action="store_true", help="3d: celdas finas en los conductos y gruesas en la pluma (programa/mallador_arbol.py)")
    ap.add_argument("--finos", type=int, help="adaptativa: el lado más chico es h / 2^finos")
    ap.add_argument("--gruesos", type=int, help="adaptativa: el lado más grande, en la pluma, es h·2^gruesos")
    ap.add_argument("--celdas-paso", type=float, help="adaptativa: celdas a través de cada conducto")
    ap.add_argument("--cerrar", type=float, help="adaptativa: cerrar los huecos más angostos que esto (mm); por defecto, 2 celdas de las más finas")
    a = ap.parse_args()
    carpeta = pathlib.Path(a.proyecto)
    estado = json.loads((carpeta / "proyecto.json").read_text())
    t0 = time.time()
    progreso(0.0, "empezando")
    if a.tipo == "3d" and a.adaptativa:
        from programa.mallador_arbol import malla_arbol
        info = malla_arbol(carpeta, estado, a.h, a.finos, a.gruesos, a.celdas_paso, a.cerrar)
    else:
        info = malla_cuna(carpeta, estado, a.h, a.k) if a.tipo == "cuna" else {"2d": malla_2d, "3d": malla_3d, "tetra": malla_tetra}[a.tipo](carpeta, estado, a.h)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"listo en {time.time() - t0:.1f} s")
    progreso(1.0, f"listo en {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
