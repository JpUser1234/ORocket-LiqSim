"""Calentamiento de la pared de la geometría importada (cualquier STEP), con el gas del CFD del proyecto.

    python sim/termico_general.py --proyecto proyectos/X --cfd 2d|3d [--t-encendido-s 7.5] [--h 1.0]
    python sim/termico_general.py --pruebas

------------------------------------------------------------------------------------------------
QUÉ RESUELVE
  Conducción transitoria en 3D dentro del sólido:  ρ·∂e/∂t = ∇·(k(T)·∇T),  con de = c(T)·dT.
  Es la conservación de energía de un trozo de material: lo que se acumula es lo que entra menos lo que sale por conducción
  (Fourier, q = −k·∇T). Se avanza la energía e y no T: así, lo que sale de una celda entra en la vecina exactamente, y el
  balance de energía cierra al error de redondeo aunque c dependa de T.

MALLA: VÓXELES CON MASA Y ÁREA EXACTAS
  Cada cuerpo del STEP se llena con cubos de lado h (cruces de rayos, uno por cuerpo: no hace falta fusionarlos, así que un
  ensamble con roscas no lo detiene). Una escalera de cubos falsea dos cosas, y las dos se corrigen:
  · Masa. Cada cubo se divide en 27 y se cuenta qué fracción φ es sólida. Es celda si φ ≥ ½ y lleva su masa φ·h³; la de los
    cubos menores se la queda la celda vecina más llena. La masa total es la del CAD.
  · Área. Una pared inclinada con normal n enseña a cada dirección un área A·|n·e|, así que contar las caras de cubo enteras da
    de más (hasta √3 veces). La superficie del CAD se reparte en puntos, cada uno con su trocito de área, y cada trocito se
    entrega a las caras de cubo más cercanas en proporción a |n·e|. La suma es el área del CAD: el calor entra por la verdadera.
  La temperatura de la superficie se saca de la de la celda con la distancia real δ de su centro a la pared: el flujo que cruza
  la película de gas es el que cruza ese trozo de metal, h_g·(T_g − T_s) = (k/δ)·(T_s − T_c), y se despeja T_s.

LADO DEL GAS
  Convección: Bartz con magnitudes locales (la deducción está en termico_acoplado.py)
      h_g = 0.026/D^0.2 · (μ^0.2·c_p/Pr^0.6)₀ · G^0.8 · σ(T_s),    q = h_g·(T_aw − T_s)
  G = ρ|V| y la composición salen del gas del CFD a 1.5 celdas de la pared (la primera celda está frenada por la escalera).
  D(s) = √(4A(s)/π) es el diámetro del círculo con la misma sección de gas A(s).
  Radiación: bandas de H2O y CO2 (Leckner, radiacion_gas.py) con el gas medio de cada sección y L_m = 0.9·D.
  El gas llega a régimen en ~1 ms y la pared tarda segundos (δ²/α): se toma el gas del último instante del CFD y se deja fijo
  durante el encendido. Después del apagado, las caras del gas solo pierden calor al aire.

FUSIÓN
  Se avanza la energía e de cada celda, no su temperatura, y T sale de invertir e(T) = ∫c dT + L·f(T). f es la fracción líquida, de 0 en el solidus
  a 1 en el liquidus. En ese tramo el calor que entra se va en fundir y T casi no sube.

LADO DE AFUERA:  q = h_ext·(T_s − T_amb) + ε·σ_SB·(T_s⁴ − T_amb⁴).  Los huecos cerrados entre piezas quedan adiabáticos.

LADO DEL REFRIGERANTE (si hay canales marcados): sim/refrigeracion.py. Cada canal es otro volumen del STEP; el líquido entra por una de sus tapas y
  sale por otra, y su temperatura en cada tramo sale de un balance de energía con la pared de ese instante.

PASO DE TIEMPO
  Explícito. Una celda no puede perder en un paso más calor del que la separa de sus vecinas, o la diferencia cambia de signo y
  crece: Δt ≤ ρ·c·V / Σ(conductancias). Con h = 1 mm son ~25 ms en acero y ~0.5 ms en cobre.

LO QUE NO HACE
  El metal fundido se queda donde está: absorbe su calor latente y se cuenta cuánto hay, pero en el motor el gas se lo llevaría y dejaría metal
  nuevo al descubierto y otra forma. Desde que funde, el resultado es lo menos que puede pasar. No recalcula el gas con la pared caliente: deja pared_T.npz (T al apagar) para que una corrida nueva del CFD la use si se le pide. Dos piezas a menos de un cubo de distancia cuentan como en contacto.
------------------------------------------------------------------------------------------------
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parent
for d in (RAIZ, AQUI, RAIZ / "combustion"):
    sys.path.insert(0, str(d))
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

jax.config.update("jax_enable_x64", True)
import entradas as E  # noqa: E402
from programa.mallador import dentro_de, puntos_superficie  # noqa: E402
from programa.trabajos import progreso  # noqa: E402
import refrigeracion as RF  # noqa: E402

SB, RU = 5.670374419e-8, 8.314462618
LBINS_A_PAS = 17.857967                     # 1 lb/(in·s) en Pa·s
PSI = 6894.757293168
VERSION_MALLA = 3


def _rg_jax():
    """radiacion_gas.py con jax.numpy en lugar de numpy: mismas fórmulas, sin copiarlas, compilables dentro del paso."""
    esp = importlib.util.spec_from_file_location("radiacion_gas_jax", AQUI / "radiacion_gas.py")
    m = importlib.util.module_from_spec(esp)
    esp.loader.exec_module(m)
    m.np = jnp
    return m


# =============================================================================================== malla del sólido
def cuerpos_step(ruta):
    """[(nombre, volumen CAD mm³, triángulos (T,3,3) mm)] de cada cuerpo, sin fusionar. Usa el teselado de OpenCASCADE, que no
    se atasca en las roscas y deja cerrada la superficie de cada cuerpo."""
    import gmsh
    propio = not gmsh.isInitialized()
    if propio:
        gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("solido")
    gmsh.model.occ.importShapes(str(ruta))
    gmsh.model.occ.synchronize()
    for k, v in (("StlLinearDeflection", 0.02), ("StlLinearDeflectionRelative", 0), ("StlAngularDeflection", 0.1)):
        gmsh.option.setNumber("Mesh." + k, v)
    gmsh.model.mesh.importStl()
    out = []
    for i, (_, v) in enumerate(gmsh.model.getEntities(3)):
        P = []
        for _, f in gmsh.model.getBoundary([(3, v)], oriented=False):
            tags, xyz, _ = gmsh.model.mesh.getNodes(2, f, includeBoundary=True)
            pos = dict(zip(tags.tolist(), range(len(tags))))
            xyz = xyz.reshape(-1, 3)
            for ty, nd in zip(*[gmsh.model.mesh.getElements(2, f)[q] for q in (0, 2)]):
                if ty == 2:
                    P.append(xyz[[pos[int(k)] for k in nd]].reshape(-1, 3, 3))
        nombre = gmsh.model.getEntityName(3, v).split("/")[-1].strip()
        if nombre.startswith("Open CASCADE"):                    # el nombre que pone el traductor cuando el STEP no trae uno
            nombre = ""
        out.append((nombre or f"Cuerpo {i + 1}", float(gmsh.model.occ.getMass(3, v)), np.vstack(P)))
    gmsh.model.remove()
    if propio:
        gmsh.finalize()
    if not out:
        raise SystemExit("el STEP no tiene ningún sólido (solo superficies): no hay pared que calentar")
    return out


def vista_triangulos(P, L=3.0):
    """Los mismos triángulos partidos por su lado más largo hasta que ninguno pase de L: el color cambia de vértice a vértice."""
    listo = []
    for _ in range(40):
        lados = np.stack([np.linalg.norm(P[:, (i + 1) % 3] - P[:, i], axis=1) for i in range(3)], axis=1)
        k = lados.argmax(1)
        corto = lados.max(1) <= L
        listo.append(P[corto])
        P, k = P[~corto], k[~corto]
        if not len(P):
            break
        i = np.arange(len(P))
        a, b, c = P[i, k], P[i, (k + 1) % 3], P[i, (k + 2) % 3]
        m = 0.5 * (a + b)
        P = np.vstack([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.vstack(listo + ([P] if len(P) else []))


def voxelizar(cuerpos, h, eje=None, sub=3):
    """Celdas, vecinas y caras expuestas. Longitudes en mm. Ver MALLA en la cabecera."""
    todos = np.vstack([c[2] for c in cuerpos]).reshape(-1, 3)
    lo, hi = todos.min(0) - 1.5 * h, todos.max(0) + 1.5 * h
    if eje is not None and np.abs(eje[1]).max() > 1 - 1e-6:            # el eje cae justo entre dos celdas
        for d in range(3):
            if d != int(np.argmax(np.abs(eje[1]))):
                lo[d] = eje[0][d] - math.ceil((eje[0][d] - lo[d]) / h) * h
    n = np.ceil((hi - lo) / h - 1e-9).astype(int)
    tot = int(np.prod(n))
    while sub > 1 and tot * sub ** 3 > 1.5e8:
        sub -= 1
    if tot > 4e7:
        raise SystemExit(f"{tot / 1e6:.0f} M celdas: demasiadas para esta máquina; sube el lado del vóxel")
    phi = np.zeros(n)
    mejor, cuerpo = np.zeros(n, np.float32), np.full(n, -1, np.int16)
    for i, (_, _, P) in enumerate(cuerpos):
        progreso(0.02 + 0.1 * i / len(cuerpos), f"llenando de vóxeles el cuerpo {i + 1} de {len(cuerpos)}")
        a = np.clip(np.floor((P.reshape(-1, 3).min(0) - lo) / h).astype(int), 0, None)       # solo su caja
        b = np.minimum(np.ceil((P.reshape(-1, 3).max(0) - lo) / h).astype(int), n)
        m = b - a
        f = dentro_de(P, lo + a * h, h / sub, m * sub).reshape(m[0], sub, m[1], sub, m[2], sub).mean((1, 3, 5))
        c = tuple(slice(*q) for q in zip(a, b))
        gana = f > mejor[c]
        cuerpo[c] = np.where(gana, i, cuerpo[c])
        mejor[c] = np.maximum(mejor[c], f)
        phi[c] += f
    phi = np.minimum(phi, 1.0)
    act = phi >= 0.5
    if not act.any():
        raise SystemExit("el sólido no llena ningún vóxel: usa un lado más chico")
    # masa de los cubos menores: a la celda vecina más llena (26 vecinas)
    masa = np.where(act, phi, 0.0)
    ij = np.argwhere(~act & (phi > 0))
    val, dest = np.full(len(ij), -1.0), np.zeros((len(ij), 3), int)
    for q in np.argwhere(np.ones((3, 3, 3))) - 1:
        v = ij + q
        ok = ((v >= 0) & (v < n)).all(1)
        vc = np.clip(v, 0, n - 1)
        # a igual llenado gana la vecina por cara, luego por arista, luego por esquina
        g = np.where(ok & act[tuple(vc.T)], phi[tuple(vc.T)] - 1e-3 * np.abs(q).sum(), -1.0)
        mejor_ = g > val
        val, dest = np.where(mejor_, g, val), np.where(mejor_[:, None], vc, dest)
    ok = val > 0
    np.add.at(masa, tuple(dest[ok].T), phi[tuple(ij[ok].T)])
    perdida = float(phi[tuple(ij[~ok].T)].sum()) * h ** 3

    ijk = np.argwhere(act)
    N = len(ijk)
    idx = np.full(n + 2, -1, np.int64)
    idx[1:-1, 1:-1, 1:-1][act] = np.arange(N)
    # vacío unido al exterior de la caja (lo demás son huecos cerrados)
    lab, _ = ndimage.label(np.pad(~act, 1, constant_values=True))
    fuera = lab == lab[0, 0, 0]
    X = lo + (ijk + 0.5) * h
    pts, de, nor, a_tri = [], [], [], []
    base = 0
    for _, _, P in cuerpos:
        p, q, nv, at = puntos_superficie(P, h)
        pts.append(p); de.append(q + base); nor.append(nv); a_tri.append(at)
        base += len(P)
    pts, de, nor, a_tri = np.vstack(pts), np.concatenate(de), np.vstack(nor), np.concatenate(a_tri)
    arbol = cKDTree(pts)
    vec = np.zeros((6, N), np.int64)
    C, Dir, Nor, Del, Lib = [], [], [], [], []
    for d in range(3):
        for s in (-1, 1):
            q = ijk + 1
            q = q + np.eye(3, dtype=int)[d] * s
            v = idx[tuple(q.T)]
            k = 2 * d + (s > 0)
            vec[k] = v
            c = np.flatnonzero(v < 0)
            x = X[c].copy()
            x[:, d] += 0.5 * h * s
            # el punto de la superficie más cercano cuya normal mire hacia donde mira la cara: junto a un canto, el más cercano a
            # secas puede ser el de la otra superficie
            du, iu = arbol.query(x, k=12, workers=-1)
            bien = np.abs(nor[de[iu]][:, :, d]) > 0.4
            it = iu[np.arange(len(c)), np.where(bien.any(1), bien.argmax(1), 0)]
            nn = nor[de[it]].copy()
            nn *= np.where(nn[:, d] * s < 0, -1.0, 1.0)[:, None]          # hacia afuera del metal
            C.append(c); Dir.append(np.full(len(c), k)); Nor.append(nn)
            Del.append(np.clip(((pts[it] - X[c]) * nn).sum(1), 0.25 * h, 1.5 * h))
            Lib.append(fuera[tuple(q[c].T)])
    c, k = np.concatenate(C), np.concatenate(Dir)
    e = np.zeros((len(c), 3)); e[np.arange(len(c)), k // 2] = np.where(k % 2, 1.0, -1.0)
    # área: cada punto entrega la suya a las caras cercanas que miran como él. Los puntos con metal a los dos lados son juntas
    # entre piezas: por ahí no entra calor de fuera
    xf = X[c] + 0.5 * h * e
    ar = a_tri[de] / np.bincount(de, minlength=len(a_tri))[de]
    np_ = nor[de]
    celda = lambda q: act[tuple(np.clip(np.floor((q - lo) / h).astype(int), 0, n - 1).T)]
    junta = celda(pts + 0.75 * h * np_) & celda(pts - 0.75 * h * np_)
    pe, ae, ne = pts[~junta], ar[~junta], np_[~junta]
    fa = np.zeros(len(c))
    if len(pe):
        df, jf = cKDTree(xf).query(pe, k=min(8, len(c)), workers=-1)
        df, jf = df.reshape(len(pe), -1), jf.reshape(len(pe), -1)
        w = np.maximum(np.abs((ne[:, None] * e[jf]).sum(-1)) - 0.2, 0.0) * np.exp(-(df / h) ** 2) * (df < 2.5 * h)
        W = w.sum(1)
        np.add.at(fa, jf.ravel(), (ae[:, None] * w / np.maximum(W, 1e-300)[:, None] * (W > 0)[:, None]).ravel())
    area_exp = float(ae.sum())
    return dict(lo=lo, h=h, n=n, ijk=ijk.astype(np.int32), cuerpo=cuerpo[act].astype(np.int16), masa=masa[act], vec=vec.astype(np.int32),
                f_c=c.astype(np.int32), f_e=e.astype(np.float32), f_n=np.concatenate(Nor).astype(np.float32), f_a=fa,
                f_d=np.concatenate(Del), f_libre=np.concatenate(Lib), sub=sub, perdida=perdida, area_cad=float(a_tri.sum()), area_exp=area_exp)


def malla_solido(carpeta, h, eje):
    """La malla guardada si sigue siendo la de este STEP y este h; si no, una nueva."""
    step = carpeta / "modelo.step"
    clave = hashlib.md5(step.read_bytes() + f"{h:.5f}|{VERSION_MALLA}".encode()).hexdigest()[:16]
    f = carpeta / "malla_solido.npz"
    if f.exists():
        D = np.load(f)
        if str(D["clave"]) == clave:
            return {k: D[k] for k in D.files}, json.loads(str(D["cuerpos"]))
    progreso(0.01, "leyendo los cuerpos del STEP")
    B = cuerpos_step(step)
    M = voxelizar(B, h, eje)
    info = []
    for i, (n, v, P) in enumerate(B):
        q = P.reshape(-1, 3)
        info.append(dict(n=n, vol_cad=round(v, 1), vol=round(float(M["masa"][M["cuerpo"] == i].sum()) * h ** 3, 1), celdas=int((M["cuerpo"] == i).sum()),
                         caja=[round(float(x), 2) for x in (*q.min(0), *q.max(0))]))
    tri = [vista_triangulos(P, max(2.5 * h, 2.0)) for _, _, P in B]
    V = np.vstack(tri).reshape(-1, 3).astype(np.float32)
    _, i0, inv = np.unique(np.round(V, 3), axis=0, return_index=True, return_inverse=True)
    M.update(v_pos=V[i0], v_idx=inv.reshape(-1, 3).astype(np.int32), v_cuerpo=np.repeat(np.arange(len(B)), [len(t) for t in tri]).astype(np.int16))
    np.savez_compressed(f, clave=clave, cuerpos=json.dumps(info, ensure_ascii=False), **M)
    return M, info


# =============================================================================================== el gas del CFD
SAL_CFD = {2: "cfd", 3: "cfd3d", "cuna": "cfdcuna"}
MALLA_CFD = {2: "malla_2d.npz", 3: "malla_3d.npz", "cuna": "malla_cuna.npz"}
NOM_CFD = {2: "CFD 2D", 3: "CFD 3D", "cuna": "CFD de la cuña"}


def gas_cfd(carpeta, dim):
    """Celdas de gas del motor (sin la pluma) con su estado en el último instante guardado. SI; posiciones en m."""
    import cfd_general as G2
    sal = carpeta / SAL_CFD[dim]
    if not (sal / "estado_final.npz").exists():
        raise SystemExit(f"no hay una corrida guardada del {NOM_CFD[dim]}: ejecuta el CFD antes que el térmico")
    J = json.loads((sal / "serie.json").read_text())
    I = J["info"]
    if I.get("plano"):
        raise SystemExit("la Corrida 2D es un corte plano: sus velocidades y presiones no son las del motor redondo, así que no sirve para calcular el calor "
                         "en la pared. Usa la Corrida 3D o la cuña, o corre el 2D axisimétrico")
    malla, sec = G2.origen(carpeta, sal, MALLA_CFD[dim])
    gas = G2.modelo_gas(I["of"], I["p_ini_psi"] * PSI, E.OPERACION["T_inyeccion_K"], I.get("reaccion"), I.get("liquidos"))
    D = np.load(sal / "estado_final.npz")
    U = D["U"].astype(float)
    if dim == 3 and "arbol" in np.load(malla):                   # malla adaptativa: cada celda con su lado
        import cfd_general_3d as G3
        M3 = G3.cargar(carpeta, I["of"], malla)
        if U.shape[1] != M3["N"] or not np.array_equal(D["nivel"], M3["nivel"]):
            raise SystemExit("la malla 3D cambió después de la corrida: vuelve a correr el CFD antes del térmico")
        pl = G3.mascara_pluma(M3, sec)
        x, vol, hg = M3["x"], M3["V"], M3["hc"]
        rho, mom, Et, rY = U[0], U[1:4], U[4], U[5:8]
        sel = np.ones(M3["N"], bool) if pl is None else ~pl
        hg = hg[sel]
    elif dim == 3:
        import cfd_general_3d as G3
        m = np.load(malla)
        n = tuple(int(x) for x in m["n"])
        fl = np.unpackbits(m["fluido"], count=int(np.prod(n))).reshape(n).astype(bool)
        ijk = np.argwhere(fl)
        hg = float(m["h"]) * 1e-3
        if U.shape[1] != len(ijk) or abs(hg - float(D["h"])) > 1e-12:
            raise SystemExit("la malla 3D cambió después de la corrida: vuelve a correr el CFD antes del térmico")
        M3 = dict(lo=m["lo"] * 1e-3, ijk=ijk, h=hg)
        pl = G3.mascara_pluma(M3, sec)
        x = M3["lo"] + (ijk + 0.5) * hg
        vol = np.full(len(ijk), hg ** 3)
        rho, mom, Et, rY = U[0], U[1:4], U[4], U[5:8]
        sel = np.ones(len(ijk), bool) if pl is None else ~pl
    elif dim == "cuna":                                          # se arma la vuelta completa: la cuña, girada k veces
        import cfd_general_3d as G3
        M3 = G3.cargar_cuna(carpeta, I["of"], malla)
        C, hg, n = M3["cil"], M3["h"], M3["N"]
        if U.shape[1] != n or int(D["k"]) != C["k"] or abs(hg - float(D["h"])) > 1e-12:
            raise SystemExit("la malla de la cuña cambió después de la corrida: vuelve a correr el CFD antes del térmico")
        pl = G3.mascara_pluma(M3, sec)
        s, th = C["s0"] + (M3["ijk"][:, 0] + 0.5) * hg, C["th"] + C["ang"] * np.arange(C["k"])[:, None]
        x = C["o"] + np.stack([np.broadcast_to(s, th.shape), C["r"] * np.cos(th), C["r"] * np.sin(th)], -1).reshape(-1, 3) @ C["base"]
        vez = lambda q: np.tile(q, C["k"])
        vol, U = vez(C["V"]), np.tile(U, (1, C["k"]))
        rho, mom, Et, rY = U[0], U[1:4], U[4], U[5:8]            # de la velocidad solo se usa la magnitud: da igual en qué ejes esté
        sel = np.ones(len(x), bool) if pl is None else vez(~pl)
    else:
        m = np.load(malla)
        fl = m["fluido"].astype(bool)
        hg, s0 = float(m["h"]) * 1e-3, float(m["s0"]) * 1e-3
        if U.shape[1:] != fl.shape:
            raise SystemExit("la malla 2D cambió después de la corrida: vuelve a correr el CFD antes del térmico")
        pl = G2.mascara_pluma(dict(s0=s0, nx=fl.shape[0], h=hg, fl=fl), sec)
        q = fl if pl is None else fl & ~pl
        i, j = np.nonzero(q)
        x = np.stack([s0 + (i + 0.5) * hg, (j + 0.5) * hg], 1)            # (s, r)
        vol = 2 * np.pi * x[:, 1] * hg * hg
        U = U[:, i, j]
        rho, mom, Et, rY = U[0], np.stack([U[1], U[2], U[7]]), U[3], U[4:7]
        sel = np.ones(len(i), bool)
    # lo mismo que hace prim() en los solvers: de lo conservado a presión y temperatura
    x, vol, rho, mom, Et, rY = x[sel], vol[sel], rho[sel], mom[:, sel], Et[sel], rY[:, sel]
    V2 = (mom ** 2).sum(0) / rho ** 2
    Yo, Yf, Ya = np.clip(rY / rho, 0, 1)
    Yp = np.clip(1 - Yo - Yf - Ya, 0, 1)
    cp = Yo * gas["cp"][0] + Yf * gas["cp"][1] + Ya * gas["cp"][2] + Yp * gas["cp"][3]
    R = Yo * gas["R"][0] + Yf * gas["R"][1] + Ya * gas["R"][2] + Yp * gas["R"][3]
    gam = cp / (cp - R)
    p = (gam - 1) * (Et - 0.5 * rho * V2 - rho * (Yo + Yf) * gas["q"])
    T = p / (rho * R)
    C = gas["composicion"]
    return dict(dim=dim, x=x, vol=vol, h=hg, rho=rho, V2=V2, p=p, T=T, cp=cp, R=R, Yp=Yp, Xp=Yp * gas["R"][3] / R,
                xH=float(C.get("H2O", 0.0)), xC=float(C.get("CO2", 0.0)), info=I, serie=J["serie"])


def a_la_vista(M, P, Q, tope=0.6):
    """¿Se ve el punto Q desde P (m)? El tramo que los une no puede cruzar más de `tope` vóxeles de metal: rozar la esquina de un escalón sí se vale,
    atravesar una pared no. Sin esto, la cara de afuera de una camisa de refrigeración contaría como mojada por el gas del otro lado de la pared."""
    h = float(M["h"]) * 1e-3
    ijk = np.asarray(M["ijk"])
    n = ijk.max(0) + 3
    metal = np.zeros(n, bool); metal[tuple((ijk + 1).T)] = True               # una capa vacía alrededor
    lo = np.asarray(M["lo"]) * 1e-3 - h
    d = np.linalg.norm(Q - P, axis=1)
    k = max(2, int(np.ceil((d.max() if len(d) else 0) / (0.2 * h))))
    dentro = np.zeros(len(P))
    for t in (np.arange(k) + 0.5) / k:
        i = np.clip(((P + t * (Q - P) - lo) / h).astype(int), 0, n - 1)
        dentro += metal[tuple(i.T)]
    return dentro / k * d <= tope * h


def borde_gas(M, G, eje, C_Lm):
    """Qué caras del sólido tocan el gas del motor y con qué lo tocan (T_aw, h con σ = 1, y lo que radia su sección)."""
    h = float(M["h"]) * 1e-3
    xc = (M["lo"] + (M["ijk"][M["f_c"]] + 0.5) * M["h"]) * 1e-3
    x = xc + 0.5 * h * M["f_e"]
    nn = M["f_n"].astype(float)
    arbol = cKDTree(G["x"])
    hc = np.broadcast_to(G["h"], len(G["x"]))                                 # lado de cada celda de gas (todas iguales, o no)
    hg = G["h"] if np.ndim(G["h"]) == 0 or G["dim"] == 2 else hc[arbol.query(x, workers=-1)[1]]
    # un poco dentro del gas: la primera celda junto a una pared inclinada está frenada por la escalera
    xm = xc + (M["f_d"] * 1e-3 + 1.5 * hg)[:, None] * nn
    h_mx = float(hc.max())
    if eje is not None:
        o, a = eje[0] * 1e-3, eje[1]
        sr = lambda P: ((P - o) @ a, np.linalg.norm((P - o) - ((P - o) @ a)[:, None] * a, axis=1))
    if G["dim"] == 2:
        if eje is None:
            raise SystemExit("el CFD 2D necesita un eje y este modelo no tiene: usa la Corrida 3D")
        s, r = sr(x)
        Q, Qm = np.stack([s, r], 1), np.stack(sr(xm), 1)
        ur = (x - o - s[:, None] * a) / np.maximum(r, 1e-9)[:, None]
        dirc = np.stack([M["f_e"] @ a, (M["f_e"] * ur).sum(1)], 1)
        sg = G["x"][:, 0]
    else:
        Q, Qm, dirc = x, xm, M["f_e"].astype(float)
        s = sr(x)[0] if eje is not None else np.zeros(len(x))
        sg = sr(G["x"])[0] if eje is not None else np.zeros(len(G["x"]))
    K = 12
    dist, ic = arbol.query(Q, k=K, workers=-1, distance_upper_bound=1.3 * h + 1.3 * h_mx)
    hay = np.isfinite(dist)
    ic = np.where(hay, ic, 0)
    if np.ndim(G["h"]):
        hay &= dist <= 1.3 * h + 1.3 * hc[ic]
    ok = hay & (((G["x"][ic] - Q[:, None]) * dirc[:, None]).sum(-1) > 0)      # del lado de la cara que no es metal
    q, j = np.nonzero(ok)
    xg = G["x"][ic[q, j]]
    if G["dim"] == 2:                                                         # la celda (s, r), en el mismo ángulo que la cara
        xg = o + xg[:, :1] * a + xg[:, 1:] * ur[q]
    ok[q, j] = a_la_vista(M, xc[q] + 0.75 * h * M["f_e"][q], xg)
    moja = ok.any(1)
    f = np.flatnonzero(moja)
    # estado del gas: las 4 celdas más cercanas al punto de medida
    _, im = arbol.query(Qm[f], k=4, workers=-1)
    m = lambda q: q[im].mean(1)
    Gm, T, V2, cp, R, p = m(G["rho"] * np.sqrt(G["V2"])), m(G["T"]), m(G["V2"]), m(G["cp"]), m(G["R"]), m(G["p"])
    # sección a lo largo del eje: área, y el gas medio que radia
    if eje is not None:
        ds = max(2 * h_mx, 1e-3)
        nb = max(1, int(np.ceil((sg.max() - sg.min()) / ds)))
        ds = (sg.max() - sg.min() + h_mx) / nb
        b = np.clip(((sg - sg.min() + 0.5 * h_mx) / ds).astype(int), 0, nb - 1)
        sm = sg.min() - 0.5 * h_mx + (np.arange(nb) + 0.5) * ds
    else:
        nb, b, sm = 1, np.zeros(len(sg), int), np.zeros(1)
    S = lambda w: np.bincount(b, weights=w, minlength=nb)
    V = np.maximum(S(G["vol"]), 1e-30)
    if eje is not None:
        D = np.sqrt(4 * V / ds / np.pi)
        L = C_Lm * D
    else:                                                                     # sin eje: L_m = 3.6·V/A de todo el gas
        A = float(M["f_a"][f].sum()) * 1e-6
        D = np.array([4 * V[0] / A]); L = np.array([3.6 * V[0] / A])
    pH, pC = G["p"] * G["Xp"] * G["xH"], G["p"] * G["Xp"] * G["xC"]
    we = (pH + pC) * G["vol"]
    Trad = np.where(S(we) > 0, (S(we * G["T"] ** 4) / np.maximum(S(we), 1e-30)) ** 0.25, S(G["T"] * G["vol"]) / V)
    en = lambda q: np.interp(s[f], sm, q)
    D, L, Trad, pH, pC, Ps = en(D), en(L), en(Trad), en(S(pH * G["vol"]) / V), en(S(pC * G["vol"]) / V), en(S(G["p"] * G["vol"]) / V)
    gam = cp / (cp - R)
    Mach = np.sqrt(V2 / (gam * R * T))
    T0 = T + V2 / (2 * cp)
    Pr = 4 * gam / (9 * gam - 5)
    Taw = T + Pr ** (1 / 3) * V2 / (2 * cp)
    mu = 46.6e-10 * LBINS_A_PAS * np.sqrt(RU / R * 1e3) * (1.8 * T0) ** 0.6
    h0 = 0.026 / D ** 0.2 * mu ** 0.2 * cp / Pr ** 0.6 * Gm ** 0.8
    return dict(f=f, s=s[f], h0=h0, Taw=Taw, T0=T0, M=Mach, gam=gam, Trad=Trad, pH=pH / 1e5, pC=pC / 1e5, P=Ps / 1e5, L=L * 100, D=D, G=Gm, p=p)


def sigma_bartz(Tw, T0, M, gam, np=np):
    f = 1 + 0.5 * (gam - 1) * M * M
    return (0.5 * Tw / T0 * f + 0.5) ** -0.68 * f ** -0.12


# =============================================================================================== conducción
def fundido(T, m):
    """Fracción líquida: sube en línea recta del solidus al liquidus."""
    if not m.get("L_fusion"):
        return np.zeros_like(np.asarray(T, float))
    return np.clip((T - m["T_solidus"]) / (m["T_liquidus"] - m["T_solidus"]), 0.0, 1.0)


def tablas(mats, n=2401, T_lo=200.0, T_hi=5000.0):
    """k(T) y e(T) = ∫c dT + L·f(T), con el calor latente L repartido entre solidus y liquidus, en una rejilla uniforme, y T(e) en otra, para cada material."""
    T = np.linspace(T_lo, T_hi, n)
    k = np.stack([np.interp(T, m["T_tabla"], m["k_tabla"]) for m in mats])
    c = np.stack([np.interp(T, m["T_tabla"], m["cp_tabla"]) for m in mats])
    e = np.concatenate([np.zeros((len(mats), 1)), np.cumsum(0.5 * (c[:, 1:] + c[:, :-1]) * np.diff(T), axis=1)], axis=1)
    e += np.stack([m.get("L_fusion", 0.0) * fundido(T, m) for m in mats])
    ue = np.stack([np.linspace(0, x[-1], n) for x in e])
    Te = np.stack([np.interp(u, x, T) for u, x in zip(ue, e)])
    return dict(T0=T_lo, dT=T[1] - T[0], de=ue[:, 1], k=k, e=e, Te=Te, c=c, n=n)


def construir(M, mats, mat_de, h_contacto=None):
    """Conductancias y avance. M: malla (mm); mat_de: material (índice) de cada celda."""
    h = float(M["h"]) * 1e-3
    N = len(M["masa"])
    tb = tablas(mats)
    kt, Te, eT = jnp.asarray(tb["k"]), jnp.asarray(tb["Te"]), jnp.asarray(tb["e"])
    de, T0, dT, nt = jnp.asarray(tb["de"]), tb["T0"], tb["dT"], tb["n"]
    im = jnp.asarray(mat_de, jnp.int32)
    m = np.asarray(M["masa"]) * h ** 3 * np.array([x["rho"] for x in mats])[mat_de]       # kg por celda
    mj = jnp.asarray(m)
    vec = np.asarray(M["vec"])
    hay = vec >= 0
    vj, hj = jnp.asarray(np.where(hay, vec, 0)), jnp.asarray(hay.astype(float))
    otro = hay & (M["cuerpo"][np.where(hay, vec, 0)] != M["cuerpo"][None])
    Rc = jnp.asarray(np.where(otro, 0.0 if not h_contacto else 1.0 / h_contacto, 0.0))     # m²K/W entre cuerpos distintos
    con_rc = bool(h_contacto and otro.any())

    def lee(tab, u):
        i = jnp.clip(u.astype(jnp.int32), 0, nt - 2)
        f = u - i
        return tab[im, i] * (1 - f) + tab[im, i + 1] * f

    T_de = lambda e: lee(Te, e / de[im])
    k_de = lambda T: lee(kt, (T - T0) / dT)
    e_de = lambda T: lee(eT, (T - T0) / dT)
    fc = jnp.asarray(M["f_c"], jnp.int32)
    A, dl = jnp.asarray(M["f_a"] * 1e-6), jnp.asarray(M["f_d"] * 1e-3)

    def conduce(T, k):
        kv = k[vj]
        # dos medias celdas en serie (y el contacto, si son piezas distintas): R = (h/2k₁ + h/2k₂ + R_c)/h²
        g = h * 2 * k * kv / (k + kv) if not con_rc else h * h / (0.5 * h / k + 0.5 * h / kv + Rc)
        return (hj * g * (T[vj] - T)).sum(0)

    # cota del paso: Σ de conductancias máximas de la celda / (m·c mínimo)
    kM, cm = tb["k"].max(1)[mat_de], tb["c"].min(1)[mat_de]
    Gi = (hay * h * kM[None]).sum(0)

    def dt_max(h_lim):
        """h_lim: cota de la película en cada cara. Por la superficie pasa como mucho A/(1/h_lim + δ/k)."""
        U = M["f_a"] * 1e-6 / (1 / np.maximum(h_lim, 1e-9) + M["f_d"] * 1e-3 / kM[M["f_c"]])
        return 0.9 * float((m * cm / (Gi + np.bincount(M["f_c"], weights=U, minlength=N))).min())

    return dict(N=N, h=h, m=mj, conduce=conduce, T_de=T_de, k_de=k_de, e_de=e_de, fc=fc, A=A, dl=dl, dt_max=dt_max, tb=tb)


def paso_max(S, M, bg, o, rf=()):
    """σ de Bartz no pasa de 1.6 (T_s → 0) y la radiación linealizada de 4·σ_SB·T³ con la T más alta que interviene."""
    T = 3000.0
    hl = np.full(len(M["f_c"]), o["h_ext"] + 4 * o["eps_ext"] * SB * T ** 3)
    if bg is not None:
        hl[bg["f"]] = np.maximum(hl[bg["f"]], 1.6 * o["f_h"] * bg["h0"] + (0 if o["radiacion"] == "ninguna" else 4 * SB * T ** 3))
    for R in rf:                                                 # película del líquido: la mayor con la pared fría, tibia y caliente
        hl[R.f] = 1.3 * np.max([np.asarray(R.estado(jnp.full(len(R.f), T_))[0][0]) for T_ in (o["T_ini"], 600.0, 1200.0)], 0)
    return min(S["dt_max"](hl), o["dt_tope"])


def simular(S, M, bg, o, al_cuadro, rf=()):
    """Encendido y apagado. bg: caras con gas (borde_gas) o None. rf: canales de refrigeración (refrigeracion.Circuito).
    Llama a al_cuadro(t, T, Ts, Q) en cada cuadro."""
    rg = _rg_jax()
    N, fc, A, dl = S["N"], S["fc"], S["A"], S["dl"]
    nf = len(M["f_c"])
    lado = np.where(M["f_libre"], 1, 0)                          # 0 hueco cerrado · 1 exterior · 2 gas
    j_ = lambda k, d=0.0: jnp.asarray(_poner(nf, bg, k, d))
    if bg is not None:
        lado[bg["f"]] = 2
        h0, Taw, Tst, Ma, ga = j_("h0") * o["f_h"], j_("Taw", 300.0), j_("T0", 300.0), j_("M"), j_("gam", 1.3)
        Tr, pH, pC, P, L = j_("Trad", 300.0), j_("pH"), j_("pC"), j_("P", 1.0), j_("L", 1.0)
        eg = rg.eps_gas(Tr, pH, pC, P, L)[0]
    for R in rf:
        lado[R.f] = 3                                            # 3 líquido refrigerante
    moja = jnp.asarray(lado == 3)
    en_gas, libre = jnp.asarray(lado == 2), jnp.asarray((lado == 1) | (lado == 2))
    Tamb, hx, ex = o["T_amb"], o["h_ext"], o["eps_ext"]
    rad = o["radiacion"]

    def paso(c, _, dt, encendido):
        e, Ts, Qc, Qr, Qx, Ql = c
        T = S["T_de"](e)
        k = S["k_de"](T)
        q = S["conduce"](T, k)
        Tf, kf = T[fc], k[fc]
        # exterior (y caras del gas ya apagadas): convección + radiación linealizada, σ(Ts⁴ − Ta⁴) = σ(Ts² + Ta²)(Ts + Ta)·(Ts − Ta)
        hx_ = jnp.where(libre, hx + ex * SB * (Ts ** 2 + Tamb ** 2) * (Ts + Tamb), 0.0)
        hc = hr = jnp.zeros(nf)
        Tc = Tq = jnp.full(nf, Tamb)
        if encendido and bg is not None:
            hx_ = jnp.where(en_gas, 0.0, hx_)
            hc, Tc = h0 * sigma_bartz(Ts, Tst, Ma, ga, jnp), Taw
            if rad == "leckner":
                hr, Tq = rg.robin(Tr, eg, Ts, rg.alfa_gas(Tr, Ts, pH, pC, P, L), o["eps_pared"])
            elif rad == "gris":
                hr, Tq = o["eps_gris"] * SB * (Tr ** 2 + Ts ** 2) * (Tr + Ts), Tr
            hc, hr = jnp.where(en_gas, hc, 0.0), jnp.where(en_gas, hr, 0.0)
        # líquido refrigerante: su temperatura sale del balance a lo largo del canal con la pared de este instante. El líquido cruza el
        # canal en centésimas de segundo y el metal cambia en décimas: para el metal, el canal siempre está en régimen
        hk = jnp.zeros(nf) if rf else 0.0
        Tk = jnp.full(nf, Tamb) if rf else 0.0
        if encendido or o.get("sigue_apagado"):
            for R in rf:
                a, b, _ = R.marcha(Ts[R.f])
                hk, Tk = hk.at[R.f].set(a), Tk.at[R.f].set(b)
        # T de la superficie: Σ h_i (T_i − Ts) = (k/δ)(Ts − Tc)
        g = kf / dl
        Tn = (hc * Tc + hr * Tq + hx_ * Tamb + hk * Tk + g * Tf) / (hc + hr + hx_ + hk + g)
        qc, qr, qx, ql = A * hc * (Tc - Tn), A * hr * (Tq - Tn), A * hx_ * (Tamb - Tn), A * hk * (Tk - Tn)
        q = q.at[fc].add(qc + qr + qx + ql)
        return (e + dt * q / S["m"], Tn, Qc + dt * qc.sum(), Qr + dt * qr.sum(), Qx + dt * qx.sum(), Ql + dt * (ql.sum() if rf else 0.0)), None

    from functools import partial
    corre = jax.jit(lambda c, dt, n, enc: jax.lax.fori_loop(0, n, lambda _, x: paso(x, None, dt, enc)[0], c), static_argnums=3)
    flujos = jax.jit(partial(_flujos, S, bg, o, rg, sigma_bartz, en_gas, (h0, Taw, Tst, Ma, ga, Tr, pH, pC, P, L, eg) if bg is not None else None))
    Ti = jnp.full(N, float(o["T_ini"]))
    e = S["e_de"](Ti)
    E0 = float((S["m"] * e).sum())
    c = (e, Ti[fc], 0.0, 0.0, 0.0, 0.0)
    ton, tt = o["t_encendido"], max(o["t_total"], o["t_encendido"])
    # más cuadros al principio, que es cuando cambia rápido; siempre uno justo en el apagado
    nc = max(4, int(o["n_cuadros"]))
    ts = np.unique(np.round(np.concatenate([[0.0], ton * (np.arange(1, nc // 2 + 1) / (nc // 2)) ** 1.6, np.linspace(ton, tt, nc - nc // 2 + 1)]), 6))
    al_cuadro(0.0, Ti, c[1], c, E0, None)
    pasos, dt_lim = 0, paso_max(S, M, bg, o, rf)
    for a, b in zip(ts[:-1], ts[1:]):
        n = max(1, int(np.ceil((b - a) / dt_lim)))
        enc = b <= ton + 1e-9
        c = corre(c, (b - a) / n, n, enc)
        pasos += n
        if not bool(jnp.isfinite(c[0]).all()):
            raise SystemExit(f"la temperatura dejó de ser finita cerca de t = {b:.3f} s")
        al_cuadro(float(b), S["T_de"](c[0]), c[1], c, E0, flujos(c[1]) if enc else None)
    return dict(pasos=pasos, dt=float((ts[1:] - ts[:-1]).max()))


def _poner(nf, bg, k, d):
    a = np.full(nf, float(d))
    a[bg["f"]] = bg[k]
    return a


def _flujos(S, bg, o, rg, sb, en_gas, X, Ts):
    """q de convección y de radiación en cada cara del gas (W/m²), para dibujar y para los máximos."""
    if bg is None:
        z = jnp.zeros_like(Ts)
        return z, z
    h0, Taw, Tst, Ma, ga, Tr, pH, pC, P, L, eg = X
    qc = h0 * sb(Ts, Tst, Ma, ga, jnp) * (Taw - Ts)
    if o["radiacion"] == "leckner":
        hr, Tq = rg.robin(Tr, eg, Ts, rg.alfa_gas(Tr, Ts, pH, pC, P, L), o["eps_pared"])
        qr = hr * (Tq - Ts)
    elif o["radiacion"] == "gris":
        qr = o["eps_gris"] * SB * (Tr ** 4 - Ts ** 4)
    else:
        qr = jnp.zeros_like(Ts)
    return jnp.where(en_gas, qc, 0.0), jnp.where(en_gas, qr, 0.0)


# =============================================================================================== corrida de un proyecto
def eje_de(carpeta):
    f = carpeta / "gas_seccion.json"
    J = json.loads(f.read_text()) if f.exists() else {}
    e = J.get("eje")
    return (np.array(e["o"], float), np.array(e["a"], float)) if e else None


def area_pared_gas(carpeta, M):
    """Área del CAD que toca el gas del motor (sin tapas ni recinto), y cuánta está en rendijas más finas que un vóxel, donde
    las dos paredes quedan pegadas en la malla. mm². La diferencia es la referencia de las caras mojadas."""
    f, g = carpeta / "gas_superficie.npz", carpeta / "gas_seccion.json"
    if not f.exists():
        return None, None
    D = np.load(f)
    nom = [str(n) for n in D["nombres"]]
    P = D["xyz"][D["tri"]]
    a = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    ok = np.array([not n.startswith(("tapa:", "rec")) for n in nom])[D["cara"]]
    J = json.loads(g.read_text()) if g.exists() else {}
    rec = J.get("recinto") or {}
    t = next((t for t in J.get("tapas", []) if t["id"] == rec.get("desde")), None)
    if rec.get("on") and t:
        o, n = np.array(t["centro"]), np.array(t["normal"])
        lado = float((np.array(J["semilla"]) - o) @ n)
        ok &= ((P.mean(1) - o) @ n) * lado > 0
    pts, de, nor, at = puntos_superficie(P[ok], float(M["h"]))
    act = np.zeros(M["n"], bool); act[tuple(M["ijk"].T)] = True
    celda = lambda q: act[tuple(np.clip(np.floor((q - M["lo"]) / M["h"]).astype(int), 0, M["n"] - 1).T)]
    ar = at[de] / np.bincount(de, minlength=len(at))[de]
    fina = celda(pts + 0.75 * M["h"] * nor[de]) & celda(pts - 0.75 * M["h"] * nor[de])
    return float(a[ok].sum()), float(ar[fina].sum())


def canales(carpeta, lista, M, bg, G, avisos):
    """Los canales de refrigeración del proyecto, listos para simular(). lista: ver programa/servidor.py (accion_termico)."""
    out = []
    libres = np.ones(len(M["f_c"]), bool); libres[bg["f"]] = False
    for v in lista:
        D = np.load(carpeta / f"vol_{v['id']}.npz")
        nom = [str(x) for x in D["nombres"]]
        es_tapa = np.array([x.startswith("tapa:") for x in nom])[D["cara"]]
        C = RF.canal(D["xyz"][D["tri"]], es_tapa, v["entrada"], v["salida"], vol=float(v["volumen"]) if v.get("volumen") else None)
        md = v.get("mdot")
        if md is None:
            y = G["serie"]["mdot"].get(v.get("de"))
            if not y or y[-1] <= 0:
                raise SystemExit(f"«{v['n']}»: en la corrida del CFD no entra nada por «{v.get('de')}»; escribe el caudal a mano")
            md = y[-1]
        F = RF.Fluido(v["liquido"])
        f, est, vel = RF.caras_mojadas(M, C, libres)
        if not len(f):
            raise SystemExit(f"«{v['n']}»: ninguna cara de la malla del metal da a ese canal (vóxel de {M['h']} mm, canal de {C['Dh'].min():.2g} mm de diámetro hidráulico): baja el lado del vóxel")
        libres[f] = False
        R = RF.Circuito(C, F, md, float(v["T_ent"]), float(v["p_ent_psi"]) * PSI, f, est, vel, M["f_a"][f] * 1e-6, float(v["rug_um"]))
        R.id, R.n, R.tipo = v["id"], v["n"], v.get("tipo", "refrigerante")
        A = float(M["f_a"][f].sum())
        print(f"{R.n}: {F.nombre} · {md:.4g} kg/s · recorrido {C['L']:.0f} mm · sección {C['A'].min():.1f} a {C['A'].max():.1f} mm² · D_h {C['Dh'].min():.2f} a {C['Dh'].max():.2f} mm · "
              f"{len(f):,} caras, {A:,.0f} mm² ({C['S']:,.0f} en el CAD)", flush=True)
        if abs(A / C["S"] - 1) > 0.1:
            avisos.append(f"«{R.n}»: el metal ve {A:,.0f} mm² de canal y el CAD tiene {C['S']:,.0f} ({100 * (A / C['S'] - 1):+.0f} %): con vóxeles de {M['h']} mm se pierde parte del canal; usa un lado más chico.")
        if C["quieto"] > 0.15 * C["S"]:
            avisos.append(f"«{R.n}»: {100 * C['quieto'] / C['S']:.0f} % de la pared del canal queda en rincones por donde casi no pasa líquido.")
        out.append(R)
    return out


def resumen_canal(R, Ts):
    """Estado de un canal con la pared a Ts: a lo largo (perfil) y a la salida."""
    (hc, Tb, _), d = R.estado(jnp.asarray(Ts))
    d = {k: np.asarray(v) for k, v in d.items()}
    q = np.asarray(hc) * (np.asarray(Ts) - np.asarray(Tb))
    Tm = np.full(R.ne, -np.inf); np.maximum.at(Tm, R.est, np.asarray(Ts))
    Ts_ = np.where(d["Tsat"] < 1e8, d["Tsat"], np.nan)
    sobre = float(R.area[np.asarray(Ts) > np.where(np.isfinite(Ts_), Ts_, 1e9)[R.est]].sum() / R.area.sum())
    red = lambda y, n=4: [None if not np.isfinite(x) else round(float(x), n) for x in y]
    perfil = dict(s=red(R.s * 1e3, 2), Tb=red(d["Tb"], 2), Tw=red(np.where(R.At > 0, d["Tw"], np.nan), 2), Tw_max=red(np.where(np.isfinite(Tm), Tm, np.nan), 2), Tsat=red(Ts_, 2), p_psi=red(d["p"] / PSI, 2),
                  h=red(d["hc"], 0), q=red(np.where(R.At > 0, d["q"] / np.maximum(R.At, 1e-30), np.nan), 0), u=red(d["u"], 3), Re=red(d["Re"], 0), x=red(np.where(d["Tsat"] < 1e8, np.maximum(d["x"], 0), 0)))
    return dict(T_sal=float(d["T_sal"]), p_sal_psi=float(d["p_sal"]) / PSI, Q_kW=float(d["Q"]) / 1e3, x_sal=max(0.0, float(d["x_sal"])), T_pared=float(np.max(Ts)), q_max=float(q.max()), sobre_Tsat=sobre), perfil


def correr(a):
    carpeta = pathlib.Path(a.proyecto)
    sal = carpeta / "termico"
    (sal / "campos").mkdir(parents=True, exist_ok=True)
    (sal / "serie.json").unlink(missing_ok=True)                  # los cuadros viejos ya no corresponden a la malla nueva
    for f in (sal / "campos").glob("*.npz"):
        f.unlink()
    t0 = time.time()
    TE, RA = E.TERMICO, E.RADIACION
    dim = {"2d": 2, "3d": 3, "cuna": "cuna"}[a.cfd]
    eje = eje_de(carpeta / SAL_CFD[dim]) or eje_de(carpeta)       # el eje con el que se corrió el gas
    M, cuerpos = malla_solido(carpeta, a.h, eje)
    N = len(M["masa"])
    print(f"sólido: {len(cuerpos)} cuerpo(s) · {N:,} celdas de {a.h:g} mm · {len(M['f_c']):,} caras expuestas", flush=True)
    asignado = json.loads(a.materiales)
    for i, c in enumerate(cuerpos):
        clave = asignado.get(str(i)) or asignado.get("todos") or next(k for k, m in E.MATERIALES.items() if m is E.MATERIAL)
        if clave not in E.MATERIALES:
            raise SystemExit(f"no existe el material «{clave}» en entradas.MATERIALES")
        c.update(material=clave, material_n=E.MATERIALES[clave]["nombre"])
        print(f"  {c['n']}: {c['material_n']} · {c['vol']:,.0f} mm³ en la malla, {c['vol_cad']:,.0f} en el CAD ({100 * (c['vol'] / c['vol_cad'] - 1):+.2f} %)", flush=True)
    claves = sorted({c["material"] for c in cuerpos})
    mats = [E.MATERIALES[k] for k in claves]
    mat_de = np.array([claves.index(c["material"]) for c in cuerpos])[M["cuerpo"]]
    progreso(0.13, "leyendo el gas del CFD")
    G = gas_cfd(carpeta, dim)
    bg = borde_gas(M, G, eje, RA["C_Lm"])
    if not len(bg["f"]):
        raise SystemExit("ninguna cara del sólido toca el gas del CFD: revisa que el STEP y la corrida sean del mismo proyecto")
    A_moj, (A_cad, A_fina) = float(M["f_a"][bg["f"]].sum()), area_pared_gas(carpeta, M)
    A_ref = A_cad - A_fina if A_cad else None
    S_ = G["serie"]
    ent = sum(max(0.0, v[-1]) for v in S_["mdot"].values())
    sale = S_["mdot_boca"][-1] if "mdot_boca" in S_ else sum(max(0.0, -v[-1]) for v in S_["mdot"].values())
    sale += S_["liquido"]["escape_kgs"][-1] if "liquido" in S_ else 0.0
    avisos = []
    if ent > 0 and abs(sale - ent) / ent > 0.05:
        avisos.append(f"el CFD aún no está en régimen: entran {ent:.3f} kg/s y salen {sale:.3f}. El calor es el de ese instante, no el del motor estable.")
    if ent <= 0:
        avisos.append("en el último instante del CFD no entra gas: el calor calculado no representa el motor funcionando.")
    if A_ref and A_fina > 0.05 * A_cad:
        avisos.append(f"{A_fina:,.0f} de los {A_cad:,.0f} mm² de pared están en rendijas más finas que el vóxel ({a.h:g} mm): se tratan como piezas en contacto y no reciben calor del gas.")
    if A_ref and abs(A_moj / A_ref - 1) > 0.1:
        avisos.append(f"el área mojada en la malla ({A_moj:,.0f} mm²) difiere {100 * (A_moj / A_ref - 1):+.0f} % de la del CAD ({A_ref:,.0f} mm²)"
                      + (": el CFD 2D no ve lo que no es de revolución (agujeros, ranuras)." if dim == 2 else ": usa un vóxel más chico."))
    lista = json.loads(a.refrigeracion)
    if lista:
        progreso(0.14, "recorriendo los canales del refrigerante")
    rf = canales(carpeta, lista, M, bg, G, avisos)
    S = construir(M, mats, mat_de, a.h_contacto or None)
    o = dict(sigue_apagado=bool(a.refrigera_apagado), f_h=a.f_h, T_amb=TE["T_amb"], h_ext=a.h_ext, eps_ext=TE["eps_ext"], radiacion=a.radiacion, eps_pared=RA["eps_pared"], eps_gris=RA["eps_gris"],
             T_ini=a.T_ini, t_encendido=a.t_encendido_s, t_total=a.t_total_s, n_cuadros=a.n_cuadros, dt_tope=0.02)
    print(f"gas: {G['info'].get('reaccion_n', '')} · {NOM_CFD[dim]} a t = {G['info']['t_ms']:.3f} ms · Pc {S_['pc_psi'][-1]:.1f} psi · {len(bg['f']):,} caras mojadas, {A_moj:,.0f} mm²"
          + (f" ({A_ref:,.0f} en el CAD sin rendijas)" if A_ref else ""), flush=True)
    print(f"h de Bartz (σ = 1): {bg['h0'].min():,.0f} a {bg['h0'].max():,.0f} W/m²K · T_aw {bg['Taw'].min():.0f} a {bg['Taw'].max():.0f} K · paso ≤ {paso_max(S, M, bg, o, rf) * 1e3:.2f} ms", flush=True)
    for x in avisos:
        print("AVISO: " + x, flush=True)
    dichos = len(avisos)

    x_f = M["lo"] + (M["ijk"][M["f_c"][bg["f"]]] + 0.5) * a.h + 0.5 * a.h * M["f_e"][bg["f"]]
    lado_ext = np.asarray(M["f_libre"]).copy(); lado_ext[bg["f"]] = False
    for R in rf:
        lado_ext[R.f] = False
    fg, fx = bg["f"], np.flatnonzero(lado_ext)
    cu_f = M["cuerpo"][M["f_c"]]
    NC = len(cuerpos)
    serie = dict(t=[], T_gas=[], T_ext=[], q_conv=[], q_rad=[], Q_conv=[], Q_rad=[], Q_ext=[], E_alm=[], error=[], cuerpos=[[] for _ in cuerpos], fundido_g=[[] for _ in cuerpos])
    if rf:
        serie["Q_liq"] = []
        serie["canales"] = {R.id: {k: [] for k in ("T_sal", "p_sal_psi", "Q_kW", "x_sal", "T_pared", "q_max", "sobre_Tsat")} for R in rf}
    info = dict(cfd=a.cfd, h=a.h, celdas=N, caras=len(M["f_c"]), area_mojada=round(A_moj, 1), area_cad=round(A_ref, 1) if A_ref else None, area_rendijas=round(A_fina, 1) if A_cad else None, cuerpos=cuerpos,
                opciones={k: v for k, v in o.items()}, h_contacto=a.h_contacto, dt_ms=paso_max(S, M, bg, o, rf) * 1e3, avisos=avisos, t_cfd_ms=G["info"]["t_ms"],
                pc_psi=S_["pc_psi"][-1], reaccion_n=G["info"].get("reaccion_n"), n=[int(x) for x in M["n"]], step=hashlib.md5((carpeta / "modelo.step").read_bytes()).hexdigest()[:16], h0=[float(bg["h0"].min()), float(bg["h0"].max())],
                canales=[dict(id=R.id, n=R.n, tipo=R.tipo, liquido=R.F.nombre, mdot=R.md, T_ent=R.Te, p_ent_psi=R.pe / PSI, L_mm=R.C["L"], A_mm2=[float(R.C["A"].min()), float(R.C["A"].max())],
                              Dh_mm=[float(R.C["Dh"].min()), float(R.C["Dh"].max())], area=float(M["f_a"][R.f].sum()), area_cad=R.C["S"], supercritico=bool(R.pe > R.F.pc)) for R in rf],
                Taw=[float(bg["Taw"].min()), float(bg["Taw"].max())], t=time.strftime("%Y-%m-%d %H:%M:%S"), clave=str(np.load(carpeta / "malla_solido.npz")["clave"]))
    cu, Tl = M["cuerpo"], np.array([E.MATERIALES[c["material"]]["T_resistencia"] for c in cuerpos])
    Ts_ = np.array([E.MATERIALES[c["material"]]["T_solidus"] for c in cuerpos])
    Ll_ = [E.MATERIALES[c["material"]] for c in cuerpos]
    m_np = np.asarray(S["m"])

    def cuadro(t, T, Ts, c, E0, q):
        T, Ts = np.asarray(T), np.asarray(Ts)
        k = len(serie["t"])
        Qc, Qr, Qx, Ql = (float(x) for x in c[2:])
        Ea = float((S["m"] * c[0]).sum()) - E0
        err = (Ea - Qc - Qr - Qx - Ql) / max(abs(Qc + Qr), 1e-9)
        for R in rf:
            r, perfil = resumen_canal(R, Ts[R.f])
            if t > a.t_encendido_s + 1e-5 and not a.refrigera_apagado:
                r = {k: (r[k] if k == "T_pared" else None) for k in r}
            for n_, v in r.items():
                serie["canales"][R.id][n_].append(None if v is None else round(v, 5))
            if t <= a.t_encendido_s + 1e-5:
                info["canales"] = [dict(q, **r, perfil=perfil) if q["id"] == R.id else q for q in info["canales"]]
        if rf:
            serie["Q_liq"].append(round(Ql, 4))
        qc, qr = (np.asarray(x)[fg] for x in q) if q is not None else (np.zeros(1), np.zeros(1))
        for n_, v in (("t", round(t, 5)), ("T_gas", float(Ts[fg].max())), ("T_ext", float(Ts[fx].max()) if len(fx) else None), ("q_conv", float(qc.max())), ("q_rad", float(qr.max())),
                      ("Q_conv", Qc), ("Q_rad", Qr), ("Q_ext", Qx), ("E_alm", Ea), ("error", err if t > 0 else 0.0)):
            serie[n_].append(round(v, 4) if isinstance(v, float) and n_ != "error" else v)
        Tmc = np.full(NC, -np.inf)
        np.maximum.at(Tmc, cu, T)
        np.maximum.at(Tmc, cu_f, Ts)                       # la superficie está más caliente que el centro de su celda
        for i in range(NC):
            serie["cuerpos"][i].append(round(float(Tmc[i]), 2) if np.isfinite(Tmc[i]) else None)
            q_ = cu == i
            serie["fundido_g"][i].append(round(1e3 * float((m_np[q_] * fundido(T[q_], Ll_[i])).sum()), 4))
        if abs(t - a.t_encendido_s) < 1e-5:                # para el CFD con la pared «acoplada al térmico» (cfd_general.t_pared)
            sr = np.zeros((len(x_f), 2)) if eje is None else np.stack([(x_f - eje[0]) @ eje[1], np.linalg.norm((x_f - eje[0]) - ((x_f - eje[0]) @ eje[1])[:, None] * eje[1], axis=1)], 1)
            np.savez(carpeta / "pared_T.npz", x=x_f, sr=sr, T=Ts[fg], t=t)
        # décimas de kelvin en 16 bits: hasta 6553 K
        np.savez_compressed(sal / "campos" / f"f_{k:04d}.npz", t=t, T=np.clip(T * 10, 0, 65535).astype(np.uint16), Ts=np.clip(Ts * 10, 0, 65535).astype(np.uint16))
        info.update(cuadros=k + 1, t_s=t, seg=round(time.time() - t0, 1))
        _resumen(info, serie, cuerpos, Tl, Ts_, T, cu, m_np, Tmc)
        (sal / "serie.tmp").write_text(json.dumps(dict(info=info, serie=serie), ensure_ascii=False))
        os.replace(sal / "serie.tmp", sal / "serie.json")
        progreso(0.15 + 0.85 * t / max(a.t_total_s, a.t_encendido_s), f"t = {t:.2f} s · superficie del gas {serie['T_gas'][-1]:.0f} K")
        if k % 8 == 0 or abs(t - a.t_encendido_s) < 1e-6:
            print(f"t {t:7.3f} s · T máx lado gas {serie['T_gas'][-1]:6.0f} K · exterior {serie['T_ext'][-1] or 0:5.0f} K · entra {(Qc + Qr) / 1e3:7.1f} kJ (radiación {100 * Qr / max(Qc + Qr, 1e-9):.0f} %)"
                  f" · balance {100 * err:+.1e} %", flush=True)

    r = simular(S, M, bg, o, cuadro, rf)
    for q in info["canales"]:
        print(f"  {q['n']}: entra a {q['T_ent']:.0f} K y sale a {q['T_sal']:.0f} K, {q['p_ent_psi']:.0f} → {q['p_sal_psi']:.0f} psi, recoge {q['Q_kW']:.1f} kW · pared del canal hasta {q['T_pared']:.0f} K", flush=True)
        if q["x_sal"] > 0:
            info["avisos"].append(f"«{q['n']}»: el líquido hierve ({100 * q['x_sal']:.0f} % de vapor a la salida): con vapor este cálculo ya no vale. Sube el caudal o la presión.")
        elif q["sobre_Tsat"] > 0:
            info["avisos"].append(f"«{q['n']}»: en {100 * q['sobre_Tsat']:.0f} % del canal la pared pasa de la temperatura de ebullición: el líquido hierve pegado a ella. Si el vapor la llega a cubrir, el calor deja de salir y la pared se funde; el cálculo no ve eso.")
        if q["p_sal_psi"] < info["pc_psi"]:
            info["avisos"].append(f"«{q['n']}»: sale a {q['p_sal_psi']:.0f} psi, menos que la cámara ({info['pc_psi']:.0f} psi): si ese líquido va al inyector, no entra. Sube la presión o la sección del canal.")
    for x in info["avisos"][dichos:]:
        print("AVISO: " + x, flush=True)
    np.savez_compressed(sal / "borde.npz", **{k: np.asarray(v) for k, v in bg.items()})
    info.update(estado="ok", pasos=r["pasos"], seg=round(time.time() - t0, 1))
    (sal / "serie.json").write_text(json.dumps(dict(info=info, serie=serie), ensure_ascii=False))
    for c in cuerpos:
        print(f"  {c['n']} ({c['material_n']}): T máx {c['T_max']:.0f} K a t = {c['t_max']:.2f} s"
              + (f" · pasa de {c['T_lim']:.0f} K a los {c['t_lim']:.2f} s ({c['frac_lim'] * 100:.1f} % de su masa)" if c["t_lim"] is not None else f" · no llega a {c['T_lim']:.0f} K")
              + (f" · EMPIEZA A FUNDIR ({c['T_sol']:.0f} K) a los {c['t_sol']:.2f} s: hasta {c['fundido_g']:.2g} g ({100 * c['fundido_g'] / max(c['masa_g'], 1e-9):.2g} %); se supone que el líquido no se mueve" if c["t_sol"] is not None else ""), flush=True)
    print(f"listo: {r['pasos']} pasos en {time.time() - t0:.1f} s", flush=True)
    progreso(1.0, f"listo · {r['pasos']} pasos en {time.time() - t0:.0f} s")


def _resumen(info, serie, cuerpos, Tl, Tsol, T, cu, m, Tmc):
    """Máximos de cada cuerpo y cuándo pasa de sus límites (interpolando entre cuadros)."""
    t = serie["t"]
    for i, c in enumerate(cuerpos):
        y = serie["cuerpos"][i]
        v = [(-1 if q is None else q) for q in y]
        k = int(np.argmax(v))
        c.update(T_max=v[k], t_max=t[k], T_lim=float(Tl[i]), T_sol=float(Tsol[i]), t_lim=_cruce(t, v, Tl[i]), t_sol=_cruce(t, v, Tsol[i]))
        q = cu == i
        g = serie["fundido_g"][i]
        kf = int(np.argmax(g))
        c.update(fundido_g=g[kf], t_fundido=t[kf], masa_g=round(1e3 * float(m[q].sum()), 2))
        c["frac_lim"] = max(c.get("frac_lim", 0.0), round(float(m[q & (T > Tl[i])].sum() / max(m[q].sum(), 1e-30)), 5))
    info["cuerpos"] = cuerpos


def _cruce(t, y, lim):
    for a in range(1, len(y)):
        if y[a] >= lim:
            return round(t[a - 1] + (t[a] - t[a - 1]) * (lim - y[a - 1]) / max(y[a] - y[a - 1], 1e-9), 3) if y[a - 1] < lim else round(t[a - 1], 3)
    return None


# =============================================================================================== pruebas
def pruebas():
    """Casos con solución conocida. Devuelve si alguno falló."""
    from scipy.special import erf, j0, j1
    from scipy.optimize import brentq
    mal = 0

    def di(n, v, lim, txt=""):
        nonlocal mal
        ok = v <= lim
        mal += not ok
        print(f"  {'ok ' if ok else 'MAL'} {n}: {v:.3g} (límite {lim:g}) {txt}", flush=True)

    MAT = dict(T_tabla=[200, 5000], k_tabla=[20.0, 20.0], cp_tabla=[500.0, 500.0], rho=8000.0)
    al = 20 / (8000 * 500)

    def tubo(ri, re, L, nth=720, giro=0.0):
        """Superficie cerrada de un tubo (o cilindro si ri = 0) en mm, girado `giro` grados alrededor de y."""
        th = np.linspace(0, 2 * np.pi, nth + 1)
        c, s = np.cos(th), np.sin(th)
        T = []
        q = lambda a, b, cc, d: T.extend([[a, b, cc], [a, cc, d]])
        for i in range(nth):
            p = lambda r, j, z: (r * c[j], r * s[j], z)
            q(p(re, i, 0), p(re, i + 1, 0), p(re, i + 1, L), p(re, i, L))
            if ri > 0:
                q(p(ri, i, 0), p(ri, i, L), p(ri, i + 1, L), p(ri, i + 1, 0))
            for z in (0, L):
                q(p(ri, i, z), p(re, i, z), p(re, i + 1, z), p(ri, i + 1, z))
        P = np.array(T, float)
        g = math.radians(giro)
        Rm = np.array([[math.cos(g), 0, math.sin(g)], [0, 1, 0], [-math.sin(g), 0, math.cos(g)]])
        P = P @ Rm.T + 0.137                                       # fuera de los nodos de la rejilla
        n2 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        return P[n2 > 1e-12], Rm

    print("1) masa y área de la malla (tubo Ø40/Ø52 × 60 mm, recto y girado 33°)")
    V, Ai = np.pi * (26 ** 2 - 20 ** 2) * 60, 2 * np.pi * 20 * 60
    At = Ai + 2 * np.pi * 26 * 60 + 2 * np.pi * (26 ** 2 - 20 ** 2)
    mallas = {}
    for g in (0.0, 33.0):
        P, Rm = tubo(20, 26, 60, giro=g)
        M = voxelizar([("t", V, P)], 1.0)
        mallas[g] = (M, Rm)
        di(f"masa, giro {g:g}°", abs(M["masa"].sum() / V - 1), 0.003)
        di(f"área total, giro {g:g}°", abs(M["f_a"].sum() / At - 1), 0.005)
        xq = (M["lo"] + (M["ijk"][M["f_c"]] + 0.5) * M["h"] + 0.5 * M["f_e"] - 0.137) @ Rm
        ta, q_in = np.abs((M["f_n"] @ Rm)[:, 2]) > 0.7, np.hypot(xq[:, 0], xq[:, 1]) < 23
        di(f"área interior, giro {g:g}°", abs(M["f_a"][~ta & q_in].sum() / Ai - 1), 0.02)

    print("2) pared del tubo con convección interior, contra la solución exacta radial (series de Bessel)")
    ri, re, hg, Tg, Ti = 0.020, 0.026, 3000.0, 2000.0, 300.0
    from scipy.special import y0, y1
    # modos: k·T'(ri) = hg·T(ri) (con T medida desde Tg) y T'(re) = 0
    F = lambda b: (-20 * b * (j1(b * ri) * y1(b * re) - y1(b * ri) * j1(b * re))) - hg * (j0(b * ri) * y1(b * re) - y0(b * ri) * j1(b * re))
    b = np.linspace(1, 6000, 60001); f = np.array([F(x) for x in b])
    raices = [brentq(F, b[i], b[i + 1]) for i in np.flatnonzero(f[:-1] * f[1:] < 0)][:12]
    r_ = np.linspace(ri, re, 2001)
    trap = lambda y: float(((y[1:] + y[:-1]) * 0.5 * np.diff(r_)).sum())

    def exacta(r, t):
        s = 0
        for x in raices:
            R = lambda q: j0(x * q) * y1(x * re) - y0(x * q) * j1(x * re)
            s = s + trap(R(r_) * r_) / trap(R(r_) ** 2 * r_) * R(r) * np.exp(-al * x * x * t)
        return Tg + (Ti - Tg) * s

    t_f = 3.0
    for g in (0.0, 33.0):
        M, Rm = mallas[g]
        x = (M["lo"] + (M["ijk"] + 0.5) * M["h"] - 0.137) @ Rm                # en los ejes del tubo
        r = np.hypot(x[:, 0], x[:, 1])
        xf = x[M["f_c"]]
        int_ = (r[M["f_c"]] < 21.6) & (np.abs((M["f_n"] @ Rm)[:, 2]) < 0.5)
        S = construir(M, [MAT], np.zeros(len(r), int))
        bg = dict(f=np.flatnonzero(int_), h0=np.full(int_.sum(), hg), Taw=np.full(int_.sum(), Tg), T0=np.full(int_.sum(), Tg))
        for k_, v_ in (("M", 0.0), ("gam", 1.3), ("Trad", 300.0), ("pH", 0.0), ("pC", 0.0), ("P", 1.0), ("L", 1.0)):
            bg[k_] = np.full(int_.sum(), v_)
        global sigma_bartz
        guarda, sigma_bartz = sigma_bartz, lambda *q, **k: 1.0                 # h constante, como en la solución exacta
        M2 = dict(M, f_libre=np.zeros(len(M["f_c"]), bool))                    # afuera, aislado
        fin = {}
        simular(S, M2, bg, dict(f_h=1.0, T_amb=300.0, h_ext=0.0, eps_ext=0.0, radiacion="ninguna", eps_pared=0.8, eps_gris=0.0, T_ini=Ti, t_encendido=t_f,
                                t_total=t_f, n_cuadros=6, dt_tope=0.02), lambda t, T, Ts, c, E0, q: fin.update(t=t, T=np.asarray(T), Ts=np.asarray(Ts), c=c, E0=E0))
        sigma_bartz = guarda
        med = np.abs(x[:, 2] - 30) < 15
        dT = exacta(ri, t_f) - Ti
        e_int = np.abs(fin["T"][med] - exacta(np.clip(r[med] * 1e-3, ri, re), t_f)) / dT
        sf = int_ & (np.abs(xf[:, 2] - 30) < 15)
        e_sup = abs(np.average(fin["Ts"][sf], weights=M["f_a"][sf]) - exacta(ri, t_f)) / dT
        Ea = float((S["m"] * fin["c"][0]).sum()) - fin["E0"]
        di(f"interior (media), giro {g:g}°", float(e_int.mean()), 0.02, f"exacta: superficie {exacta(ri, t_f):.0f} K, exterior {exacta(re, t_f):.0f} K")
        di(f"superficie (media), giro {g:g}°", float(e_sup), 0.03)
        di(f"superficie (dispersión), giro {g:g}°", float(np.std(fin["Ts"][sf]) / dT), 0.05)
        di(f"balance de energía, giro {g:g}°", abs(Ea / float(fin["c"][2]) - 1), 1e-9)

    print("3) barra semiinfinita con la cara a temperatura fija, k y c variables con T (consigo misma a h/2)")
    MV = E.MATERIALES["AISI_304"]
    res = []
    for hh in (1.0, 0.5):
        nx = int(40 / hh)
        ijk = np.argwhere(np.ones((nx, 1, 1)))
        vec = np.full((6, nx), -1); vec[0, 1:] = np.arange(nx - 1); vec[1, :-1] = np.arange(1, nx)
        M = dict(h=hh, masa=np.ones(nx), cuerpo=np.zeros(nx, int), vec=vec, f_c=np.array([0]), f_a=np.array([hh * hh]), f_d=np.array([0.5 * hh]), f_libre=np.array([False]))
        S = construir(M, [MV], np.zeros(nx, int))
        bg = dict(f=np.array([0]), h0=np.array([1e9]), Taw=np.array([1300.0]), T0=np.array([1300.0]), M=np.zeros(1), gam=np.full(1, 1.3), Trad=np.full(1, 300.0), pH=np.zeros(1), pC=np.zeros(1), P=np.ones(1), L=np.ones(1))
        fin = {}
        simular(S, M, bg, dict(f_h=1.0, T_amb=300.0, h_ext=0.0, eps_ext=0.0, radiacion="ninguna", eps_pared=0.8, eps_gris=0.0, T_ini=300.0, t_encendido=5.0, t_total=5.0, n_cuadros=4, dt_tope=0.02),
                lambda t, T, Ts, c, E0, q: fin.update(T=np.asarray(T)))
        res.append(np.interp(np.arange(1, 20), (np.arange(nx) + 0.5) * hh, fin["T"]))
    di("diferencia entre h = 1 y 0.5 mm", float(np.abs(res[0] - res[1]).max() / 1000), 0.02)

    print("4) dos piezas distintas en serie con resistencia de contacto, en régimen (circuito térmico)")
    nx = 20
    vec = np.full((6, nx), -1); vec[0, 1:] = np.arange(nx - 1); vec[1, :-1] = np.arange(1, nx)
    M = dict(h=1.0, masa=np.ones(nx), cuerpo=(np.arange(nx) >= 10).astype(int), vec=vec, f_c=np.array([0, nx - 1]), f_a=np.ones(2), f_d=np.full(2, 0.5), f_libre=np.array([True, True]))
    MC = dict(T_tabla=[200, 5000], k_tabla=[200.0, 200.0], cp_tabla=[50.0, 50.0], rho=1000.0)
    MD = dict(MAT, cp_tabla=[5.0, 5.0], rho=1000.0)
    S = construir(M, [MC, MD], M["cuerpo"], h_contacto=5000.0)
    bg = dict(f=np.array([0]), h0=np.array([2000.0]), Taw=np.array([1000.0]), T0=np.array([1000.0]), M=np.zeros(1), gam=np.full(1, 1.3), Trad=np.full(1, 300.0), pH=np.zeros(1), pC=np.zeros(1), P=np.ones(1), L=np.ones(1))
    guarda, sigma_bartz = sigma_bartz, lambda *q, **k: 1.0
    fin = {}
    simular(S, M, bg, dict(f_h=1.0, T_amb=300.0, h_ext=1000.0, eps_ext=0.0, radiacion="ninguna", eps_pared=0.8, eps_gris=0.0, T_ini=300.0, t_encendido=3.0, t_total=3.0, n_cuadros=4, dt_tope=0.02),
            lambda t, T, Ts, c, E0, q: fin.update(T=np.asarray(T), Ts=np.asarray(Ts)))
    sigma_bartz = guarda
    q = 700.0 / (1 / 2000 + 0.01 / 200 + 1 / 5000 + 0.01 / 20 + 1 / 1000)
    di("flujo contra ΔT/ΣR", abs(2000 * (1000 - fin["Ts"][0]) / q - 1), 1e-3, f"q = {q / 1e3:.1f} kW/m²")
    print("5) fusión de una barra con la cara a temperatura fija, contra la solución exacta de Neumann")
    # El frente avanza como s = 2λ√(αt). λ sale de que el calor que llega por el líquido, menos el que se va al sólido, funde metal al ritmo de s:
    #   St_l/(e^{λ²}·erf λ) − St_s/(e^{λ²}·erfc λ) = λ√π,   con St = c·ΔT/L a cada lado del punto de fusión
    MF = dict(MAT, T_solidus=1499.0, T_liquidus=1501.0, L_fusion=280e3)
    Tw, Tm, T_i, t_f, hh = 2500.0, 1500.0, 300.0, 8.0, 0.5
    Sl, Ss = 500 * (Tw - Tm) / 280e3, 500 * (Tm - T_i) / 280e3
    lam = brentq(lambda x: Sl / (np.exp(x * x) * erf(x)) - Ss / (np.exp(x * x) * (1 - erf(x))) - x * np.sqrt(np.pi), 1e-3, 3)
    nx = 160
    vec = np.full((6, nx), -1); vec[0, 1:] = np.arange(nx - 1); vec[1, :-1] = np.arange(1, nx)
    M = dict(h=hh, masa=np.ones(nx), cuerpo=np.zeros(nx, int), vec=vec, f_c=np.array([0]), f_a=np.array([hh * hh]), f_d=np.array([0.5 * hh]), f_libre=np.array([False]))
    S = construir(M, [MF], np.zeros(nx, int))
    bg = dict(f=np.array([0]), h0=np.array([1e9]), Taw=np.array([Tw]), T0=np.array([Tw]), M=np.zeros(1), gam=np.full(1, 1.3), Trad=np.full(1, 300.0), pH=np.zeros(1), pC=np.zeros(1), P=np.ones(1), L=np.ones(1))
    fin = {}
    simular(S, M, bg, dict(f_h=1.0, T_amb=300.0, h_ext=0.0, eps_ext=0.0, radiacion="ninguna", eps_pared=0.8, eps_gris=0.0, T_ini=T_i, t_encendido=t_f, t_total=t_f, n_cuadros=4, dt_tope=0.02),
            lambda t, T, Ts, c, E0, q: fin.update(T=np.asarray(T), c=c, E0=E0))
    s_ex = 2 * lam * np.sqrt(al * t_f) * 1e3
    # el frente está dentro de una celda: el error es del tamaño de esa celda (medido: ±0.3 celdas con h = 1, 0.5 y 0.25 mm; 4.6, 2.2 y 0.7 % a los 8 s)
    di("profundidad fundida, error en celdas", abs(fundido(fin["T"], MF).sum() - s_ex / hh), 0.5, f"exacta {s_ex:.2f} mm")
    xx = (np.arange(nx) + 0.5) * hh * 1e-3
    u = xx / (2 * np.sqrt(al * t_f))
    T_ex = np.where(u < lam, Tw - (Tw - Tm) * erf(u) / erf(lam), T_i + (Tm - T_i) * (1 - erf(u)) / (1 - erf(lam)))
    di("temperatura (media)", float(np.abs(fin["T"] - T_ex)[:80].mean() / (Tw - T_i)), 0.01)
    di("balance de energía", abs((float((S["m"] * fin["c"][0]).sum()) - fin["E0"]) / float(fin["c"][2]) - 1), 1e-9)

    print("6) tubo con gas dentro y líquido por fuera, en régimen (circuito térmico + balance del líquido)")
    # por mm de tubo: q' = (T_g − T_b)/R', con R' = [1/(h_g·r_i) + ln(r_e/r_i)/k + 1/(h_c·r_e)]/2π; y ṁc·dT_b = q'·dz  →  T_g − T_b decae como e^(−z/(ṁc·R'))
    M, Rm = mallas[0.0]
    x = (M["lo"] + (M["ijk"] + 0.5) * M["h"] - 0.137) @ Rm
    r = np.hypot(x[:, 0], x[:, 1])[M["f_c"]]
    lado_ = np.abs((M["f_n"] @ Rm)[:, 2]) < 0.5
    int_, ext_ = (r < 21.6) & lado_, np.flatnonzero((r > 24.4) & lado_)
    S = construir(M, [MAT], np.zeros(len(M["masa"]), int))
    bg = dict(f=np.flatnonzero(int_), h0=np.full(int_.sum(), hg), Taw=np.full(int_.sum(), Tg), T0=np.full(int_.sum(), Tg))
    for k_, v_ in (("M", 0.0), ("gam", 1.3), ("Trad", 300.0), ("pH", 0.0), ("pC", 0.0), ("P", 1.0), ("L", 1.0)):
        bg[k_] = np.full(int_.sum(), v_)
    ne, Lz = 30, 60.0
    C = dict(ne=ne, ds=Lz / ne, s=(np.arange(ne) + 0.5) * Lz / ne, A=np.full(ne, 100.0), P=np.full(ne, 100.0), Dh=np.full(ne, 4.0))
    est = np.clip((x[M["f_c"][ext_], 2] / Lz * ne).astype(int), 0, ne - 1)
    R = RF.Circuito(C, RF.Fluido("H2O"), 0.05, 300.0, 60e5, ext_, est, np.ones(len(ext_)), M["f_a"][ext_] * 1e-6, h_fija=20000.0)
    guarda, sigma_bartz = sigma_bartz, lambda *q, **k: 1.0
    fin = []
    simular(S, dict(M, f_libre=np.zeros(len(M["f_c"]), bool)), bg, dict(f_h=1.0, T_amb=300.0, h_ext=0.0, eps_ext=0.0, radiacion="ninguna", eps_pared=0.8, eps_gris=0.0, T_ini=300.0, t_encendido=30.0, t_total=30.0, n_cuadros=12, dt_tope=0.02),
            lambda t, T, Ts, c, E0, q: fin.append((t, np.asarray(Ts), [float(v) for v in c[2:]], float((S["m"] * c[0]).sum()) - E0)), [R])
    sigma_bartz = guarda
    d = R.marcha(jnp.asarray(fin[-1][1][ext_]), True)[1]
    cpl = float((d["h_sal"] - R.he) / (d["T_sal"] - 300.0))
    Rp = (1 / (hg * ri) + np.log(re / ri) / 20 + 1 / (20000 * re)) / (2 * np.pi)
    T_ex = Tg - (Tg - 300) * np.exp(-Lz * 1e-3 / (Rp * 0.05 * cpl))
    di("lo que se calienta el líquido", abs(float(d["T_sal"] - 300) / (T_ex - 300) - 1), 0.02, f"{float(d['T_sal']):.2f} y {T_ex:.2f} K")
    dt_ = fin[-1][0] - fin[-2][0]
    di("en régimen, lo que da el gas = lo que se lleva el líquido", abs((fin[-1][2][0] - fin[-2][2][0]) / float(d["Q"]) / dt_ - 1), 2e-3)
    di("balance de energía", abs(fin[-1][3] / sum(fin[-1][2]) - 1), 1e-8)

    print("7) dos paredes planas con una camisa entre ellas: solo la cara que ve el gas está mojada")
    # x (mm): gas 0–10 · pared 10–12 · camisa 12–13.5 (vacía) · bloque 13.5–20
    hv = 0.5
    ijk = np.argwhere(np.ones((20, 8, 8), bool))
    xv = 10 + (ijk[:, 0] + 0.5) * hv
    ijk = ijk[(xv < 12) | (xv > 13.5)]
    Mv = dict(h=hv, lo=np.array([10.0, 0.0, 0.0]), ijk=ijk)
    en = lambda x_: np.array([[x_, 2.0, 2.0]]) * 1e-3
    gas_ = en(9.5)
    di("la pared del gas lo ve", float(not a_la_vista(Mv, en(9.9), gas_)[0]), 0.5)
    di("la cara de afuera de la camisa no lo ve (hay 2 mm de metal en medio)", float(a_la_vista(Mv, en(13.3), gas_)[0]), 0.5)
    di("rozar un vóxel de una esquina no tapa", float(not a_la_vista(Mv, en(10.2), gas_)[0]), 0.5)
    print("TODO BIEN" if not mal else f"{mal} PRUEBAS FALLARON")
    return mal


def main():
    TE = E.TERMICO
    ap = argparse.ArgumentParser(description="Térmico de la pared de la geometría importada")
    ap.add_argument("--proyecto")
    ap.add_argument("--pruebas", action="store_true")
    ap.add_argument("--cuerpos", action="store_true", help="solo listar los cuerpos del STEP (cuerpos.json)")
    ap.add_argument("--cfd", default="2d", choices=["2d", "3d", "cuna"], help="corrida de la que sale el gas")
    ap.add_argument("--h", type=float, default=TE["h_vox_mm"], help="lado del vóxel, mm")
    ap.add_argument("--t-encendido-s", type=float, default=TE["t_encendido_s"])
    ap.add_argument("--t-total-s", type=float, default=TE["t_total_s"])
    ap.add_argument("--T-ini", type=float, default=TE["T_inicial"])
    ap.add_argument("--h-ext", type=float, default=TE["h_ext"])
    ap.add_argument("--f-h", type=float, default=1.0, help="multiplica la h de Bartz (la correlación tiene ±30 %%)")
    ap.add_argument("--h-contacto", type=float, default=0.0, help="W/m²K entre cuerpos distintos; 0 = contacto perfecto")
    ap.add_argument("--radiacion", default=E.RADIACION["modelo"], choices=["ninguna", "gris", "leckner"])
    ap.add_argument("--n-cuadros", type=int, default=TE["n_cuadros"])
    ap.add_argument("--refrigeracion", default="[]", help="JSON: canales por los que pasa un líquido (lo arma el programa)")
    ap.add_argument("--refrigera-apagado", action="store_true", help="el líquido sigue pasando después del apagado")
    ap.add_argument("--materiales", default="{}", help='JSON {"0": "AISI_304", …} por cuerpo, o {"todos": …}')
    a = ap.parse_args()
    if a.pruebas:
        sys.exit(1 if pruebas() else 0)
    if not a.proyecto:
        ap.error("falta --proyecto")
    if a.cuerpos:
        c = pathlib.Path(a.proyecto)
        step = c / "modelo.step"
        B = [dict(n=n, vol_cad=round(v, 1), caja=[round(float(x), 2) for x in (*P.reshape(-1, 3).min(0), *P.reshape(-1, 3).max(0))]) for n, v, P in cuerpos_step(step)]
        (c / "cuerpos.json").write_text(json.dumps(dict(clave=hashlib.md5(step.read_bytes()).hexdigest()[:16], cuerpos=B), ensure_ascii=False))
        return
    correr(a)


if __name__ == "__main__":
    main()
