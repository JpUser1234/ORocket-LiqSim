"""Lectura de los STEP del motor: qué trae cada archivo, cómo se apilan las piezas y qué perfil ve el gas.

Es la primera pieza del flujo "importar geometría → asignar superficies → mallar". No malla todavía: entiende
el archivo y deja todo listo para que la interfaz muestre las caras y el usuario les asigne un papel.

Qué hace y por qué
------------------
1. Caras. Un STEP describe el sólido por su frontera (B-rep): una lista de caras, cada una un trozo de
   superficie analítica (plano, cilindro, cono, toro) o una B-spline. gmsh (con OpenCASCADE) lee el
   archivo y da, para cada cara, su tipo, un punto y la normal orientada hacia FUERA del material.

2. Eje de cada superficie de revolución. En una superficie de revolución (cilindro, cono, toro) la recta
   normal en cualquier punto corta el eje, porque la normal vive en el plano meridiano. Si se toman tres
   puntos a la misma altura (mismo parámetro v) las tres rectas normales se cortan en el mismo punto del
   eje, y la dirección del eje es perpendicular a las diferencias de las normales:
       a ∝ (n₁ − n₂) × (n₂ − n₃)
   porque todas las normales forman el mismo ángulo con a (n·a = constante ⇒ (nᵢ − nⱼ)·a = 0).
   El punto se halla por mínimos cuadrados (el punto más cercano a las tres rectas). Con eso:
     · radio del cilindro: distancia del punto de la cara al eje;
     · semiángulo del cono: la normal está en el plano meridiano y es perpendicular a la generatriz, así que
       forma 90° − α con el eje ⇒ α = asin|n·a|;
     · hueco o macizo: si la normal (hacia fuera del material) apunta HACIA el eje, el vacío está del lado
       del eje → es un agujero o un ánima; si apunta hacia fuera, es una superficie exterior.

3. Eje principal de la pieza. Las caras de revolución se agrupan por recta (misma dirección y misma
   posición); el grupo con más área es el eje de la pieza. Las demás rectas son agujeros fuera del eje
   (tomas, puertos, orificios): de cada una se da su radio r y su ángulo θ alrededor del eje principal.

4. Sección meridiana. Se corta el sólido con un semiplano que contiene al eje (OpenCASCADE, intersección
   sólido ∩ superficie). El resultado son polígonos en (z, r): el perfil 2D de la pieza. El ángulo del
   corte se elige lejos de los agujeros para que la sección sea la parte axisimétrica.

5. Ensamble por contacto. Las piezas comparten eje. Cada pieza nueva se desliza a lo largo del eje, desde
   arriba (lado inyector) o desde abajo (lado salida), hasta tocar lo ya colocado: para cada radio r, el
   punto más bajo de la pieza no puede pasar del punto más alto de lo colocado en ese mismo r. El
   desplazamiento es el máximo de esa diferencia sobre todos los r (el primer radio que choca manda).
   Es contacto rígido, sin juntas: si hay una junta, se suma su espesor.

6. Perfil que ve el gas. Desde el eje se lanza un rayo radial en cada z: el primer material que toca es
   la pared del lado gas, r_pared(z). Las rendijas más angostas que una tolerancia (asientos de junta,
   holguras entre piezas) se cierran, porque en el motor real las rellena la junta o son tan delgadas
   que el gas casi no entra. Ese r_pared(z) es justo lo que necesitan los solvers 2D, cuña y 360°, que
   mallan a partir del perfil.

Uso:  python src/geometry/leer_step.py            → results/geometria_step.json
"""
import json
import math
import pathlib
import re
import sys

import gmsh
import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
RAIZ = SRC.parent
sys.path.insert(0, str(SRC))
CAD = RAIZ / "cad" / "Machined Components - R01" / "STEP"

# Piezas del Mojave Sphinx: (archivo, nombre corto, papel, desde dónde entra al ensamble)
RECAMARA = [
    ("CMBR-200DI-250B-525L Combustion Chamber, Mojave Sphinx.STEP", "Tubo de cámara", "base"),
    ("NZZL-45C20D-200E Nozzle, for Throat Insert, Mojave Sphinx.STEP", "Tobera", "abajo"),
    ("THRT-45C20D-100T Throat Insert, Spring Retained, Mojave Sphinx.STEP", "Inserto de garganta", "arriba"),
]
INYECTOR = ("INJC-2X8NPT-38NPT-250T20-2XO230-BLANK Injector, Blank, Mojave Sphinx.STEP", "Inyector", "arriba")

TOL_EJE = 0.05          # mm: dos rectas son el mismo eje si están a menos de esto
TOL_RENDIJA = 1.0       # mm: rendijas del perfil más angostas que esto se cierran
TOL_AJUSTE = 0.30       # mm: holgura radial máxima para considerar dos cilindros "en ajuste"


def _ini():
    if not gmsh.isInitialized():
        # fuera del hilo principal (el servidor del programa) gmsh no puede instalar su manejador de Ctrl+C
        import threading
        gmsh.initialize(interruptible=threading.current_thread() is threading.main_thread())
        gmsh.option.setNumber("General.Terminal", 0)


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _muestras(tag, fr_u=(0.2, 0.5, 0.8), fr_v=0.5):
    (u0, v0), (u1, v1) = gmsh.model.getParametrizationBounds(2, tag)
    uvs = [(u0 + f * (u1 - u0), v0 + fr_v * (v1 - v0)) for f in fr_u]
    P = [np.array(gmsh.model.getValue(2, tag, uv)) for uv in uvs]
    N = [_unit(gmsh.model.getNormal(tag, uv)) for uv in uvs]
    return P, N


def _recta_normal_comun(P, N):
    """Punto más cercano (mínimos cuadrados) a las rectas p + t·n."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, n in zip(P, N):
        M = np.eye(3) - np.outer(n, n)
        A += M
        b += M @ p
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _eje_revolucion(tag):
    """(punto, dirección) del eje de una cara de revolución, o None si no lo es."""
    for fv in (0.5, 0.3, 0.7):
        P, N = _muestras(tag, fr_v=fv)
        a = np.cross(N[0] - N[1], N[1] - N[2])
        if np.linalg.norm(a) < 1e-8:
            continue
        a = _unit(a)
        c = _recta_normal_comun(P, N)
        # comprobación con un cuarto punto: su recta normal debe pasar por el eje
        P4, N4 = _muestras(tag, fr_u=(0.35,), fr_v=0.5 if fv != 0.5 else 0.6)
        p, n = P4[0], N4[0]
        w = np.cross(a, n)
        d = abs((p - c) @ w) / np.linalg.norm(w) if np.linalg.norm(w) > 1e-9 else np.linalg.norm(np.cross(p - c, a))
        if d < 0.02 * max(1.0, np.linalg.norm(p - c)):
            if a[np.argmax(np.abs(a))] < 0:
                a = -a
            return c, a
    return None


def _misma_recta(c1, a1, c2, a2, tol=TOL_EJE):
    if np.linalg.norm(np.cross(a1, a2)) > 1e-3:
        return False
    return np.linalg.norm(np.cross(c2 - c1, a1)) < tol


def _marco(a):
    """e1, e2 radiales tales que (e1, e2, a) es dextrógiro; e1 sigue al eje global menos alineado con a."""
    g = np.eye(3)[np.argmin(np.abs(a))]
    e1 = _unit(g - (g @ a) * a)
    return e1, np.cross(a, e1)


# ---------------------------------------------------------------------------------------------- caras

def _caras_crudas():
    out = []
    for _, t in gmsh.model.getEntities(2):
        tipo = gmsh.model.getType(2, t)
        P, N = _muestras(t, fr_u=(0.5,))
        f = dict(tag=t, tipo=tipo, area=gmsh.model.occ.getMass(2, t), p=P[0], n=N[0],
                 bbox=np.array(gmsh.model.getBoundingBox(2, t)))
        if tipo in ("Cylinder", "Cone", "Torus", "Sphere", "SurfaceOfRevolution", "BSplineSurface", "BezierSurface"):
            e = _eje_revolucion(t)
            if e is not None:
                f["c"], f["a"] = e
        out.append(f)
    return out


def _mallar_superficie(h_max=3.0, n_curv=40, rapido=False):
    """Triángulos de todas las caras: (nodos, {cara: índices}).
    rapido: usa el teselado propio de OpenCASCADE en vez del mallador de gmsh. Triángulos peores (largos y finos), pero
    no se atasca en las hélices de las roscas: sirve para ver el modelo y elegir caras, no para mallar."""
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", n_curv)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.02)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    if rapido:
        gmsh.option.setNumber("Mesh.StlLinearDeflection", 0.05)
        gmsh.option.setNumber("Mesh.StlLinearDeflectionRelative", 0)
        gmsh.option.setNumber("Mesh.StlAngularDeflection", 0.2)
        gmsh.model.mesh.importStl()
        gmsh.model.mesh.removeDuplicateNodes()
    else:
        gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    pos = {int(t): i for i, t in enumerate(tags)}
    xyz = xyz.reshape(-1, 3)
    tri = {}
    for _, t in gmsh.model.getEntities(2):
        tipos, _, nodos = gmsh.model.mesh.getElements(2, t)
        tt = [np.array([pos[int(k)] for k in nd]).reshape(-1, 3) for ty, nd in zip(tipos, nodos) if ty == 2]
        tri[t] = np.vstack(tt) if tt else np.zeros((0, 3), int)
    return xyz, tri


def leer_pieza(archivo, nombre, h_malla=3.0):
    """Importa un STEP y devuelve su descripción: caras clasificadas, eje, agujeros y teselado."""
    _ini()
    ruta = CAD / archivo if not pathlib.Path(archivo).is_absolute() else pathlib.Path(archivo)
    gmsh.clear()
    gmsh.model.add("pieza")
    gmsh.model.occ.importShapes(str(ruta))
    gmsh.model.occ.synchronize()
    vols = gmsh.model.getEntities(3)
    caras = _caras_crudas()

    # eje principal: la recta con más área de revolución
    grupos = []
    for f in caras:
        if "a" not in f:
            continue
        for g in grupos:
            if _misma_recta(g["c"], g["a"], f["c"], f["a"]):
                g["caras"].append(f)
                g["area"] += f["area"]
                break
        else:
            grupos.append(dict(c=f["c"], a=f["a"], caras=[f], area=f["area"]))
    grupos.sort(key=lambda g: -g["area"])
    eje = grupos[0]
    a = eje["a"]
    o = eje["c"] - (eje["c"] @ a) * a          # punto del eje más cercano al origen del archivo
    e1, e2 = _marco(a)

    def local(p):
        d = np.asarray(p) - o
        s = d @ a
        x, y = d @ e1, d @ e2
        return s, math.hypot(x, y), math.degrees(math.atan2(y, x)) % 360.0

    xyz, tri = _mallar_superficie(h_malla)
    d = xyz - o
    S_all, X_all, Y_all = d @ a, d @ e1, d @ e2
    R_all = np.hypot(X_all, Y_all)

    for f in caras:
        nodos = np.unique(tri[f["tag"]].ravel()) if len(tri[f["tag"]]) else np.array([], int)
        f["nodos"] = xyz[nodos] if len(nodos) else np.zeros((0, 3))
        if len(nodos):
            f["s_rng"] = (float(S_all[nodos].min()), float(S_all[nodos].max()))
            f["r_rng"] = (float(R_all[nodos].min()), float(R_all[nodos].max()))
        else:
            s, r, _ = local(f["p"])
            f["s_rng"], f["r_rng"] = (s, s), (r, r)
        s, r, th = local(f["p"])
        if "a" in f and _misma_recta(f["c"], f["a"], eje["c"], a):
            f["coaxial"] = True
            er = _unit((f["p"] - o) - ((f["p"] - o) @ a) * a)
            f["hueco"] = bool(f["n"] @ er < 0)                       # normal hacia el eje → vacío del lado del eje
            if f["tipo"] == "Cylinder":
                f["radio"] = r
            elif f["tipo"] == "Cone":
                f["semiangulo"] = math.degrees(math.asin(min(1.0, abs(f["n"] @ a))))
        elif f["tipo"] == "Plane":
            f["coaxial"] = False
            f["transversal"] = bool(abs(f["n"] @ a) > 0.999)
            if f["transversal"]:
                f["s"] = s
                f["mira"] = 1 if f["n"] @ a > 0 else -1             # +1: mira hacia +z (lado inyector)
        else:
            f["coaxial"] = False

    # agujeros fuera del eje: cada recta secundaria es un rasgo
    agujeros = []
    for g in grupos[1:]:
        ag = g["a"] if g["a"] @ a >= 0 else -g["a"]
        ang = math.degrees(math.acos(min(1.0, abs(g["a"] @ a))))
        s_c, r_c, th_c = local(g["c"])
        if ang < 1.0:   # paralelo al eje: su posición es la distancia entre rectas
            dvec = (g["c"] - o) - ((g["c"] - o) @ a) * a
            r_c = float(np.linalg.norm(dvec))
            th_c = math.degrees(math.atan2(dvec @ e2, dvec @ e1)) % 360.0
        tramos = []
        for f in g["caras"]:
            dd = f["p"] - g["c"]
            rad = float(np.linalg.norm(dd - (dd @ g["a"]) * g["a"]))
            er = _unit(dd - (dd @ g["a"]) * g["a"])
            hueco = bool(f["n"] @ er < 0)
            f["agujero"] = len(agujeros)
            f["hueco"] = hueco
            tramos.append(dict(cara=f["tag"], tipo=f["tipo"], d=2 * rad, s_rng=f["s_rng"], hueco=hueco,
                               semiangulo=math.degrees(math.asin(min(1.0, abs(f["n"] @ g["a"])))) if f["tipo"] == "Cone" else None))
        cil = [t for t in tramos if t["tipo"] == "Cylinder"]
        agujeros.append(dict(id=len(agujeros), r=r_c, theta=th_c, angulo_eje=ang, hueco=all(t["hueco"] for t in cil) if cil else True,
                             d_min=min(t["d"] for t in cil) if cil else None, d_max=max(t["d"] for t in cil) if cil else None,
                             s_rng=(min(t["s_rng"][0] for t in tramos), max(t["s_rng"][1] for t in tramos)), tramos=tramos))

    s_min, s_max = float(S_all.min()), float(S_all.max())
    r_max = float(R_all.max())
    # agujeros coaxiales (ánimas de radio pequeño en el eje principal): se agrupan por tramo continuo
    pieza = dict(archivo=str(archivo), ruta=ruta, nombre=nombre, volumenes=len(vols), n_caras=len(caras), caras=caras,
                 eje=dict(punto=o.tolist(), dir=a.tolist(), e1=e1.tolist(), e2=e2.tolist()),
                 s_rng=(s_min, s_max), r_max=r_max, agujeros=agujeros,
                 teselado=dict(xyz=xyz, tri=tri, S=S_all, X=X_all, Y=Y_all))
    pieza["area_total"] = float(sum(f["area"] for f in caras))
    area_rev = sum(f["area"] for f in caras if f.get("coaxial") or f.get("transversal"))
    pieza["frac_axisimetrica"] = area_rev / pieza["area_total"]
    pieza["theta_limpio"] = _angulo_limpio(agujeros)
    pieza["theta_agujeros"] = _angulo_agujeros(agujeros)
    for th, clave in ((pieza["theta_limpio"], "seccion"), ((pieza["theta_limpio"] + 180) % 360, "seccion_opuesta")):
        pieza[clave] = seccion(ruta, o, a, e1, e2, th, s_min, s_max, r_max, caras)
    if pieza["theta_agujeros"] is not None:
        pieza["seccion_agujeros"] = [seccion(ruta, o, a, e1, e2, th, s_min, s_max, r_max, caras)
                                     for th in (pieza["theta_agujeros"], (pieza["theta_agujeros"] + 180) % 360)]
    return pieza


def _angulo_limpio(agujeros):
    """Ángulo del semiplano de corte más alejado de todos los agujeros (la sección axisimétrica).

    Nunca cae en múltiplos de 90°: ahí suelen estar las costuras donde el STEP parte un cilindro en dos
    caras, y un corte justo sobre la costura no sabe a cuál de las dos mitades pertenece.
    """
    if not agujeros:
        return 37.5
    mejor, th_mejor = -1.0, 37.5
    for th in np.arange(1.25, 360.0, 2.5):
        hol = []
        for g in agujeros:
            semi = math.degrees(math.asin(min(1.0, (g["d_max"] or 1.0) / 2 / max(g["r"], 1e-6)))) if g["r"] > 1e-6 else 180.0
            dif = abs((th - g["theta"] + 180) % 360 - 180)
            hol.append(min(dif - semi, abs((th + 180 - g["theta"] + 180) % 360 - 180) - semi))
        m = min(hol)
        if m > mejor + 1e-9:
            mejor, th_mejor = m, float(th)
    return th_mejor


def _angulo_agujeros(agujeros):
    """Ángulo del plano que pasa por más ejes de agujeros (para la vista en corte del inyector)."""
    fuera = [g for g in agujeros if g["r"] > 1e-3 and g["angulo_eje"] < 1.0]
    if not fuera:
        return None
    cuenta = {}
    for g in fuera:
        k = round(g["theta"] % 180.0, 1)
        cuenta[k] = cuenta.get(k, 0) + 1
    return max(cuenta.items(), key=lambda kv: kv[1])[0]


# ---------------------------------------------------------------------------------------------- sección

def _cara_mas_cercana(p, caras):
    """Cara del STEP que contiene al punto p.

    getClosestPoint proyecta sobre la superficie SIN recortar, así que las dos mitades de un cilindro (el STEP
    suele partirlo en dos caras) dan distancia 0 las dos. Se desempata con los nodos del teselado de cada cara:
    gana la que tiene un nodo más cerca.
    """
    cand = []
    for f in caras:
        b = f["bbox"]
        if np.any(p < b[:3] - 0.05) or np.any(p > b[3:] + 0.05):
            continue
        q = np.array(gmsh.model.getClosestPoint(2, f["tag"], p.tolist())[0])
        cand.append((np.linalg.norm(q - p), f))
    if not cand:
        return None
    dmin = min(c[0] for c in cand)
    cand = [f for d, f in cand if d < dmin + 0.02]
    if len(cand) == 1:
        return cand[0]["tag"]
    return min(cand, key=lambda f: np.min(np.linalg.norm(f["nodos"] - p, axis=1)) if len(f["nodos"]) else 1e9)["tag"]


def seccion(ruta, o, a, e1, e2, theta, s_min, s_max, r_max, caras):
    """Corte de la pieza por el semiplano de ángulo θ: lazos en (s, r) y la cara del STEP de cada tramo."""
    er = math.cos(math.radians(theta)) * e1 + math.sin(math.radians(theta)) * e2
    modelo = gmsh.model.getCurrent()
    gmsh.model.add("seccion")
    gmsh.model.occ.importShapes(str(ruta))
    vol = gmsh.model.occ.getEntities(3)
    pts = [o + s * a + r * er for s, r in ((s_min - 1, 0), (s_max + 1, 0), (s_max + 1, r_max + 1), (s_min - 1, r_max + 1))]
    pt = [gmsh.model.occ.addPoint(*p) for p in pts]
    ln = [gmsh.model.occ.addLine(pt[i], pt[(i + 1) % 4]) for i in range(4)]
    sup = gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(ln)])
    res, _ = gmsh.model.occ.intersect(vol, [(2, sup)], removeObject=True, removeTool=True)
    gmsh.model.occ.synchronize()
    tramos = []
    for dim, s_tag in res:
        if dim != 2:
            continue
        for _, c in gmsh.model.getBoundary([(2, s_tag)], oriented=False):
            c = abs(c)
            (t0,), (t1,) = gmsh.model.getParametrizationBounds(1, c)
            n = 2 if gmsh.model.getType(1, c) == "Line" else 24
            P = np.array(gmsh.model.getValue(1, c, list(np.linspace(t0, t1, n + 1)))).reshape(-1, 3)
            mid = np.array(gmsh.model.getValue(1, c, [0.5 * (t0 + t1)]))
            tramos.append(dict(P=P, mid=mid))
    gmsh.model.remove()
    gmsh.model.setCurrent(modelo)
    out = []
    for t in tramos:
        cara = _cara_mas_cercana(t["mid"], caras)
        d = t["P"] - o
        sr = np.column_stack([d @ a, d @ er])
        out.append(dict(cara=cara, sr=sr))
    return dict(theta=theta, tramos=out)


# ---------------------------------------------------------------------------------------------- ensamble

def _cortes_en_r(tramos, r):
    """Valores de s donde la recta horizontal r = cte cruza los tramos (regla par-impar)."""
    ss = []
    for t in tramos:
        P = t["sr"]
        s0, r0, s1, r1 = P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
        m = ((r0 <= r) & (r1 > r)) | ((r1 <= r) & (r0 > r))
        if m.any():
            ss.extend(s0[m] + (r - r0[m]) * (s1[m] - s0[m]) / (r1[m] - r0[m]))
    return ss


def _envolvente(tramos, r_grid, dz=0.0):
    lo = np.full(len(r_grid), np.nan)
    hi = np.full(len(r_grid), np.nan)
    for i, r in enumerate(r_grid):
        ss = _cortes_en_r(tramos, r)
        if len(ss) >= 2:
            lo[i], hi[i] = min(ss) + dz, max(ss) + dz
    return lo, hi


def ensamblar(piezas, desde, junta=None):
    """Desplazamiento axial de cada pieza para que todas toquen, en el orden dado.

    desde[i] = 'base' (la primera, queda donde está), 'arriba' o 'abajo'. junta[i] (mm) se suma al contacto.
    """
    junta = junta or [0.0] * len(piezas)
    r_max = max(p["r_max"] for p in piezas) + 0.5
    r_grid = np.arange(0.01, r_max, 0.01)
    dz = []
    colocados = []
    for p, de, j in zip(piezas, desde, junta):
        lo_p, hi_p = _envolvente(p["seccion"]["tramos"], r_grid)
        if de == "base" or not colocados:
            d = 0.0
        else:
            with np.errstate(all="ignore"):
                C = np.vstack([c[0] for c in colocados])
                lo_c = np.where(np.isnan(C).all(0), np.nan, np.nanmin(np.where(np.isnan(C), np.inf, C), axis=0))
                C = np.vstack([c[1] for c in colocados])
                hi_c = np.where(np.isnan(C).all(0), np.nan, np.nanmax(np.where(np.isnan(C), -np.inf, C), axis=0))
            if de == "arriba":       # baja hasta que su punto más bajo toca el más alto de lo colocado
                m = ~np.isnan(lo_p) & ~np.isnan(hi_c)
                d = float(np.max(hi_c[m] - lo_p[m])) + j
            else:                    # sube hasta que su punto más alto toca el más bajo de lo colocado
                m = ~np.isnan(hi_p) & ~np.isnan(lo_c)
                d = float(np.min(lo_c[m] - hi_p[m])) - j
        dz.append(d)
        colocados.append((lo_p + d, hi_p + d))
        p["dz"] = d
    return dz


def contactos(piezas):
    """Pares de caras en contacto tras el ensamble: planos transversales enfrentados y cilindros en ajuste."""
    pares = []
    for i, A in enumerate(piezas):
        for j, B in enumerate(piezas):
            if j <= i:
                continue
            for fa in A["caras"]:
                for fb in B["caras"]:
                    if fa.get("transversal") and fb.get("transversal"):
                        if fa["mira"] == -fb["mira"] and abs(fa["s"] + A["dz"] - fb["s"] - B["dz"]) < 0.02:
                            sol = min(fa["r_rng"][1], fb["r_rng"][1]) - max(fa["r_rng"][0], fb["r_rng"][0])
                            if sol > 0.05:
                                pares.append(dict(a=(i, fa["tag"]), b=(j, fb["tag"]), tipo="plano", z=fa["s"] + A["dz"], solape_r=sol))
                    elif fa.get("tipo") == "Cylinder" and fb.get("tipo") == "Cylinder" and fa.get("coaxial") and fb.get("coaxial"):
                        if fa["hueco"] != fb["hueco"] and abs(fa["radio"] - fb["radio"]) < TOL_AJUSTE:
                            s0 = max(fa["s_rng"][0] + A["dz"], fb["s_rng"][0] + B["dz"])
                            s1 = min(fa["s_rng"][1] + A["dz"], fb["s_rng"][1] + B["dz"])
                            if s1 - s0 > 0.05:
                                pares.append(dict(a=(i, fa["tag"]), b=(j, fb["tag"]), tipo="ajuste", holgura=abs(fa["radio"] - fb["radio"]), largo=s1 - s0))
    return pares


# ---------------------------------------------------------------------------------------------- perfil del gas

def perfil_gas(piezas, z_cara, z_salida, ds=0.01, tol_rendija=TOL_RENDIJA, clave="seccion"):
    """r_pared(z): primer material que toca un rayo radial desde el eje, con las rendijas angostas cerradas."""
    tramos = []
    for k, p in enumerate(piezas):
        for t in p[clave]["tramos"]:
            tramos.append((k, t["cara"], t["sr"] + np.array([p["dz"], 0.0])))
    z = np.arange(z_salida + ds / 2, z_cara, ds)
    r = np.full(len(z), np.inf)
    quien = [None] * len(z)
    for k, cara, P in tramos:
        s0, r0, s1, r1 = P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
        for i in range(len(s0)):
            a_, b_ = sorted((s0[i], s1[i]))
            if b_ - a_ < 1e-9:
                continue
            m = (z >= a_) & (z < b_)
            if not m.any():
                continue
            rr = r0[i] + (z[m] - s0[i]) * (r1[i] - r0[i]) / (s1[i] - s0[i])
            idx = np.where(m)[0]
            mejor = rr < r[idx]
            r[idx[mejor]] = rr[mejor]
            for q in idx[mejor]:
                quien[q] = (k, cara)
    crudo = r.copy()
    # rendijas: r salta hacia fuera (escalón > 0.3 mm) y vuelve a bajar con otro escalón antes de tol_rendija
    rendijas = []
    salto = 0.3
    dr = np.diff(r)
    sube = np.where(dr > salto)[0] + 1          # primer índice dentro de la rendija
    baja = np.where(dr < -salto)[0] + 1         # primer índice ya fuera
    for u in sube:
        d = baja[baja > u]
        if not len(d):
            continue
        d = int(d[0])
        ancho = (d - u) * ds
        if ancho < tol_rendija:
            rendijas.append(dict(z0=float(z[u]), z1=float(z[d - 1]), ancho=ancho, r_fondo=float(np.max(r[u:d])),
                                 caras=sorted({quien[q] for q in range(u, d) if quien[q]})))
            r[u:d] = np.linspace(r[u - 1], r[d], d - u + 2)[1:-1]
            for q in range(u, d):
                quien[q] = None
    # escalones: saltos de r entre muestras vecinas; ahí la pared es una cara ⟂ eje que el rayo radial no ve
    escalones = []
    for i in np.where(np.abs(np.diff(r)) > 0.02)[0]:
        escalones.append(dict(z=float(0.5 * (z[i] + z[i + 1])), r0=float(min(r[i], r[i + 1])), r1=float(max(r[i], r[i + 1]))))
    return dict(z=z, r=r, r_crudo=crudo, quien=quien, rendijas=rendijas, escalones=escalones, tramos=tramos)


def _rdp(P, eps):
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    q = P - a
    d = np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / L if L > 0 else np.linalg.norm(q, axis=1)
    k = int(np.argmax(d))
    if d[k] > eps:
        return np.vstack([_rdp(P[:k + 1], eps)[:-1], _rdp(P[k:], eps)])
    return np.vstack([a, b])


def perfil_simplificado(pg, eps=0.004):
    P = np.column_stack([pg["z"], pg["r"]])
    return _rdp(P, eps)


def comparar_con_entradas(pg):
    """Δr entre el perfil del STEP y el de entradas.MOTOR (mismo convenio: z = 0 en la unión cámara-tobera)."""
    import entradas as E
    pts = [(z, r) for z, r, et in E.MOTOR["contorno_acero"] if et == "gas"] + [(E.MOTOR["z_inyector"], E.MOTOR["r_camara"])]
    zz, rr = np.array(pts).T
    orden = np.argsort(zz)
    zz, rr = zz[orden], rr[orden]
    m = (pg["z"] >= zz[0]) & (pg["z"] <= zz[-1])
    r_ent = np.interp(pg["z"][m], zz, rr)
    dr = pg["r"][m] - r_ent
    k = int(np.argmax(np.abs(dr)))
    return dict(dr_max=float(dr[k]), z_dr_max=float(pg["z"][m][k]), dr_p95=float(np.percentile(np.abs(dr), 95)), dr_mediana=float(np.median(np.abs(dr))), z_iny_entradas=float(E.MOTOR["z_inyector"]),
                z_salida_entradas=float(E.MOTOR["z_salida"]), z_garganta_entradas=(E.MOTOR["z_garganta_fin"], E.MOTOR["z_garganta_ini"]))


# ---------------------------------------------------------------------------------------------- papeles sugeridos

PAPELES = {
    "par": "Pared interior (lado gas)",
    "iny": "Entrada · cara del inyector",
    "ori": "Orificio que llega a la cámara",
    "lab": "Exterior y labio de salida",
    "con": "Contacto entre piezas",
    "duc": "Conducto de alimentación (no se simula)",
    "ign": "No toca el gas (ignorar)",
}


def _material_fuera(tramos, z, r):
    """¿Hay material de alguna pieza en el radio > r a la altura z? (cruces de la recta z = cte)."""
    for _, _, P in tramos:
        s0, r0, s1, r1 = P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
        m = ((s0 <= z) & (s1 > z)) | ((s1 <= z) & (s0 > z))
        if m.any():
            rr = r0[m] + (z - s0[m]) * (r1[m] - r0[m]) / (s1[m] - s0[m])
            if np.any(rr > r + 1e-6):
                return True
    return False


def _punto_junto(f, dz, delta=0.05):
    """Punto (z, r) justo afuera de la cara, del lado del vacío."""
    if f.get("transversal"):
        return f["s"] + dz + delta * f["mira"], 0.5 * (f["r_rng"][0] + f["r_rng"][1])
    zm = 0.5 * (f["s_rng"][0] + f["s_rng"][1]) + dz
    rm = 0.5 * (f["r_rng"][0] + f["r_rng"][1])
    return zm, rm + (-delta if f.get("hueco") else delta)


def sugerir_papeles(piezas, pgs, pares, k_iny=None, z_cara=None):
    toca = {}
    for pg in pgs:               # las dos mitades del corte: las caras que el STEP parte en dos cuentan las dos
        for q in pg["quien"]:
            if q:
                toca[q] = toca.get(q, 0) + 1
        for e in pg["escalones"]:
            for k, p in enumerate(piezas):
                for f in p["caras"]:
                    if f.get("transversal") and abs(f["s"] + p["dz"] - e["z"]) < 0.02:
                        sol = min(f["r_rng"][1], e["r1"]) - max(f["r_rng"][0], e["r0"])
                        if sol > 0.02:
                            toca[(k, f["tag"])] = toca.get((k, f["tag"]), 0) + int(sol / 0.01)
    tramos = pgs[0]["tramos"]
    rendija = {}
    for pg in pgs:
        for rd in pg["rendijas"]:
            for q in rd["caras"]:
                rendija[q] = rd
    iny = piezas[k_iny] if k_iny is not None else None
    duct = set()
    if iny is not None:
        for g in iny["agujeros"]:
            for t in g["tramos"]:
                duct.add(t["cara"])
    en_contacto = set()
    for c in pares:
        en_contacto.add(c["a"])
        en_contacto.add(c["b"])
    z_min = min(p["s_rng"][0] + p["dz"] for p in piezas)
    r_ext = max(p["r_max"] for p in piezas)
    for k, p in enumerate(piezas):
        for f in p["caras"]:
            clave = (k, f["tag"])
            papel, porque = "ign", "No la toca el gas ni el aire exterior."
            if k == k_iny and f.get("transversal") and f["mira"] == -1 and abs(f["s"] + p["dz"] - z_cara) < 0.02 and f["r_rng"][0] < 0.3 * p["r_max"]:
                papel, porque = "iny", "Plano transversal del inyector que mira a la cámara y llega cerca del eje."
            elif k == k_iny and f.get("agujero") is not None and f.get("hueco") and abs(p["agujeros"][f["agujero"]]["s_rng"][0] + p["dz"] - z_cara) < 0.05:
                g = p["agujeros"][f["agujero"]]
                papel, porque = "ori", f"Agujero que sale a la cara del inyector (r = {g['r']:.2f} mm, θ = {g['theta']:.0f}°)."
            elif k == k_iny and f.get("coaxial") and f.get("hueco") and f["r_rng"][1] < 0.3 * p["r_max"] and abs(f["s_rng"][0] + p["dz"] - z_cara) < 0.05:
                papel, porque = "ori", "Ánima en el eje que sale a la cara del inyector."
            elif toca.get(clave, 0) * 0.01 > 0.05:
                papel, porque = "par", f"El rayo desde el eje la toca primero en {toca[clave] * 0.01:.1f} mm de largo."
            elif clave in en_contacto:
                papel, porque = "con", "Apoya o ajusta contra otra pieza del ensamble."
            elif clave in rendija:
                rd = rendija[clave]
                papel, porque = "con", f"Fondo de una rendija de {rd['ancho']:.2f} mm entre piezas (asiento de junta): se cierra en el perfil."
            elif f.get("transversal") and f["mira"] == -1 and abs(f["s"] + p["dz"] - z_min) < 0.02:
                papel, porque = "lab", "Cara de salida de la tobera (labio): la ve la pluma."
            elif k == k_iny and (f["tag"] in duct or (f.get("coaxial") and f.get("hueco") and f["r_rng"][1] < 0.3 * p["r_max"])):
                papel, porque = "duc", "Conducto interno de alimentación: no se simula (la entrada se pone en la cara del inyector)."
            elif not _material_fuera(tramos, *_punto_junto(f, p["dz"])):
                papel, porque = "lab", "Superficie exterior: la baña el aire ambiente (y la pluma cerca de la salida)."
            f["papel"], f["porque"] = papel, porque


# ---------------------------------------------------------------------------------------------- descripción legible

def describir(f):
    t = f["tipo"]
    if t == "Plane":
        if f.get("transversal"):
            return f"Plano ⟂ eje · anillo r {f['r_rng'][0]:.2f}–{f['r_rng'][1]:.2f} mm"
        return "Plano (no transversal)"
    if t == "Cylinder":
        if "radio" in f:
            return f"Cilindro {'hueco' if f['hueco'] else 'exterior'} Ø{2 * f['radio']:.2f} mm"
        return "Cilindro fuera del eje (agujero)" if f.get("hueco") else "Cilindro fuera del eje"
    if t == "Cone":
        if "semiangulo" in f:
            return f"Cono {'hueco' if f['hueco'] else 'exterior'} {f['semiangulo']:.0f}° · r {f['r_rng'][0]:.2f}–{f['r_rng'][1]:.2f}"
        return "Cono fuera del eje (punta de broca)"
    if t == "Torus":
        return "Toro (redondeo)"
    return t


def _pieza_json(p, k):
    caras = []
    for f in p["caras"]:
        caras.append(dict(id=f"{k}:{f['tag']}", pieza=k, tag=f["tag"], tipo=f["tipo"], desc=describir(f), area=round(f["area"], 2),
                          z=[round(f["s_rng"][0] + p["dz"], 3), round(f["s_rng"][1] + p["dz"], 3)],
                          r=[round(f["r_rng"][0], 3), round(f["r_rng"][1], 3)],
                          papel=f.get("papel", "ign"), porque=f.get("porque", ""), agujero=f.get("agujero")))
    sec = []
    for clave in ("seccion", "seccion_opuesta"):
        for t in p[clave]["tramos"]:
            P = _rdp(t["sr"], 0.01)
            sgn = 1 if clave == "seccion" else -1
            sec.append(dict(cara=f"{k}:{t['cara']}", lado=sgn, sr=[[round(s + p["dz"], 3), round(r, 3)] for s, r in P]))
    sec_ag = []
    for lado, sc in zip((1, -1), p.get("seccion_agujeros", [])):
        for t in sc["tramos"]:
            P = _rdp(t["sr"], 0.01)
            sec_ag.append(dict(cara=f"{k}:{t['cara']}", lado=lado, sr=[[round(s + p["dz"], 3), round(r, 3)] for s, r in P]))
    return dict(nombre=p["nombre"], archivo=p["archivo"], volumenes=p["volumenes"], n_caras=p["n_caras"], dz=round(p["dz"], 3),
                seccion_agujeros=sec_ag, theta_agujeros=p.get("theta_agujeros"),
                z=[round(p["s_rng"][0] + p["dz"], 3), round(p["s_rng"][1] + p["dz"], 3)], r_max=round(p["r_max"], 3),
                frac_axisimetrica=round(p["frac_axisimetrica"], 4), theta_seccion=p["theta_limpio"],
                agujeros=[dict(id=g["id"], r=round(g["r"], 3), theta=round(g["theta"], 1), angulo_eje=round(g["angulo_eje"], 1),
                               d_min=g["d_min"] and round(g["d_min"], 3), d_max=g["d_max"] and round(g["d_max"], 3),
                               z=[round(g["s_rng"][0] + p["dz"], 3), round(g["s_rng"][1] + p["dz"], 3)],
                               caras=[f"{k}:{t['cara']}" for t in g["tramos"]]) for g in p["agujeros"]],
                caras=caras, seccion=sec)


def pasajes_inyector(p, z_cara):
    """Agujeros del inyector (ejes secundarios y ánima central) y a qué se conectan.

    Dos agujeros paralelos se comunican si sus cilindros se solapan: la distancia entre ejes es menor que la
    suma de radios y sus tramos en z se cruzan. Un agujero llega a la cámara si empieza en la cara.
    """
    pas = []
    # ánima central: cilindros coaxiales huecos con r < 0.3 r_max, contados de la cara hacia arriba
    cen = sorted([f for f in p["caras"] if f.get("coaxial") and f.get("hueco") and f["tipo"] in ("Cylinder", "Cone") and f["r_rng"][1] < 0.3 * p["r_max"]],
                 key=lambda f: f["s_rng"][0])
    if cen:
        cil = [f for f in cen if f["tipo"] == "Cylinder"]
        pas.append(dict(nombre="Ánima central", r=0.0, theta=0.0, d_min=2 * min(f["radio"] for f in cil), d_max=2 * max(f["radio"] for f in cil),
                        z0=cen[0]["s_rng"][0] + p["dz"], z1=max(f["s_rng"][1] for f in cen) + p["dz"],
                        caras=[f["tag"] for f in cen], tramos=[(round(2 * f["radio"], 2), round(f["s_rng"][0] + p["dz"], 2), round(f["s_rng"][1] + p["dz"], 2)) for f in cil]))
    for g in p["agujeros"]:
        if not g["hueco"] or g["angulo_eje"] > 1.0:
            continue
        cil = [t for t in g["tramos"] if t["tipo"] == "Cylinder"]
        pas.append(dict(nombre=f"Agujero r {g['r']:.2f} · θ {g['theta']:.0f}°", r=g["r"], theta=g["theta"], d_min=g["d_min"], d_max=g["d_max"],
                        z0=g["s_rng"][0] + p["dz"], z1=g["s_rng"][1] + p["dz"], caras=[t["cara"] for t in g["tramos"]],
                        tramos=[(round(t["d"], 2), round(t["s_rng"][0] + p["dz"], 2), round(t["s_rng"][1] + p["dz"], 2)) for t in cil]))
    z_top = p["s_rng"][1] + p["dz"]
    # ranuras exteriores coaxiales (cilindro exterior más chico que r_max entre dos planos): posibles manifolds
    ranuras = []
    for f in p["caras"]:
        if f.get("coaxial") and not f.get("hueco") and f["tipo"] == "Cylinder" and f["radio"] < p["r_max"] - 1.0:
            rn = dict(r_in=f["radio"], r_out=p["r_max"], z0=f["s_rng"][0] + p["dz"], z1=f["s_rng"][1] + p["dz"], caras=[f["tag"]])
            igual = [x for x in ranuras if abs(x["r_in"] - rn["r_in"]) < 0.01 and abs(x["z0"] - rn["z0"]) < 0.01]
            if igual:
                igual[0]["caras"].append(f["tag"])
            else:
                ranuras.append(rn)
    for rn in ranuras:
        rn["conecta"] = []
    for a in pas:
        a["a_camara"] = abs(a["z0"] - z_cara) < 0.05
        a["a_cara_superior"] = abs(a["z1"] - z_top) < 0.05
        a["conecta"] = []
        for b in pas:
            if b is a:
                continue
            th = math.radians(a["theta"] - b["theta"])
            dist = math.sqrt(max(0.0, a["r"] ** 2 + b["r"] ** 2 - 2 * a["r"] * b["r"] * math.cos(th)))
            if dist < (a["d_max"] + b["d_max"]) / 2 and min(a["z1"], b["z1"]) > max(a["z0"], b["z0"]):
                a["conecta"].append(b["nombre"])
        for rn in ranuras:
            if a["r"] + a["d_max"] / 2 > rn["r_in"] and a["r"] - a["d_max"] / 2 < rn["r_out"] and min(a["z1"], rn["z1"]) > max(a["z0"], rn["z0"]):
                a["conecta"].append(f"Ranura anular r {rn['r_in']:.2f}–{rn['r_out']:.2f}, z {rn['z0']:.2f}–{rn['z1']:.2f}")
                rn["conecta"].append(a["nombre"])
    return pas, ranuras


def analizar(junta_tubo_tobera=0.0):
    piezas = []
    for archivo, nombre, _ in RECAMARA + [INYECTOR]:
        print(f"leyendo {nombre} …", flush=True)
        piezas.append(leer_pieza(archivo, nombre))
    desde = [d for _, _, d in RECAMARA + [INYECTOR]]
    junta = [0.0, junta_tubo_tobera, 0.0, 0.0]
    ensamblar(piezas, desde, junta)
    k_iny = len(piezas) - 1
    iny = piezas[k_iny]
    caras_cara = [f for f in iny["caras"] if f.get("transversal") and f["mira"] == -1 and f["r_rng"][0] < 0.3 * iny["r_max"]]
    z_cara = min(f["s"] for f in caras_cara) + iny["dz"]
    z_salida = min(p["s_rng"][0] + p["dz"] for p in piezas[:k_iny])
    pg = perfil_gas(piezas, z_cara, z_salida)
    pares = contactos(piezas)
    pg_op = perfil_gas(piezas, z_cara, z_salida, clave="seccion_opuesta")
    sugerir_papeles(piezas, [pg, pg_op], pares, k_iny, z_cara)
    comp = comparar_con_entradas(pg)
    pas, ranuras = pasajes_inyector(iny, z_cara)
    # la ranura que conecta con un puerto es un conducto (posible manifold), no una ranura de O-ring
    for rn in ranuras:
        if rn["conecta"]:
            for t in rn["caras"]:
                f = next(x for x in iny["caras"] if x["tag"] == t)
                f["papel"], f["porque"] = "duc", "Ranura anular conectada a un puerto: probable manifold de alimentación (no se simula)."
            for f in iny["caras"]:
                if f.get("transversal") and rn["r_in"] - 0.01 <= f["r_rng"][0] and abs(f["s"] + iny["dz"] - rn["z0"]) < 0.02 or \
                   f.get("transversal") and rn["r_in"] - 0.01 <= f["r_rng"][0] and abs(f["s"] + iny["dz"] - rn["z1"]) < 0.02:
                    f["papel"], f["porque"] = "duc", "Pared de la ranura anular conectada a un puerto (probable manifold)."
    prof = perfil_simplificado(pg)
    # garganta: radio mínimo del perfil y su tramo recto
    rmin = float(pg["r"].min())
    zt = pg["z"][pg["r"] < rmin + 0.005]
    out = dict(
        piezas=[_pieza_json(p, k) for k, p in enumerate(piezas)],
        z_cara=z_cara, z_salida=z_salida, r_garganta=rmin, z_garganta=[float(zt.min()), float(zt.max())],
        perfil_gas=[[round(z, 3), round(r, 3)] for z, r in prof],
        rendijas=[dict(z0=round(rd["z0"], 3), z1=round(rd["z1"], 3), ancho=round(rd["ancho"], 3), r_fondo=round(rd["r_fondo"], 3),
                       caras=[f"{k}:{t}" for k, t in rd["caras"]]) for rd in pg["rendijas"]],
        contactos=[dict(a=f"{c['a'][0]}:{c['a'][1]}", b=f"{c['b'][0]}:{c['b'][1]}", tipo=c["tipo"],
                        **{k: round(v, 3) for k, v in c.items() if k in ("z", "solape_r", "holgura", "largo")}) for c in pares],
        comparacion_entradas=comp,
        inyector=dict(pasajes=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()} for a in pas],
                      ranuras=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in rn.items()} for rn in ranuras],
                      r_cara=max(f["r_rng"][1] for f in caras_cara)),
        papeles=PAPELES,
        notas=dict(tol_rendija=TOL_RENDIJA, tol_ajuste=TOL_AJUSTE, junta_tubo_tobera=junta_tubo_tobera),
    )
    return out, piezas


def main():
    out, piezas = analizar()
    dest = RAIZ / "results" / "geometria_step.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else o.tolist()))
    print("\n== ensamble (contacto rígido, sin juntas)")
    for p in out["piezas"]:
        print(f"  {p['nombre']:22s} dz {p['dz']:+8.3f} mm   z {p['z'][0]:8.2f} … {p['z'][1]:8.2f}   caras {p['n_caras']:3d}   "
              f"axisimétrica {100 * p['frac_axisimetrica']:.1f} %   agujeros fuera del eje {len(p['agujeros'])}")
    print(f"  cara del inyector z = {out['z_cara']:.3f} mm · salida z = {out['z_salida']:.3f} mm · garganta r = {out['r_garganta']:.3f} "
          f"en z {out['z_garganta'][0]:.2f} … {out['z_garganta'][1]:.2f}")
    print("== rendijas cerradas en el perfil del gas")
    for rd in out["rendijas"]:
        print(f"  z {rd['z0']:.2f} … {rd['z1']:.2f} (ancho {rd['ancho']:.2f} mm, fondo r {rd['r_fondo']:.2f})  caras {rd['caras']}")
    print("== contactos")
    for c in out["contactos"]:
        print("  ", c)
    c = out["comparacion_entradas"]
    print(f"== contra entradas.MOTOR: Δr máx {c['dr_max']:+.3f} mm en z = {c['z_dr_max']:.2f};  cara del inyector {out['z_cara']:.3f} "
          f"(entradas {c['z_iny_entradas']:.3f});  salida {out['z_salida']:.3f} (entradas {c['z_salida_entradas']:.3f})")
    print("== pasajes del inyector")
    for a in out["inyector"]["pasajes"]:
        print(f"  {a['nombre']:26s} Ø {a['d_min']:.2f}–{a['d_max']:.2f}  z {a['z0']:.2f} … {a['z1']:.2f}  a cámara {a['a_camara']}  "
              f"a cara superior {a['a_cara_superior']}  conecta {a['conecta']}")
    print("== papeles sugeridos")
    for p in out["piezas"]:
        cuenta = {}
        for f in p["caras"]:
            cuenta[f["papel"]] = cuenta.get(f["papel"], 0) + 1
        print(f"  {p['nombre']:22s}", cuenta)
    print("guardado", dest)
    return out, piezas


if __name__ == "__main__":
    main()
