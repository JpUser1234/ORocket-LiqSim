"""Modelo genérico de un motor a partir de UN archivo STEP cualquiera.

No reconoce piezas ni adivina qué es cada cara: el usuario decide. El programa solo hace lo geométrico.

1. Importar. Un STEP con uno o varios cuerpos; si son varios se fusionan en un sólido. De cada cara se guarda
   su tipo (plano, cilindro, cono, toro, B-spline…), área, vecinas y si es de revolución (y en torno a qué eje).
   Eje de una cara de revolución: todas sus rectas normales pasan por el eje. Con tres puntos a la misma altura,
   las diferencias de normales n₁−n₂ y n₂−n₃ son perpendiculares al eje, así que su producto cruz da la dirección;
   el punto del eje es el más cercano (mínimos cuadrados) a las tres rectas normales.

2. Dividir caras (opcional). Imprime un anillo o un círculo sobre una cara plana para usarlo como parche de entrada
   cuando el CAD no trae los orificios.

3. Tapas. El usuario cierra cada abertura eligiendo una cara cilíndrica o cónica y uno de sus extremos: la tapa es el
   disco que llena ese borde circular.

4. Volumen de gas (lo que en ANSYS sería el "volumen negativo", sin pedírselo al usuario):
       gas = (caja que envuelve al sólido) − sólido, partido por las tapas,
   y de los trozos se queda el que contiene la semilla: un punto junto a una cara de la cavidad, del lado al que
   apunta su normal (las normales del STEP salen del material, así que apuntan al gas). Si ese trozo llega a la caja,
   hay una fuga: queda una abertura sin tapar.

5. Contornos. Cada cara del gas viene de una cara del sólido (pared) o de una tapa. Se reconoce cuál comparando
   posiciones; el usuario agrupa caras y le da una condición a cada grupo.

6. Modos. Si el gas es de revolución, su corte meridiano da el perfil r_pared(z) que usan 2D y cuña. Los rasgos
   fuera del eje (agujeros) deciden qué cuñas valen: girar 360°/k tiene que dejarlos donde estaban.
"""
import json
import math
import pathlib
import sys
import time

import gmsh
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import leer_step as L  # noqa: E402  (solo utilidades geométricas: ejes de revolución, teselado, RDP)

RAIZ = L.RAIZ
DEMO = RAIZ / "cad" / "demo" / "motor_demo_fusionado.step"
occ = gmsh.model.occ
COS_TANG = math.cos(math.radians(12.0))     # dos caras vecinas son "tangentes" si sus normales difieren < 12°
TIPOS = {"Plane": "Plano", "Cylinder": "Cilindro", "Cone": "Cono", "Torus": "Toro", "Sphere": "Esfera",
         "BSplineSurface": "B-spline", "BezierSurface": "Bézier", "SurfaceOfRevolution": "Revolución", "SurfaceOfExtrusion": "Extrusión"}


# ------------------------------------------------------------------------------------------- importar

def preparar(ruta, nombre, fusionar=True, divisiones=()):
    """Modelo gmsh nuevo con el STEP importado, fusionado y con las caras divididas. Devuelve nº de cuerpos del archivo."""
    L._ini()
    gmsh.model.add(nombre)
    gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-4)
    occ.importShapes(str(ruta))
    occ.synchronize()
    vols = gmsh.model.getEntities(3)
    n = len(vols)
    if fusionar and n > 1 and pathlib.Path(ruta).suffix.lower() != ".brep":     # un .brep ya pasó por fusionar.py
        occ.fuse(vols[:1], vols[1:])
        occ.synchronize()
    for d in divisiones:
        _dividir(d)
    return n


def _dividir(d):
    """Imprime un anillo (r_in > 0) o un disco sobre el plano de una cara: la cara queda partida en dos."""
    c, n = d["centro"], d["normal"]
    sup = occ.addDisk(*c, d["r_out"], d["r_out"], zAxis=list(n))
    if d.get("r_in", 0) > 0:
        hueco = occ.addDisk(*c, d["r_in"], d["r_in"], zAxis=list(n))
        res, _ = occ.cut([(2, sup)], [(2, hueco)])
        sup = res[0][1]
    occ.fragment(occ.getEntities(3), [(2, sup)])
    occ.synchronize()
    # superficies sueltas (fuera del sólido) se borran
    libres = [(2, t) for _, t in gmsh.model.getEntities(2) if not len(gmsh.model.getAdjacencies(2, t)[0])]
    if libres:
        occ.remove(libres, recursive=True)
        occ.synchronize()


def _circulo(c):
    """(centro, normal, radio) si la curva es un arco de circunferencia, si no None."""
    if gmsh.model.getType(1, c) not in ("Circle", "Ellipse", "BSplineCurve", "BezierCurve"):
        return None
    (t0,), (t1,) = gmsh.model.getParametrizationBounds(1, c)
    # fracciones 0, ¼, ½, ¾ del recorrido: en una circunferencia completa el principio y el final coinciden
    P = np.array(gmsh.model.getValue(1, c, list(t0 + (t1 - t0) * np.array([0.0, 0.25, 0.5, 0.75])))).reshape(-1, 3)
    a, b, q = P[0], P[1], P[2]
    n = np.cross(b - a, q - a)
    if np.linalg.norm(n) < 1e-9:
        return None
    n = L._unit(n)
    # circuncentro de a, b, q
    ab, aq = b - a, q - a
    w = np.cross(ab, aq)
    cc = a + (np.cross(w, ab) * (aq @ aq) + np.cross(aq, w) * (ab @ ab)) / (2 * (w @ w))
    r = np.linalg.norm(a - cc)
    if np.max(np.abs(np.linalg.norm(P - cc, axis=1) - r)) > 1e-3 * max(1.0, r):
        return None
    return cc, n, r


def _grilla(tag, n=5):
    (u0, v0), (u1, v1) = gmsh.model.getParametrizationBounds(2, tag)
    us = u0 + (u1 - u0) * np.linspace(0.1, 0.9, n)
    vs = v0 + (v1 - v0) * np.linspace(0.1, 0.9, n)
    uv = np.array([(u, v) for u in us for v in vs])
    P = np.array(gmsh.model.getValue(2, tag, uv.ravel().tolist())).reshape(n, n, 3)
    N = np.array(gmsh.model.getNormal(tag, uv.ravel().tolist())).reshape(n, n, 3)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    return P, N


def _eje_rev(P, N):
    """Eje de una superficie de revolución a partir de una grilla de puntos y normales, o None.

    En un paralelo (los puntos a una misma altura) las normales forman un cono de direcciones en torno al eje, así que
    sus diferencias son perpendiculares a él: a ∝ (n₁−n₂)×(n₂−n₃). No se sabe cuál de los dos parámetros recorre el
    paralelo, así que se prueban filas y columnas; vale el que hace que TODAS las rectas normales corten el eje.
    """
    for PP, NN in ((P, N), (P.transpose(1, 0, 2), N.transpose(1, 0, 2))):
        for j, (i1, i2, i3) in ((j, t) for j in (2, 1, 3) for t in ((0, 1, 2), (0, 2, 4), (1, 2, 3), (0, 1, 3))):
            # varias ternas: si el parámetro da más de una vuelta, dos muestras pueden caer en el mismo punto
            n1, n2, n3 = NN[i1, j], NN[i2, j], NN[i3, j]
            a = np.cross(n1 - n2, n2 - n3)
            if np.linalg.norm(a) < 1e-6:
                continue
            a = L._unit(a)
            c = L._recta_normal_comun(list(PP[:, j]), list(NN[:, j]))
            # comprobación: cada recta normal de la grilla tiene que pasar por el eje (c, a)
            err = 0.0
            for p, n in zip(PP.reshape(-1, 3), NN.reshape(-1, 3)):
                w = np.cross(a, n)
                if np.linalg.norm(w) < 1e-9:
                    err = max(err, np.linalg.norm(np.cross(p - c, a)))
                else:
                    err = max(err, abs((p - c) @ w) / np.linalg.norm(w))
            escala = max(1.0, float(np.max(np.linalg.norm(np.cross(PP.reshape(-1, 3) - c, a), axis=1))))
            if err < 2e-3 * escala:
                if a[np.argmax(np.abs(a))] < 0:
                    a = -a
                return c, a
    return None


def _clasificar(tag):
    """Tipo por la forma, no por la etiqueta del CAD (muchos exportan todo como B-spline)."""
    cad = gmsh.model.getType(2, tag)
    P, N = _grilla(tag)
    n0 = N[2, 2]
    if np.all(np.abs(N.reshape(-1, 3) @ n0) > 0.99999):
        return "Plane", None
    e = _eje_rev(P, N)
    if e is None:
        return cad.replace(" surface", "Surface").replace(" ", ""), None
    c, a = e
    d = P.reshape(-1, 3) - c
    s = d @ a
    r = np.linalg.norm(d - np.outer(s, a), axis=1)
    if np.ptp(r) < 1e-4 * max(1.0, r.mean()):
        return "Cylinder", e
    A = np.column_stack([s, np.ones_like(s)])
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    if np.max(np.abs(A @ coef - r)) < 1e-4 * max(1.0, r.mean()):
        return "Cone", e
    if cad == "Torus":
        return "Torus", e
    return "SurfaceOfRevolution", e


def _caras_base():
    out = []
    for _, t in gmsh.model.getEntities(2):
        tipo, e = _clasificar(t)
        P, N = L._muestras(t, fr_u=(0.5,))
        f = dict(tag=t, tipo=tipo, tipo_cad=gmsh.model.getType(2, t), area=occ.getMass(2, t), p=P[0], n=N[0],
                 bbox=np.array(gmsh.model.getBoundingBox(2, t)))
        if e is not None:
            f["c"], f["a"] = e
        out.append(f)
    return out


def eje_por(caras, o, a, area_tot):
    """Eje por el punto o con la dirección a. El origen de s es el punto del eje más cercano al origen del CAD."""
    o, a = np.array(o, float), L._unit(np.array(a, float))
    e1, e2 = L._marco(a)
    area = float(sum(f["area"] for f in caras if "a" in f and L._misma_recta(o, a, f["c"], f["a"])))
    return dict(o=o - (o @ a) * a, a=a, e1=e1, e2=e2, frac_area=area / area_tot)


def analizar_caras(h_malla=2.0, rapido=False, eje_dado=None):
    """Caras del modelo actual: tipo, área, vecinas, tangentes, eje de revolución, teselado.
    eje_dado: dict(o, a) elegido por el usuario; sin él, el eje es la recta con más área de revolución."""
    caras = _caras_base()
    por_tag = {f["tag"]: f for f in caras}
    aristas = {}
    for f in caras:
        cs = sorted({abs(c) for _, c in gmsh.model.getBoundary([(2, f["tag"])], oriented=False)})
        f["aristas"] = cs
        f["perimetro"] = float(sum(occ.getMass(1, c) for c in cs))
        for c in cs:
            aristas.setdefault(c, []).append(f["tag"])
    # vecinas y tangencia: normales de las dos caras en el punto medio de la arista común
    padre = {f["tag"]: f["tag"] for f in caras}

    def raiz(t):
        while padre[t] != t:
            padre[t] = padre[padre[t]]
            t = padre[t]
        return t
    for f in caras:
        f["vecinas"] = set()
    for c, fs in aristas.items():
        if len(fs) != 2:
            continue
        a, b = fs
        por_tag[a]["vecinas"].add(b); por_tag[b]["vecinas"].add(a)
        (t0,), (t1,) = gmsh.model.getParametrizationBounds(1, c)
        pm = gmsh.model.getValue(1, c, [0.5 * (t0 + t1)])
        ns = []
        for t in fs:
            uv = gmsh.model.getParametrization(2, t, pm)
            ns.append(L._unit(gmsh.model.getNormal(t, uv)))
        if ns[0] @ ns[1] > COS_TANG:
            padre[raiz(a)] = raiz(b)
    for f in caras:
        f["vecinas"] = sorted(f["vecinas"])
        f["grupo_tang"] = raiz(f["tag"])
    # eje principal: la recta con más área de revolución
    grupos = []
    for f in caras:
        if "a" not in f:
            continue
        for g in grupos:
            if L._misma_recta(g["c"], g["a"], f["c"], f["a"]):
                g["caras"].append(f); g["area"] += f["area"]
                break
        else:
            grupos.append(dict(c=f["c"], a=f["a"], caras=[f], area=f["area"]))
    grupos.sort(key=lambda g: -g["area"])
    area_tot = float(sum(f["area"] for f in caras))
    eje = None
    if grupos:
        g = grupos[0]
        a = g["a"]
        o = g["c"] - (g["c"] @ a) * a
        e1, e2 = L._marco(a)
        eje = dict(o=o, a=a, e1=e1, e2=e2, frac_area=g["area"] / area_tot)
    if eje_dado:
        eje = eje_por(caras, eje_dado["o"], eje_dado["a"], area_tot)
    xyz, tri = L._mallar_superficie(h_malla, rapido=rapido)
    for f in caras:
        nod = np.unique(tri[f["tag"]].ravel()) if len(tri[f["tag"]]) else np.array([], int)
        f["nodos"] = xyz[nod] if len(nod) else np.zeros((0, 3))
    if eje:
        _local(caras, eje, xyz, tri)
    return dict(caras=caras, eje=eje, ejes=grupos, area=area_tot, xyz=xyz, tri=tri)


def _local(caras, eje, xyz, tri):
    """Coordenadas (s, r, θ) respecto del eje principal y descripción legible de cada cara."""
    o, a, e1, e2 = eje["o"], eje["a"], eje["e1"], eje["e2"]
    d = xyz - o
    S, R = d @ a, np.hypot(d @ e1, d @ e2)
    for f in caras:
        for k in ("r_eje", "th_eje", "ang_eje"):          # de otro eje, si se cambió
            f.pop(k, None)
        nod = np.unique(tri[f["tag"]].ravel()) if len(tri[f["tag"]]) else None
        if nod is not None and len(nod):
            f["s_rng"] = (float(S[nod].min()), float(S[nod].max()))
            f["r_rng"] = (float(R[nod].min()), float(R[nod].max()))
        else:
            dp = f["p"] - o
            f["s_rng"] = (float(dp @ a),) * 2
            f["r_rng"] = (float(np.hypot(dp @ e1, dp @ e2)),) * 2
        dp = f["p"] - o
        f["theta"] = math.degrees(math.atan2(dp @ e2, dp @ e1)) % 360.0
        f["coaxial"] = bool("a" in f and L._misma_recta(f["c"], f["a"], o, a))
        f["transversal"] = bool(f["tipo"] == "Plane" and abs(f["n"] @ a) > 0.999)
        if "a" in f:
            dd = f["p"] - f["c"]
            rad = dd - (dd @ f["a"]) * f["a"]
            f["radio"] = float(np.linalg.norm(rad))
            f["hueco"] = bool(f["n"] @ L._unit(rad) < 0)      # normal hacia el eje propio: el gas está del lado del eje
            if f["tipo"] == "Cone":
                f["semiangulo"] = math.degrees(math.asin(min(1.0, abs(f["n"] @ f["a"]))))
            if not f["coaxial"]:
                dc = (f["c"] - o) - ((f["c"] - o) @ a) * a
                f["r_eje"] = float(np.linalg.norm(dc))
                f["th_eje"] = math.degrees(math.atan2(dc @ e2, dc @ e1)) % 360.0
                f["ang_eje"] = math.degrees(math.acos(min(1.0, abs(f["a"] @ a))))
        f["axisim"] = bool(f["coaxial"] or (f["transversal"] and _plano_centrado(f, o, a)))
        f["desc"] = describir(f)


def _plano_centrado(f, o, a):
    """Un plano ⟂ eje es de revolución si sus bordes son circunferencias centradas en el eje."""
    for c in f["aristas"]:
        ci = _circulo(c)
        if ci is None:
            return False
        cc = ci[0]
        if np.linalg.norm(np.cross(cc - o, a)) > 0.05:
            return False
    return True


def describir(f):
    t = TIPOS.get(f["tipo"], f["tipo"])
    if f["tipo"] == "Plane":
        if f.get("transversal"):
            r0, r1 = f["r_rng"]
            return f"Plano ⟂ eje · {'disco' if r0 < 0.05 else 'anillo'} r {r0:.2f}–{r1:.2f}" + ("" if f["axisim"] else " · con agujeros")
        return "Plano oblicuo"
    if f["tipo"] in ("Cylinder", "Cone") and "radio" in f:
        lado = "interior" if f["hueco"] else "exterior"
        if f["tipo"] == "Cylinder":
            base = f"Cilindro {lado} Ø{2 * f['radio']:.2f}"
        else:
            base = f"Cono {lado} {f['semiangulo']:.0f}° · r {f['r_rng'][0]:.2f}–{f['r_rng'][1]:.2f}"
        if f["coaxial"]:
            return base
        return base + f" · fuera del eje (r {f['r_eje']:.2f}, θ {f['th_eje']:.0f}°)"
    if f["tipo"] == "Torus":
        return "Toro (redondeo)" + ("" if f.get("coaxial") else " fuera del eje")
    return t


# ------------------------------------------------------------------------------------------- tapas

def tapa_desde_cara(caras, tag, extremo, eje):
    """Disco que llena el borde circular de la cara `tag` en su extremo 'min' o 'max' (a lo largo del eje principal)."""
    f = next(c for c in caras if c["tag"] == tag)
    circ = []
    for c in f["aristas"]:
        ci = _circulo(c)
        if ci is not None:
            circ.append(ci)
    if not circ:
        raise ValueError(f"la cara {tag} no tiene bordes circulares")
    s = [(cc - eje["o"]) @ eje["a"] for cc, _, _ in circ]
    cc, n, r = circ[int(np.argmin(s) if extremo == "min" else np.argmax(s))]
    if n @ eje["a"] < 0:
        n = -n
    return dict(centro=cc, normal=n, radio=float(r), cara=tag, extremo=extremo)


# ------------------------------------------------------------------------------------------- volumen de gas

def extraer_gas(ruta, divisiones, tapas, semilla, margen=5.0, recinto=None, mallar=False, h_malla=2.0):
    """gas del motor = caja − sólido, partido por TODAS las tapas; el trozo que contiene la semilla.

    Con `recinto` = {boca: índice de la tapa de salida, hacia: vector unitario hacia fuera, largo, radio} se añade el
    aire de un cilindro que empieza en la boca: cilindro − sólido − gas del motor. Los dos volúmenes comparten el disco
    de la boca, que por eso no es un contorno: el gas lo atraviesa. El aire que rodea al motor por fuera no entra: si
    entrara, llegaría por detrás a las demás tapas y dejarían de separar nada.

    Devuelve dict con fuga/volumen/caras. Cada cara lleva `de` = 'motor' | 'aire' | 'boca'."""
    preparar(ruta, "gas", divisiones=divisiones)
    sol = gmsh.model.getEntities(3)
    x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
    caja = occ.addBox(x0 - margen, y0 - margen, z0 - margen, x1 - x0 + 2 * margen, y1 - y0 + 2 * margen, z1 - z0 + 2 * margen)
    env = [(3, caja)]
    fl, _ = occ.cut(env, sol, removeTool=not recinto)
    discos = [(2, occ.addDisk(*t["centro"], t["radio"], t["radio"], zAxis=list(t["normal"]))) for t in tapas]
    if discos:
        fl, _ = occ.fragment(fl, discos)
    occ.synchronize()
    trozos = [t for d, t in fl if d == 3]
    # la caja envolvente, sin contar el sólido (que con recinto sigue en el modelo, pero está dentro de ella)
    bb_env = np.array(gmsh.model.getBoundingBox(-1, -1))
    gas = [t for t in trozos if gmsh.model.isInside(3, t, list(map(float, semilla)))]
    out = dict(n_trozos=len(trozos))
    if not gas:
        out.update(fuga=None, error="la semilla no cae en ningún trozo de gas")
        gmsh.model.remove()
        return out
    g = gas[0]
    bb = np.array(gmsh.model.getBoundingBox(3, g))
    out.update(fuga=bool(np.any(np.abs(bb - bb_env) < 1e-6)), volumen=float(occ.getMass(3, g)), volumen_aire=0.0)
    aire = []
    if recinto and not out["fuga"]:
        sobra = [(3, t) for t in trozos if t != g]
        if sobra:
            occ.remove(sobra, recursive=True)
        boca = tapas[recinto["boca"]]
        c, hacia = np.asarray(boca["centro"], float), L._unit(recinto["hacia"])
        cil = occ.addCylinder(*c, *(hacia * recinto["largo"]), recinto["radio"])
        ai, _ = occ.cut([(3, cil)], sol)
        ai, _ = occ.cut(ai, [(3, g)], removeTool=False)
        _, mapa = occ.fragment([(3, g)], ai)                # los dos lados de la boca comparten la misma cara
        occ.synchronize()
        g = next(t for d, t in mapa[0] if d == 3)
        de_g = {abs(t) for _, t in gmsh.model.getBoundary([(3, g)], oriented=False)}
        for t in sorted({t for m in mapa[1:] for d, t in m if d == 3} - {g}):
            if de_g & {abs(k) for _, k in gmsh.model.getBoundary([(3, t)], oriented=False)}:
                aire.append(t)                              # los trozos de cilindro que no tocan la boca no cuentan
        if not aire:
            gmsh.model.remove()
            out.update(fuga=None, error="el recinto no toca la boca: revisa qué tapa es la salida")
            return out
        out["volumen_aire"] = float(sum(occ.getMass(3, t) for t in aire))
    caras_g = [abs(t) for _, t in gmsh.model.getBoundary([(3, g)], oriented=False)]
    caras_a = [abs(t) for v in aire for _, t in gmsh.model.getBoundary([(3, v)], oriented=False)]
    comunes = set(caras_g) & set(caras_a)
    out["caras"] = []
    for t in dict.fromkeys(caras_g + caras_a):
        P, N = L._muestras(t, fr_u=(0.5,))
        out["caras"].append(dict(tag=t, tipo=gmsh.model.getType(2, t), area=float(occ.getMass(2, t)),
                                 de="boca" if t in comunes else "motor" if t in caras_g else "aire",
                                 bbox=np.array(gmsh.model.getBoundingBox(2, t)), p=P[0], n=N[0]))
    if mallar:
        # solo el gas (y el aire del recinto): se borra lo demás y se tesela
        otros = [(3, t) for _, t in gmsh.model.getEntities(3) if t != g and t not in aire]
        if otros:
            occ.remove(otros, recursive=True)
            occ.synchronize()
        xyz, tri = L._mallar_superficie(h_malla)
        out["xyz"], out["tri"] = xyz, {f["tag"]: tri.get(f["tag"], np.zeros((0, 3), int)) for f in out["caras"]}
        out["vol_tag"], out["vols_aire"] = g, aire
    else:
        gmsh.model.remove()
    return out


def _cara_que_contiene(p, caras):
    """Cara del sólido que contiene a p. La distancia a la superficie SIN recortar no basta (las caras coplanares o
    las dos mitades de un cilindro dan 0 todas): se exige además que p caiga dentro de la cara recortada."""
    cand = []
    for f in caras:
        b = f["bbox"]
        if np.any(p < b[:3] - 0.05) or np.any(p > b[3:] + 0.05):
            continue
        q = np.array(gmsh.model.getClosestPoint(2, f["tag"], p.tolist())[0])
        d = np.linalg.norm(q - p)
        if d < 0.1:                         # el centroide de un triángulo queda a una flecha de la superficie curva
            cand.append((d, f, q))
    if not cand:
        return None
    dmin = min(c[0] for c in cand)
    cand = [(d, f, q) for d, f, q in cand if d < dmin + 0.02]
    dentro = [f for d, f, q in cand if gmsh.model.isInside(2, f["tag"], q.tolist())]
    if len(dentro) == 1:
        return dentro[0]["tag"]
    pool = dentro or [f for d, f, q in cand]
    return min(pool, key=lambda f: np.min(np.linalg.norm(f["nodos"] - p, axis=1)) if len(f["nodos"]) else 1e9)["tag"]


def identificar(caras_gas, xyz, tri, caras_sol, tapas, modelo_sol="modelo"):
    """Cada cara del gas → 'tapa:i' o el tag de la cara del sólido que la contiene."""
    modelo = gmsh.model.getCurrent()
    # punto representativo de cada cara del gas: centroide del triángulo más grande de su teselado
    pts = {}
    for f in caras_gas:
        T = tri.get(f["tag"])
        if T is None or not len(T):
            pts[f["tag"]] = f["p"]
            continue
        A = np.linalg.norm(np.cross(xyz[T[:, 1]] - xyz[T[:, 0]], xyz[T[:, 2]] - xyz[T[:, 0]]), axis=1)
        k = int(np.argmax(A))
        pts[f["tag"]] = xyz[T[k]].mean(0)
    gmsh.model.setCurrent(modelo_sol)
    ident = {}
    for f in caras_gas:
        p = pts[f["tag"]]
        hit = None
        if f["tipo"] == "Plane":
            for i, t in enumerate(tapas):
                if abs((p - t["centro"]) @ t["normal"]) < 1e-3 and np.linalg.norm(p - t["centro"]) <= t["radio"] + 1e-3:
                    hit = f"tapa:{i}"
                    break
        if hit is None:
            tag = _cara_que_contiene(p, caras_sol)
            hit = str(tag) if tag is not None else None
        ident[f["tag"]] = hit
    gmsh.model.setCurrent(modelo)
    return ident


def seccion_gas(vol_tag, eje, theta, ident, s_rng, r_max, plano=False, desfase=0.0):
    """Corte meridiano del gas en el semiplano θ: tramos (s, r) con el id de la cara de cada uno.
    plano: corta con el plano entero (los dos lados del eje, r con signo), corrido `desfase` mm hacia su normal a × e_r."""
    o, a, e1, e2 = eje["o"], eje["a"], eje["e1"], eje["e2"]
    er = math.cos(math.radians(theta)) * e1 + math.sin(math.radians(theta)) * e2
    o = o + desfase * np.cross(a, er)
    r_min = -(r_max + 1) if plano else 0
    cp = occ.copy([(3, vol_tag)])
    s0, s1 = s_rng
    pts = [o + s * a + r * er for s, r in ((s0 - 1, r_min), (s1 + 1, r_min), (s1 + 1, r_max + 1), (s0 - 1, r_max + 1))]
    pt = [occ.addPoint(*p) for p in pts]
    ln = [occ.addLine(pt[i], pt[(i + 1) % 4]) for i in range(4)]
    sup = occ.addPlaneSurface([occ.addCurveLoop(ln)])
    res, _ = occ.intersect(cp, [(2, sup)], removeObject=True, removeTool=True)
    occ.synchronize()
    caras_gas = [dict(tag=abs(t), bbox=np.array(gmsh.model.getBoundingBox(2, abs(t))), nodos=np.zeros((0, 3)))
                 for _, t in gmsh.model.getBoundary([(3, vol_tag)], oriented=False)]
    tramos = []
    for dim, st in res:
        if dim != 2:
            continue
        for _, c in gmsh.model.getBoundary([(2, st)], oriented=False):
            c = abs(c)
            (t0,), (t1,) = gmsh.model.getParametrizationBounds(1, c)
            n = 2 if gmsh.model.getType(1, c) == "Line" else 24
            P = np.array(gmsh.model.getValue(1, c, list(np.linspace(t0, t1, n + 1)))).reshape(-1, 3)
            mid = np.array(gmsh.model.getValue(1, c, [0.5 * (t0 + t1)]))
            d = P - o
            sr = np.column_stack([d @ a, d @ er])
            dm = mid - o
            if not plano and abs(dm @ er) < 1e-6 and np.linalg.norm(np.cross(dm, a)) < 1e-6:
                tramos.append(dict(id="eje", sr=sr))
                continue
            # cara del gas que contiene el punto medio. Varias caras coplanares (un anillo y el disco que lo rodea)
            # están todas a distancia 0 de su plano: entre las más cercanas gana la que contiene al punto recortada
            cand = []
            for f in caras_gas:
                b = f["bbox"]
                if np.any(mid < b[:3] - 0.05) or np.any(mid > b[3:] + 0.05):
                    continue
                q = np.array(gmsh.model.getClosestPoint(2, f["tag"], mid.tolist())[0])
                cand.append((float(np.linalg.norm(q - mid)), f["tag"], q))
            mejor = None
            if cand:
                dmin = min(c[0] for c in cand)
                cerca = [c for c in cand if c[0] < dmin + 1e-4]
                dentro = [c for c in cerca if gmsh.model.isInside(2, c[1], c[2].tolist())]
                mejor = (dentro or cerca)[0][1]
            tramos.append(dict(id=ident.get(mejor) if mejor else None, sr=sr))
    area = float(sum(occ.getMass(2, t) for d, t in res if d == 2))
    ents = [e for e in res]
    if ents:
        occ.remove(ents, recursive=True)
        occ.synchronize()
    return dict(theta=theta, tramos=tramos, area=area)


def perfil(sec, ds=0.01, tol_rendija=1.0):
    """r_pared(z): primer borde del gas que toca un rayo radial desde el eje; rendijas < tol se cierran."""
    tr = [t for t in sec["tramos"] if t["id"] != "eje"]
    s_all = np.concatenate([t["sr"][:, 0] for t in tr])
    z = np.arange(s_all.min() + ds / 2, s_all.max(), ds)
    r = np.full(len(z), np.inf)
    quien = [None] * len(z)
    for t in tr:
        P = t["sr"]
        for i in range(len(P) - 1):
            (sa, ra), (sb, rb) = P[i], P[i + 1]
            lo, hi = sorted((sa, sb))
            if hi - lo < 1e-9:
                continue
            m = (z >= lo) & (z < hi)
            if not m.any():
                continue
            rr = ra + (z[m] - sa) * (rb - ra) / (sb - sa)
            idx = np.where(m)[0]
            mejor = rr < r[idx]
            r[idx[mejor]] = rr[mejor]
            for q in idx[mejor]:
                quien[q] = t["id"]
    ok = np.isfinite(r)
    z, r = z[ok], r[ok]
    quien = [q for q, k in zip(quien, ok) if k]
    rendijas = []
    dr = np.diff(r)
    sube = np.where(dr > 0.3)[0] + 1
    baja = np.where(dr < -0.3)[0] + 1
    for u in sube:
        dd = baja[baja > u]
        if not len(dd):
            continue
        d = int(dd[0])
        ancho = (d - u) * ds
        if ancho < tol_rendija:
            rendijas.append(dict(z0=float(z[u]), z1=float(z[d - 1]), ancho=float(ancho), r_fondo=float(np.max(r[u:d])),
                                 prof=float(np.max(r[u:d]) - max(r[u - 1], r[d]))))
            r[u:d] = np.linspace(r[u - 1], r[d], d - u + 2)[1:-1]
    return dict(z=z, r=r, quien=quien, rendijas=rendijas)


def bolsillos(sec, pf, paso=0.02):
    """Zonas del corte de gas que el rayo radial no ve (detrás de una pared): huecos finos que en 3D sí existen."""
    from matplotlib.path import Path as MPath
    tr = [t["sr"] for t in sec["tramos"]]
    s_all = np.concatenate([t[:, 0] for t in tr]); r_all = np.concatenate([t[:, 1] for t in tr])
    zs = np.arange(s_all.min(), s_all.max(), paso)
    rs = np.arange(0, r_all.max() + paso, paso)
    Z, Rr = np.meshgrid(zs, rs, indexing="ij")
    pts = np.column_stack([Z.ravel(), Rr.ravel()])
    lazos = _lazos(tr)
    dentro = np.zeros(len(pts), bool)
    for lz in lazos:
        dentro ^= MPath(lz).contains_points(pts)
    dentro = dentro.reshape(Z.shape)
    rp = np.interp(zs, pf["z"], pf["r"], left=0, right=0)
    oculto = dentro & (Rr > rp[:, None] + 2 * paso)
    lab, n = ndimage.label(oculto)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 20:
            continue
        iz, ir = np.where(m)
        # espesor: el lado corto de la zona, medido como área / largo mayor
        largo = max(np.ptp(zs[iz]), np.ptp(rs[ir])) + paso
        esp = m.sum() * paso * paso / largo
        out.append(dict(z0=float(zs[iz].min()), z1=float(zs[iz].max()), r0=float(rs[ir].min()), r1=float(rs[ir].max()),
                        espesor=float(esp), area=float(m.sum() * paso * paso)))
    return sorted(out, key=lambda b: b["espesor"])


def _lazos(tramos, tol=0.02):
    rest = [list(map(tuple, t)) for t in tramos]
    lazos = []
    while rest:
        cur = rest.pop(0)
        ok = True
        while ok and rest:
            ok = False
            for i, t in enumerate(rest):
                if math.dist(t[0], cur[-1]) < tol:
                    cur += t[1:]; rest.pop(i); ok = True; break
                if math.dist(t[-1], cur[-1]) < tol:
                    cur += t[::-1][1:]; rest.pop(i); ok = True; break
        lazos.append(np.array(cur))
    return lazos


# ------------------------------------------------------------------------------------------- simetría

def periodicidad(rasgos, tol_r=0.05, tol_th=0.5):
    """Mayor k tal que girar 360°/k deja cada rasgo fuera del eje sobre otro igual. Sin rasgos: None (revolución)."""
    if not rasgos:
        return None
    n = len(rasgos)
    for k in range(n, 0, -1):
        if n % k:
            continue
        ok = True
        for f in rasgos:
            th = (f["th"] + 360.0 / k) % 360.0
            if not any(abs(g["r"] - f["r"]) < tol_r and abs(g["d"] - f["d"]) < tol_r
                       and min(abs(g["th"] - th), 360 - abs(g["th"] - th)) < tol_th for g in rasgos):
                ok = False
                break
        if ok:
            return k
    return 1


# ------------------------------------------------------------------------------------------- demo

def demo():
    """El motor de prueba con las decisiones que tomaría un usuario: tapas, parche de combustible y semilla."""
    t0 = time.time()
    ruta = DEMO
    n_arch = preparar(ruta, "modelo_crudo")
    M0 = analizar_caras()
    eje = M0["eje"]
    o, a = eje["o"], eje["a"]
    caras0 = M0["caras"]

    lista = caras0

    def buscar(cond):
        return [f for f in lista if cond(f)]

    # cara del inyector: plano ⟂ eje que mira hacia la salida (normal −a) y es el más grande con r_max ≈ radio de cámara
    planos = buscar(lambda f: f["transversal"] and f["n"] @ a < -0.99)
    cara_iny = max([f for f in planos if f["r_rng"][0] < 5 and f["r_rng"][1] > 20], key=lambda f: f["area"])
    s_iny = cara_iny["s_rng"][0]
    divisiones = [dict(centro=(o + s_iny * a).tolist(), normal=(-a).tolist(), r_in=20.0, r_out=21.0, cara=cara_iny["tag"],
                       nombre="parche anular r 20–21")]
    gmsh.model.remove()
    print(f"cara del inyector a s = {s_iny:.3f} · preparando modelo con el parche …")

    preparar(ruta, "modelo", divisiones=divisiones)
    M = analizar_caras()
    caras = M["caras"]
    lista = caras
    print(f"{len(caras)} caras · eje con {100 * M['eje']['frac_area']:.0f} % del área · {time.time() - t0:.1f} s")
    s_min = min(f["s_rng"][0] for f in caras); s_max = max(f["s_rng"][1] for f in caras)

    # tapas que pondría el usuario, eligiendo una cara y un extremo:
    #   salida: el cono divergente, extremo de abajo; entrada de oxidante: el ánima grande del puerto central, arriba;
    #   toma de presión: el agujero fuera del eje, extremo que da a la cámara (queda a ras de la cara: pared)
    cono_div = min(buscar(lambda f: f["tipo"] == "Cone" and f.get("coaxial") and f.get("hueco")), key=lambda f: f["s_rng"][0])
    puerto = max(buscar(lambda f: f["tipo"] == "Cylinder" and f.get("coaxial") and f.get("hueco") and f["s_rng"][1] > s_max - 0.01),
                 key=lambda f: f["radio"])
    toma = min(buscar(lambda f: f["tipo"] == "Cylinder" and not f.get("coaxial") and f.get("hueco") and abs(f["s_rng"][0] - s_iny) < 0.05),
               key=lambda f: f["radio"])
    tapas = [dict(tapa_desde_cara(caras, cono_div["tag"], "min", M["eje"]), nombre="Boca de la tobera"),
             dict(tapa_desde_cara(caras, puerto["tag"], "max", M["eje"]), nombre="Entrada del puerto central"),
             dict(tapa_desde_cara(caras, toma["tag"], "min", M["eje"]), nombre="Agujero fuera del eje (a ras)")]
    for t in tapas:
        print(f"  tapa {t['nombre']}: Ø{2 * t['radio']:.2f} en s = {(t['centro'] - o) @ a:.2f}")
    # semilla: junto a la pared de la cámara (cilindro interior Ø50.8), del lado de su normal
    pared = max(buscar(lambda f: f["tipo"] == "Cylinder" and f.get("coaxial") and f.get("hueco") and abs(2 * f["radio"] - 50.8) < 0.1),
                key=lambda f: f["area"])
    semilla = pared["p"] + 0.5 * pared["n"]
    print(f"  semilla junto a la cara {pared['tag']} ({pared['desc']})")

    # fugas: todas las combinaciones de tapas
    combos = {}
    for m in range(8):
        act = [i for i in range(3) if m >> i & 1]
        r = extraer_gas(ruta, divisiones, [tapas[i] for i in act], semilla)
        combos["".join(str(i) for i in act)] = dict(fuga=r["fuga"], volumen=r.get("volumen"))
        print(f"  tapas {act}: {'FUGA' if r['fuga'] else 'cerrado'} · {r.get('volumen', 0) / 1000:.1f} cm³")
        gmsh.model.setCurrent("modelo")
    # pluma: la boca queda abierta y el gas sigue por un cilindro de aire aguas abajo
    rec = dict(boca=0, hacia=(-a).tolist(), largo=120.0, radio=60.0)
    rp = extraer_gas(ruta, divisiones, tapas, semilla, recinto=rec)
    rp["volumen"] = rp.get("volumen", 0) + rp.get("volumen_aire", 0)
    gmsh.model.setCurrent("modelo")
    print(f"  con recinto exterior: {rp.get('volumen', 0) / 1000:.1f} cm³")

    # gas cerrado, teselado e identificado
    G = extraer_gas(ruta, divisiones, tapas, semilla, mallar=True)
    ident = identificar(G["caras"], G["xyz"], G["tri"], caras, tapas)
    gmsh.model.setCurrent("gas")
    sec = seccion_gas(G["vol_tag"], M["eje"], 37.5, ident, (s_min, s_max), max(f["r_rng"][1] for f in caras))
    sec_op = seccion_gas(G["vol_tag"], M["eje"], 217.5, ident, (s_min, s_max), max(f["r_rng"][1] for f in caras))
    pf = perfil(sec)
    bols = bolsillos(sec, pf)
    print(f"gas: {G['volumen'] / 1000:.1f} cm³ · {len(G['caras'])} caras · perfil {len(pf['z'])} muestras · "
          f"{len(pf['rendijas'])} rendija(s) cerrada(s) · {len(bols)} bolsillo(s) · {time.time() - t0:.1f} s")
    return dict(ruta=ruta, n_arch=n_arch, M=M, divisiones=divisiones, tapas=tapas, semilla=semilla, pared_semilla=pared["tag"],
                combos=combos, recinto=dict(rec, volumen=rp.get("volumen")), G=G, ident=ident, sec=sec, sec_op=sec_op,
                perfil=pf, bolsillos=bols)


def _num(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def a_json(D):
    """Lo que necesita la interfaz: caras (del sólido y tapas), gas, combinaciones de tapas, corte y perfil."""
    M = D["M"]
    eje = M["eje"]
    o, a = eje["o"], eje["a"]
    mojadas = {}
    for f in D["G"]["caras"]:
        i = D["ident"].get(f["tag"])
        if i is not None:
            mojadas[i] = mojadas.get(i, 0.0) + f["area"]
    caras = []
    tipos = {}
    for f in M["caras"]:
        tipos[TIPOS.get(f["tipo"], f["tipo"])] = tipos.get(TIPOS.get(f["tipo"], f["tipo"]), 0) + 1
        caras.append(dict(id=str(f["tag"]), tipo=TIPOS.get(f["tipo"], f["tipo"]), desc=f["desc"], area=f["area"],
                          perim=f["perimetro"], s=f["s_rng"], r=f["r_rng"], th=f["theta"], axisim=f["axisim"], transversal=f["transversal"],
                          tang=str(f["grupo_tang"]), mojada=str(f["tag"]) in mojadas, area_mojada=mojadas.get(str(f["tag"]), 0.0),
                          rasgo=(dict(r=f["r_eje"], th=f["th_eje"], d=2 * f["radio"]) if not f["coaxial"] and "r_eje" in f else None)))
    tapas = []
    for i, t in enumerate(D["tapas"]):
        dc = t["centro"] - o
        r_c = float(np.linalg.norm(dc - (dc @ a) * a))
        th_c = math.degrees(math.atan2(dc @ eje["e2"], dc @ eje["e1"])) % 360.0 if r_c > 0.05 else 0.0
        tapas.append(dict(id=f"tapa:{i}", nombre=t["nombre"], d=2 * t["radio"], s=float(dc @ a), r_centro=r_c, th=th_c,
                          area=math.pi * t["radio"] ** 2, perim=2 * math.pi * t["radio"], cara=str(t["cara"]), extremo=t["extremo"],
                          axisim=r_c < 0.05, mojada=True))
    sec = [dict(id=t["id"], sr=np.round(t["sr"], 3).tolist()) for t in D["sec"]["tramos"]]
    sec_op = [dict(id=t["id"], sr=np.round(t["sr"], 3).tolist()) for t in D["sec_op"]["tramos"]]
    pf = D["perfil"]
    simp = L._rdp(np.column_stack([pf["z"], pf["r"]]), 0.004)
    rasgos = [c["rasgo"] for c in caras if c["mojada"] and c["rasgo"]]
    # un rasgo por agujero (varias caras del mismo agujero comparten r, θ)
    uni = []
    for rg in rasgos:
        if not any(abs(u["r"] - rg["r"]) < 0.05 and abs(u["th"] - rg["th"]) < 0.5 for u in uni):
            uni.append(rg)
    area_moj = sum(f["area"] for f in D["G"]["caras"])
    area_axi = sum(c["area_mojada"] for c in caras if c["axisim"]) + sum(t["area"] for t in tapas if t["axisim"])
    return dict(
        archivo=D["ruta"].name, cuerpos_archivo=D["n_arch"], n_caras=len(caras), tipos=tipos,
        n_aristas=len({c for f in M["caras"] for c in f["aristas"]}),
        largo=float(max(c["s"][1] for c in caras) - min(c["s"][0] for c in caras)), diam=float(2 * max(c["r"][1] for c in caras)),
        eje=dict(dir=a.tolist(), frac=eje["frac_area"]), caras=caras, tapas=tapas, divisiones=[dict(nombre=d["nombre"], cara=str(d["cara"]),
        r_in=d["r_in"], r_out=d["r_out"]) for d in D["divisiones"]],
        semilla=str(D["pared_semilla"]), combos=D["combos"], recinto=dict(largo=120.0, radio=60.0, volumen=D["recinto"]["volumen"]),
        gas=dict(volumen=D["G"]["volumen"], area=area_moj, n_caras=len(D["G"]["caras"]), frac_axisim=area_axi / area_moj,
                 rasgos=uni, k=periodicidad(uni)),
        seccion=sec, seccion_op=sec_op, perfil=np.round(simp, 3).tolist(), rendijas=pf["rendijas"], bolsillos=D["bolsillos"],
        s_rng=[float(pf["z"].min()), float(pf["z"].max())])


def main():
    D = demo()
    J = a_json(D)
    (RAIZ / "resultados").mkdir(exist_ok=True)
    (RAIZ / "resultados" / "geometria_modelo.json").write_text(json.dumps(J, ensure_ascii=False, default=_num))
    print("escrito resultados/geometria_modelo.json")
    return D


if __name__ == "__main__":
    main()
