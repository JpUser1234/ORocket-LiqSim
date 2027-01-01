"""Servicio geométrico del programa: un STEP cualquiera → caras → tapas → volumen de gas → corte meridiano.

Envuelve src/geometry/modelo.py (que hace lo geométrico) y guarda el estado de la sesión: el modelo gmsh vive en
este proceso, así que todas las llamadas pasan por un candado (gmsh no admite dos hilos a la vez).

Lo que sale hacia el navegador:
  · malla del visor: triángulos agrupados por cara, con los vértices repetidos en cada cara (así cada cara se
    colorea sola y el sombreado no se mezcla en las aristas), en binario base64;
  · aristas del CAD como polilíneas;
  · por cara: tipo, descripción, área, posición respecto del eje principal y si es de revolución.
Las normales de los triángulos se orientan hacia FUERA del material (del sólido o del gas): así el visor puede
pintar distinto el lado de dentro cuando se corta el modelo, y la semilla se pone del lado correcto.
"""
import base64
import json
import math
import pathlib
import sys
import threading

import gmsh
import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "geometry"))
import modelo as Mo  # noqa: E402
import leer_step as L  # noqa: E402
import fusionar as Fu  # noqa: E402

occ = gmsh.model.occ
LIMITE_FUSION_S = 60        # un STEP con varios cuerpos se intenta fusionar este tiempo; si no acaba, se usa sin fusionar


def b64(a, tipo):
    return base64.b64encode(np.ascontiguousarray(a, dtype=tipo).tobytes()).decode("ascii")


def _f(x, n=4):
    return None if x is None else round(float(x), n)


# ------------------------------------------------------------------------------------------- malla del visor

def _orientar(tri, xyz, tag, vol):
    """Voltea los triángulos de la cara `tag` para que su normal salga del volumen `vol`.
    gmsh malla cada cara con un sentido de giro uniforme, así que basta con UN triángulo (el más grande):
    se compara su normal con la de la superficie en su centro y, si p + ε·n cae dentro del volumen, la normal
    apunta hacia dentro y hay que invertirla."""
    if not len(tri):
        return tri
    a, b, c = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    ng = np.cross(b - a, c - a)
    k = int(np.argmax(np.linalg.norm(ng, axis=1)))
    p = (a[k] + b[k] + c[k]) / 3
    n = L._unit(ng[k])
    signo = 1.0
    if vol is not None:
        for eps in (0.02, 0.005, 0.08):
            dentro = gmsh.model.isInside(3, vol, (p + eps * n).tolist()) > 0
            fuera = gmsh.model.isInside(3, vol, (p - eps * n).tolist()) > 0
            if dentro != fuera:
                signo = -1.0 if dentro else 1.0
                break
    return tri if signo > 0 else tri[:, [0, 2, 1]].copy()


def orientar_todas(tri_por_cara, xyz, vol=None):
    """Todas las caras con la normal hacia fuera. La prueba de _orientar puede fallar en una cara más fina que ε, así
    que solo se usa en la cara más grande de cada superficie conexa y de ahí se propaga: en una superficie cerrada y
    bien orientada, la arista que comparten dos caras se recorre en sentidos opuestos."""
    tags = [t for t, T in tri_por_cara.items() if len(T)]
    if not tags:
        return {}
    N = int(max(tri_por_cara[t].max() for t in tags)) + 1
    ar = {t: np.linalg.norm(np.cross(xyz[T[:, 1]] - xyz[T[:, 0]], xyz[T[:, 2]] - xyz[T[:, 0]]), axis=1).sum()
          for t, T in ((t, tri_por_cara[t]) for t in tags)}
    E = np.vstack([np.column_stack([np.concatenate([T[:, i] for i in range(3)]), np.concatenate([T[:, (i + 1) % 3] for i in range(3)]),
                                    np.full(3 * len(T), k)]) for k, T in enumerate(tri_por_cara[t] for t in tags)])
    clave = np.minimum(E[:, 0], E[:, 1]) * N + np.maximum(E[:, 0], E[:, 1])
    o = np.argsort(clave, kind="stable")
    E, clave = E[o], clave[o]
    i = np.flatnonzero(clave[1:] == clave[:-1])
    i = i[E[i, 2] != E[i + 1, 2]]
    vecinas = {}
    for ka, kb, igual in np.unique(np.column_stack([E[i, 2], E[i + 1, 2], E[i, 0] == E[i + 1, 0]]).astype(int), axis=0):
        vecinas.setdefault(ka, {})[kb] = bool(igual)
        vecinas.setdefault(kb, {})[ka] = bool(igual)
    out = {}
    for t in sorted(tags, key=lambda t: -ar[t]):
        if t in out:
            continue
        v = vol
        if v is None:                                   # varios cuerpos: el sólido al que pertenece la cara
            arriba = gmsh.model.getAdjacencies(2, t)[0]
            v = int(arriba[0]) if len(arriba) else None
        T = _orientar(tri_por_cara[t], xyz, t, v)
        volteada = {tags.index(t): T is not tri_por_cara[t]}
        out[t], pila = T, [tags.index(t)]
        while pila:
            a = pila.pop()
            for b, igual in vecinas.get(a, {}).items():
                if tags[b] not in out:
                    volteada[b] = volteada[a] != igual
                    Tb = tri_por_cara[tags[b]]
                    out[tags[b]] = Tb[:, [0, 2, 1]].copy() if volteada[b] else Tb
                    pila.append(b)
    return out


def malla_visor(xyz, tri_por_cara, ids, vol=None):
    """Arma la malla del visor. ids: tag de gmsh → id que verá el usuario (texto)."""
    pos, nor, idx, caras = [], [], [], []
    nv = nt = 0
    bien = orientar_todas(tri_por_cara, xyz, vol)
    for tag in tri_por_cara:
        if tag not in bien:
            continue
        T = bien[tag]
        nod, inv = np.unique(T.ravel(), return_inverse=True)
        P = xyz[nod]
        loc = inv.reshape(-1, 3)
        a, b, c = P[loc[:, 0]], P[loc[:, 1]], P[loc[:, 2]]
        nt_ = np.cross(b - a, c - a)
        N = np.zeros_like(P)
        for k in range(3):
            np.add.at(N, loc[:, k], nt_)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        caras.append(dict(id=ids.get(tag, str(tag)), v0=nv, nv=len(P), t0=nt, nt=len(loc)))
        pos.append(P); nor.append(N); idx.append(loc + nv)
        nv += len(P); nt += len(loc)
    if not caras:
        return dict(pos="", nor="", idx="", caras=[], nv=0, nt=0)
    return dict(pos=b64(np.vstack(pos), "<f4"), nor=b64(np.vstack(nor), "<f4"), idx=b64(np.vstack(idx), "<u4"),
                caras=caras, nv=nv, nt=nt)


def aristas_visor(caras=None):
    """Aristas del CAD como polilíneas: todas, o solo las de `caras` (sin las costuras: la línea donde un cilindro se
    cierra sobre sí mismo no es una arista de la pieza)."""
    curvas = [c for _, c in gmsh.model.getEntities(1)]
    if caras is not None:
        curvas = sorted({abs(c) for t in caras for _, c in gmsh.model.getBoundary([(2, t)], combined=True, oriented=False)})
    out = []
    for c in curvas:
        try:
            (t0,), (t1,) = gmsh.model.getParametrizationBounds(1, c)
        except Exception:
            continue
        n = 1 if gmsh.model.getType(1, c) == "Line" else 48
        P = np.array(gmsh.model.getValue(1, c, list(np.linspace(t0, t1, n + 1)))).reshape(-1, 3)
        out.append(np.round(P, 3).ravel().tolist())
    return out


# ------------------------------------------------------------------------------------------- sesión

class Sesion:
    def __init__(self):
        self.lock = threading.RLock()
        self.ruta = None
        self.divisiones = []
        self.M = None
        self.vol = None
        self.diag = 100.0
        self.ultimo_gas = None
        self.sin_fusionar = False
        self.aviso = lambda msg, fusion=None: None      # obrero.py lo cambia para contar en qué va

    # --------------------------------------------------------------- importar
    def importar(self, ruta, divisiones=(), eje=None, h=None):
        with self.lock:
            L._ini()
            gmsh.clear()
            step = pathlib.Path(ruta)
            ruta = Fu.preparado(step)
            self.aviso(f"leyendo {step.stat().st_size / 1e6:.1f} MB")
            n_arch = Mo.preparar(ruta, "modelo", fusionar=False)
            if not n_arch:
                raise ValueError("el archivo no trae ningún sólido (solo superficies o curvas)")
            if ruta == step and n_arch > 1:             # varios cuerpos: se fusionan aparte, con límite de tiempo
                txt = f"uniendo {n_arch} cuerpos en uno (como mucho {LIMITE_FUSION_S} s)"
                self.aviso(txt)
                ruta = Fu.fusionar(step, LIMITE_FUSION_S, lambda pid: self.aviso(txt, pid))
                self.aviso("leyendo el resultado")
                if ruta != step:
                    gmsh.clear()
                    Mo.preparar(ruta, "modelo", fusionar=False)
            for d in divisiones:
                Mo._dividir(d)
            vols = gmsh.model.getEntities(3)
            # varios sólidos tras fusionar solo quiere decir que no se tocan; sin fusionar, no se puede sacar el gas
            self.sin_fusionar = len(vols) > 1 and ruta != Fu.rutas(step)[0]
            bb = np.array(gmsh.model.getBoundingBox(-1, -1))
            self.diag = float(np.linalg.norm(bb[3:] - bb[:3]))
            if h is None:
                h = float(np.clip(self.diag / 100.0, 0.3, 20.0))
            self.aviso(f"clasificando {len(gmsh.model.getEntities(2))} caras")
            M = Mo.analizar_caras(h_malla=h, rapido=self.sin_fusionar, eje_dado=eje)
            remap = self._remapear(self.M, M) if (self.M is not None and self.ruta == ruta) else None
            self.ruta, self.divisiones, self.M, self.h = ruta, list(divisiones), M, h
            self.vol = vols[0][1] if len(vols) == 1 else None
            self.ultimo_gas = None
            ids = {f["tag"]: str(f["tag"]) for f in M["caras"]}
            vis = malla_visor(M["xyz"], M["tri"], ids, self.vol)
            tipos = {}
            for f in M["caras"]:
                t = Mo.TIPOS.get(f["tipo"], f["tipo"])
                tipos[t] = tipos.get(t, 0) + 1
            return dict(archivo=ruta.name, cuerpos=n_arch, n_solidos=len(vols), n_caras=len(M["caras"]),
                        n_aristas=len(gmsh.model.getEntities(1)), tipos=tipos, bbox=bb.tolist(), diag=self.diag, h=h,
                        visor=vis, aristas=aristas_visor(), divisiones=self.divisiones, remap=remap, sin_fusionar=self.sin_fusionar,
                        **self._respecto_del_eje())

    def _respecto_del_eje(self):
        """Lo que depende del eje elegido: la posición y la descripción de cada cara, el largo y el diámetro. Y los candidatos."""
        M, eje = self.M, self.M["eje"]
        largo = diam = None
        if eje:
            d = M["xyz"] - eje["o"]
            s = d @ eje["a"]
            r = np.hypot(d @ eje["e1"], d @ eje["e2"])
            largo, diam = float(np.ptp(s)), float(2 * r.max())
        cand = [dict(o=np.round(g["c"] - (g["c"] @ g["a"]) * g["a"], 6).tolist(), a=np.round(g["a"], 9).tolist(), frac=g["area"] / M["area"],
                     n=len(g["caras"])) for g in M["ejes"][:12]]
        return dict(largo=largo, diam=diam, caras=[self._cara_json(f) for f in M["caras"]], ejes=cand,
                    eje=None if not eje else dict(o=eje["o"].tolist(), a=eje["a"].tolist(), e1=eje["e1"].tolist(),
                                                   e2=eje["e2"].tolist(), frac=eje["frac_area"]))

    def poner_eje(self, eje):
        """Cambia el eje sin volver a leer el STEP. eje: dict(o, a), o None para el de más área de revolución."""
        with self.lock:
            M = self.M
            gmsh.model.setCurrent("modelo")
            if eje:
                if np.linalg.norm(eje["a"]) < 1e-9:
                    raise ValueError("la dirección del eje no puede ser cero")
                M["eje"] = Mo.eje_por(M["caras"], eje["o"], eje["a"], M["area"])
            elif M["ejes"]:
                M["eje"] = Mo.eje_por(M["caras"], M["ejes"][0]["c"], M["ejes"][0]["a"], M["area"])
            else:
                M["eje"] = None
            if M["eje"]:
                Mo._local(M["caras"], M["eje"], M["xyz"], M["tri"])
            return self._respecto_del_eje()

    @staticmethod
    def _remapear(M0, M1):
        """Ids viejos → ids nuevos tras volver a importar (al dividir una cara, gmsh renumera).
        Una cara que no cambió conserva tipo, área y su punto de muestra; la que se partió pasa a las piezas
        nuevas que caen dentro de su caja y en su mismo plano."""
        nuevas = list(M1["caras"])
        usadas, out = set(), {}
        for f in M0["caras"]:
            for g in nuevas:
                if g["tag"] in usadas or g["tipo"] != f["tipo"]:
                    continue
                if np.linalg.norm(g["p"] - f["p"]) < 1e-4 and abs(g["area"] - f["area"]) < 1e-4 * max(1.0, f["area"]):
                    out[str(f["tag"])] = [str(g["tag"])]
                    usadas.add(g["tag"])
                    break
        for f in M0["caras"]:
            if str(f["tag"]) in out:
                continue
            b = f["bbox"]
            piezas = [str(g["tag"]) for g in nuevas if g["tag"] not in usadas and g["tipo"] == f["tipo"]
                      and np.all(g["bbox"][:3] >= b[:3] - 1e-3) and np.all(g["bbox"][3:] <= b[3:] + 1e-3)
                      and abs((g["p"] - f["p"]) @ f["n"]) < 1e-3]
            out[str(f["tag"])] = piezas
        return out

    def _cara_json(self, f):
        rasgo = None
        if f.get("r_eje") is not None and f.get("hueco"):
            rasgo = dict(r=f["r_eje"], th=f["th_eje"], d=2 * f["radio"])
        return dict(id=str(f["tag"]), tipo=Mo.TIPOS.get(f["tipo"], f["tipo"]), desc=f.get("desc", Mo.TIPOS.get(f["tipo"], f["tipo"])),
                    area=_f(f["area"]), perim=_f(f["perimetro"]), s=[_f(x) for x in f.get("s_rng", (0, 0))],
                    r=[_f(x) for x in f.get("r_rng", (0, 0))], th=_f(f.get("theta", 0), 2), axisim=bool(f.get("axisim")),
                    transversal=bool(f.get("transversal")), coaxial=bool(f.get("coaxial")), hueco=f.get("hueco"),
                    radio=_f(f.get("radio")), tang=str(f["grupo_tang"]), vecinas=[str(v) for v in f["vecinas"]],
                    rasgo=rasgo, rev=None if "a" not in f else dict(o=np.round(f["c"], 6).tolist(), a=np.round(f["a"], 9).tolist()), p=np.round(f["p"], 4).tolist(), n=np.round(f["n"], 5).tolist())

    def _cara(self, cid):
        return next(f for f in self.M["caras"] if str(f["tag"]) == str(cid))

    # --------------------------------------------------------------- bordes circulares (para tapas)
    def bordes(self, cid):
        with self.lock:
            gmsh.model.setCurrent("modelo")
            f = self._cara(cid)
            eje = self.M["eje"]
            out = []
            for c in f["aristas"]:
                ci = Mo._circulo(c)
                if ci is None:
                    continue
                cc, n, r = ci
                if eje is not None and n @ eje["a"] < 0:
                    n = -n
                s = float((cc - eje["o"]) @ eje["a"]) if eje is not None else None
                ya = any(np.linalg.norm(np.array(o["centro"]) - cc) < 1e-4 and abs(o["radio"] - r) < 1e-4 for o in out)
                if not ya:
                    out.append(dict(arista=c, centro=np.round(cc, 6).tolist(), normal=np.round(n, 8).tolist(), radio=round(float(r), 6),
                                    s=_f(s), d=round(2 * float(r), 4), cara=str(cid)))
            out.sort(key=lambda o: (o["s"] if o["s"] is not None else 0))
            return out

    # --------------------------------------------------------------- semilla: punto del lado del gas
    def semilla(self, cid, punto=None, eps=0.3):
        with self.lock:
            gmsh.model.setCurrent("modelo")
            f = self._cara(cid)
            p = np.array(punto, float) if punto is not None else f["p"]
            q = np.array(gmsh.model.getClosestPoint(2, f["tag"], p.tolist())[0])
            uv = gmsh.model.getParametrization(2, f["tag"], q.tolist())
            n = L._unit(gmsh.model.getNormal(f["tag"], uv))
            cands = [q + eps * n, q - eps * n]
            fuera = [c for c in cands if not any(gmsh.model.isInside(3, v, c.tolist()) for _, v in gmsh.model.getEntities(3))]
            if len(fuera) == 1:
                return fuera[0].tolist()
            return cands[0].tolist()

    # --------------------------------------------------------------- volumen de gas
    def gas(self, semilla, tapas, recinto=None, seccion=True, corte=None):
        """semilla: punto 3D; tapas: [{id, centro, normal, radio}]; recinto: {largo, radio, desde (id de tapa)} o None.
        corte: None = medio corte para el 2D axisimétrico; {theta, desfase} = corte plano entero, sin suponer simetría.

        El gas del motor siempre se cierra con todas sus tapas. El recinto, si lo hay, es un segundo volumen pegado a la
        boca: el visor los recibe por separado (`visor`, `visor_rec`) y los solvers como uno solo."""
        with self.lock:
            if self.sin_fusionar:
                raise ValueError(f"los cuerpos de este archivo no se pudieron fusionar en {LIMITE_FUSION_S} s (casi siempre "
                                 "son roscas modeladas): el gas se saca restando el sólido y esa resta tampoco termina. "
                                 "Exporta el modelo sin las hélices de las roscas (cilindros lisos) y vuelve a importarlo")
            M = self.M
            eje = M["eje"]
            tps = [dict(centro=np.array(t["centro"], float), normal=np.array(t["normal"], float), radio=float(t["radio"]), id=t["id"])
                   for t in tapas]
            rec = boca = None
            if recinto and recinto.get("on"):
                k = next((i for i, t in enumerate(tps) if t["id"] == recinto.get("desde")), None)
                if k is None:
                    raise ValueError("el recinto necesita la tapa de la boca de salida (que queda abierta)")
                c, n = tps[k]["centro"], L._unit(tps[k]["normal"])
                boca = "tapa:" + tps[k]["id"]
                rec = dict(boca=k, largo=float(recinto["largo"]), radio=float(recinto["radio"]),
                           hacia=-n if (np.array(semilla) - c) @ n > 0 else n)      # hacia el lado contrario a la semilla
            for m in list(gmsh.model.list()):
                if m == "gas":
                    gmsh.model.setCurrent("gas"); gmsh.model.remove()
            self.aviso("restando el sólido y buscando el hueco de la semilla")
            G = Mo.extraer_gas(self.ruta, self.divisiones, tps, semilla, recinto=rec, mallar=True, h_malla=self.h)
            if G.get("fuga") is None and "error" in G:
                gmsh.model.setCurrent("modelo")
                return dict(estado="sin_gas", error=G["error"], n_trozos=G["n_trozos"])
            if G["fuga"]:
                gmsh.model.setCurrent("gas"); gmsh.model.remove(); gmsh.model.setCurrent("modelo")
                return dict(estado="fuga", n_trozos=G["n_trozos"], volumen=G["volumen"])
            self.aviso("reconociendo cada cara del gas")
            ident = Mo.identificar(G["caras"], G["xyz"], G["tri"], M["caras"], tps)
            ids = {}
            for tag, v in ident.items():
                if v is not None and v.startswith("tapa:"):
                    v = "tapa:" + tps[int(v.split(":")[1])]["id"]
                ids[tag] = v or ("recinto" if rec else f"g{tag}")
            gmsh.model.setCurrent("gas")
            de = {f["tag"]: f["de"] for f in G["caras"]}
            tri_m = {t: T for t, T in G["tri"].items() if de[t] in ("motor", "boca")}
            tri_a = {t: T for t, T in G["tri"].items() if de[t] in ("aire", "boca")}
            vis = malla_visor(G["xyz"], tri_m, ids, G["vol_tag"])
            caras = [dict(tag=f["tag"], id=ids[f["tag"]], area=_f(f["area"]), tipo=f["tipo"], de=f["de"]) for f in G["caras"]]
            contorno = [c for c in caras if c["de"] != "boca"]          # la boca abierta no es un borde del gas
            moj = {}
            for c in contorno:
                moj[c["id"]] = moj.get(c["id"], 0.0) + c["area"]
            out = dict(estado="recinto" if rec else "cerrado", volumen=G["volumen"], volumen_recinto=G["volumen_aire"], boca=boca,
                       n_trozos=G["n_trozos"], caras=caras, mojadas={k: round(v, 4) for k, v in moj.items()}, visor=vis,
                       aristas=aristas_visor([t for t in tri_m]), area=round(sum(moj.values()), 3))
            if rec:
                out["visor_rec"] = malla_visor(G["xyz"], tri_a, ids, G["vols_aire"][0])
                out["aristas_rec"] = aristas_visor([t for t in tri_a if de[t] == "aire"])
                P = G["xyz"][np.unique(np.vstack([T for T in tri_a.values() if len(T)]))]
                out["bbox_rec"] = np.concatenate([P.min(0), P.max(0)]).tolist()
            # superficie del gas para el mallador 3D (triángulos con el id de cada cara)
            out["_superficie"] = dict(xyz=G["xyz"], tri={t: T for t, T in G["tri"].items() if de[t] != "boca"}, ids=ids)
            # rasgos fuera del eje que el gas ve: agujeros abiertos al gas
            rasgos = []
            for cid in moj:
                if cid.isdigit():
                    f = self._cara(cid)
                    if f.get("r_eje") is not None and f.get("hueco") and f.get("r_eje", 0) > 1e-3:
                        rasgos.append(dict(id=cid, r=f["r_eje"], th=f["th_eje"], d=2 * f["radio"]))
            out["rasgos"] = rasgos
            if seccion and eje is not None:
                ext = (rec["largo"] + rec["radio"] + 2) if rec else 0.0
                s_rng = (min(f["s_rng"][0] for f in M["caras"]) - ext, max(f["s_rng"][1] for f in M["caras"]) + ext)
                r_max = max(f["r_rng"][1] for f in M["caras"]) + (rec["radio"] if rec else 0)
                th = self._theta_libre(rasgos) if corte is None else float(corte.get("theta") or 0.0)
                kw = {} if corte is None else dict(plano=True, desfase=float(corte.get("desfase") or 0.0))
                if corte is not None and rec:
                    r_max += rec["largo"]                   # con un eje elegido a mano, el recinto puede salir de lado
                try:
                    sec = Mo.seccion_gas(G["vol_tag"], eje, th, ids, s_rng, r_max, **kw)
                    if not sec["tramos"]:
                        raise ValueError("el plano no pasa por el gas" if corte else "el corte salió vacío")
                    pf = Mo.perfil(sec) if corte is None and any(t["id"] != "eje" for t in sec["tramos"]) else None
                    bol = Mo.bolsillos(sec, pf) if pf is not None else []
                    tramos = list(sec["tramos"])
                    for v in G["vols_aire"]:
                        tramos += Mo.seccion_gas(v, eje, th, ids, s_rng, r_max, **kw)["tramos"]
                    # la boca aparece en los dos cortes y no es un borde: al quitarla, los dos polígonos quedan unidos
                    tramos = [t for t in tramos if t["id"] != boca]
                    out["seccion"] = dict(theta=th, tramos=[dict(id=t["id"], sr=np.round(t["sr"], 4).tolist()) for t in tramos],
                                          perfil=None if pf is None else _rdp_perfil(pf),
                                          rendijas=[] if pf is None else pf["rendijas"], bolsillos=bol, s_rng=list(s_rng))
                    if corte is not None:
                        # la profundidad por defecto: la que da al corte el volumen de gas del motor de verdad
                        out["seccion"]["plano"] = dict(theta=th, desfase=kw["desfase"], area=sec["area"], prof_auto=G["volumen"] / sec["area"])
                except Exception as e:  # el corte puede fallar en geometrías raras: el 3D sigue disponible
                    out["seccion"] = dict(error=str(e))
            gmsh.model.remove()
            gmsh.model.setCurrent("modelo")
            self.ultimo_gas = out
            return out

    def _theta_libre(self, rasgos):
        """Ángulo del corte meridiano lejos de los agujeros fuera del eje (si el corte pasa por uno, lo atraviesa)."""
        if not rasgos:
            return 37.5
        ths = sorted(r["th"] for r in rasgos)
        ths2 = ths + [ths[0] + 360]
        i = int(np.argmax(np.diff(ths2)))
        return float((ths2[i] + ths2[i + 1]) / 2 % 360)


def _rdp_perfil(pf):
    pts = np.column_stack([pf["z"], pf["r"]])
    simp = L._rdp(pts, 0.005) if hasattr(L, "_rdp") else pts[::20]
    return np.round(np.asarray(simp), 4).tolist()

