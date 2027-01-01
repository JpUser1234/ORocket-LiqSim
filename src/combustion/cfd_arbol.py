"""El solver 3D sobre la malla de cubos de distinto tamaño (src/combustion/arbol.py). Se usa solo: cfd_general_3d.py lo llama cuando la
malla 3D del proyecto es adaptativa. La física es la misma (cfd_general_3d.fisica); aquí está lo que cambia con el tamaño.

Balance de una celda
    d(U·V)/dt = −Σ F·A: cada celda con su volumen h³ y cada cara con su área (la de la celda más fina que toca).

Reconstrucción donde cambia el tamaño
    El flujo en una cara se calcula con el estado de cada lado EN la cara, no en el centro de la celda: W_cara = W + pendiente·(h/2). La
    pendiente sale de las vecinas: (W_vecina − W)/distancia, y la distancia entre centros ya no es h: es 1.5·h_fina (hacia una más gruesa)
    o 0.75·h_gruesa (hacia las finas). Además el centro de una celda gruesa no queda enfrente del de su vecina fina, sino corrido
    ±h_gruesa/4 a lo largo de la cara; ese corrimiento se compensa con las pendientes de la gruesa en esas dos direcciones. Así un campo
    lineal se reproduce exacto aunque cambie el tamaño, y una onda no rebota en el cambio.

Pared (celdas cortadas; la geometría, en src/app/cortes.py)
    La celda que toca la pared trae su volumen de gas y la abertura de cada cara. Por la pared no pasa masa ni energía; empuja con su presión a lo
    largo de su normal verdadera: F = −p_w·S, con S el vector que cierra las áreas de la celda. Así un gas que gira pegado a una pared redonda solo
    siente empuje hacia el eje, y nada lo frena. p_w = p + ρc·u_n: si el gas va contra la pared (u_n > 0) la presión sube lo que da una onda de sonido.
    Las rebanadas chicas comparten estado con una vecina (`raiz`): se suman sus balances y se dividen entre el volumen de las dos.
    Junto a la pared la pendiente sale del lado que tiene vecina, y se usa un limitador que recorta menos (MC): con 8 celdas en el diámetro se
    conserva el 64 % del giro por vuelta, contra 52 % con minmod.

Paso de tiempo
    Δt = CFL·mín[ h/(|u| + |v| + |w| + 3c) ] con el h de cada celda: una celda fina con gas frío (c ≈ 250 m/s en un conducto) permite pasos
    más largos que una con gas quemado (c ≈ 1000 m/s). Se recalcula en cada paso.

Malla que sigue al flujo (Adaptador)
    Cada cierto número de pasos se mide cuánto cambian ρ, p y las mezclas de una celda a la siguiente. Donde el salto es grande la celda
    se parte en 8; donde ya no hay nada que resolver, las 8 hermanas se vuelven a juntar. Partir reparte lo que había (con la pendiente
    limitada, que suma cero) y juntar promedia: la masa, el momento y la energía no cambian. Nunca queda más gruesa que la malla hecha
    a partir del CAD, y los pedazos de una cara de pared heredan su cara del CAD.
"""
import json
import math

import numpy as np
import jax
import jax.numpy as jnp

import arbol as A
import cfd_general as G2
import cfd_general_3d as G3
import gotas as GO

NV = G3.NV
CORTE = ("vf", "ap", "raiz", "pc", "ptag", "pcad")      # lo que la malla guarda de sus celdas cortadas


# ------------------------------------------------------------------------------------------- la malla
def armar(nivel, ijk, lo, h, H0, n, tag, normales, de_cad, cont, of, eje, T_amb=G2.T_AMB, cen=None, F=None, corte=None):
    """Tablas de la malla (todo en SI). tag, normales, de_cad: de cada cara de borde, en el orden en que las da arbol.caras()."""
    nivel, ijk = np.asarray(nivel).astype(np.int8), np.asarray(ijk).astype(np.int64)
    F = F or A.caras(nivel, ijk)
    dirs, hc = A.tablas(nivel, ijk, H0, F)
    if corte is not None:                                        # celdas cortadas: a cada cara, solo su parte abierta
        i = np.cumsum([0] + [len(C["L"]) for C in F])
        for d, D in enumerate(dirs):
            D["entera"], D["A"] = D["A"], D["A"] * corte["ap"][i[d]:i[d + 1]]
    K = len(cont)
    cod = np.array([0] + [G3.CODIGO.get(c["t"], 1) for c in cont])
    area, area_p = np.zeros(K + 1), np.zeros(K + 1)
    cual = np.concatenate([np.full(int(((D["L"] < 0) | (D["R"] < 0)).sum()), d) for d, D in enumerate(dirs)])
    pos_b, a_b = [], []
    for d, D in enumerate(dirs):
        b = D["borde"] = np.flatnonzero((D["L"] < 0) | (D["R"] < 0))
        m = cual == d
        D["tag"] = t = np.maximum(tag[m].astype(int), 1)
        D["lado"] = lado = np.where(D["L"][b] < 0, 1.0, -1.0)
        e = np.zeros((len(b), 3)); e[:, d] = lado
        nr = normales[m].astype(float)
        nr = np.where(np.abs(np.linalg.norm(nr, axis=1, keepdims=True) - 1) < 1e-3, nr, e)
        D["n_in"] = nr = nr * np.where((nr * e).sum(1, keepdims=True) < 0, -1.0, 1.0)
        D["peso"] = peso = np.abs((nr * e).sum(1))
        D["de_cad"] = de_cad[m]
        D["pos"] = D.pop("xf")[b]
        np.add.at(area, t, D["A"][b]); np.add.at(area_p, t, peso * D["A"][b])
        D["Ab"] = (D["entera"] if corte is not None else D["A"])[b]
        pos_b.append(D["pos"]); a_b.append(D["Ab"])
    if cen is None:                                              # centro de cada cara del CAD, medido en la malla
        q, x, a = de_cad, np.concatenate(pos_b), np.concatenate(a_b)
        cen = np.stack([np.bincount(q, weights=x[:, i] * a) for i in range(3)], 1) / np.maximum(np.bincount(q, weights=a), 1e-30)[:, None]
    for D in dirs:
        D["cen"] = cen[D["de_cad"]]
    G3.parametros(dirs, cont, cod, area_p, of, h, eje, T_amb)
    V, CP = hc ** 3, None
    if corte is not None:
        V = V * corte["vf"]
        S = A.cierre(F, [D["A"] for D in dirs], len(nivel))      # hacia afuera; lo que falta para cerrar es la pared
        c = np.asarray(corte["pc"], int)
        m = np.linalg.norm(S[:, c], axis=0)
        t = np.maximum(np.asarray(corte["ptag"], int), 1)
        np.add.at(area, t, m); np.add.at(area_p, t, m)
        r = np.asarray(corte["raiz"], int)
        q = np.flatnonzero(r != np.arange(len(r)))
        CP = dict(corte, S=S[:, c], c=c, tag=t, n=(S[:, c] / np.maximum(m, 1e-30)).T, Am=m, fs=q, fd=r[q], Vg=np.bincount(r, weights=V, minlength=len(r))[r])
    return dict(arbol=True, corte=CP, h=h, H0=H0, n=np.asarray(n), N=len(nivel), nivel=nivel, ijk=ijk, lo=lo, hc=hc, V=V, x=lo + (ijk + 0.5) * hc[:, None], ind=A.Indice(nivel, ijk),
                dirs=dirs, cont=cont, K=K, cod=cod, area=area, area_p=area_p, eje=eje, of=of, cen=cen, T_amb=T_amb)


def cargar(D, cont, of):
    """D: malla_3d.npz de una malla adaptativa (o la malla.npz que guarda una corrida)."""
    lo = D["lo"] * 1e-3
    eje = (D["eje"][0] * 1e-3 - lo, D["eje"][1]) if len(D["eje"]) else None
    M = armar(D["nivel"], D["ijk"], lo, float(D["h"]) * 1e-3, float(D["H0"]) * 1e-3, D["n"], D["tag"], D["normales"], D["de_cad"], cont, of, eje,
              corte={k: D[k] for k in CORTE} if "vf" in D else None)
    M["disco"] = {k: D[k] for k in ("nombres", "eje", "contornos")}
    return M


def a_disco(M):
    """La malla tal como está ahora, en el mismo formato en que la guarda el mallador."""
    return dict(arbol=1, lo=M["lo"] * 1e3, h=M["h"] * 1e3, H0=M["H0"] * 1e3, n=M["n"], nivel=M["nivel"], ijk=M["ijk"].astype(np.int32), tag=np.concatenate([D["tag"] for D in M["dirs"]]).astype(np.int16),
                normales=np.concatenate([D["n_in"] for D in M["dirs"]]).astype(np.float32), de_cad=np.concatenate([D["de_cad"] for D in M["dirs"]]), **M["disco"],
                **({k: M["corte"][k] for k in CORTE} if M.get("corte") else {}))


def fundir(M, U):
    """Deja a cada rebanada con el mismo estado que la celda con la que está fundida: el promedio por volumen de las dos (no se pierde nada)."""
    C = M.get("corte")
    if not C or not len(C["fs"]):
        return U
    U, N = np.array(U), M["N"]
    s, d, V = C["fs"], C["fd"], M["V"]
    W = U[:, :N] * V
    for k in range(len(U)):
        W[k] += np.bincount(d, weights=W[k][s], minlength=N)
    g = np.unique(d)
    U[:, g] = W[:, g] / C["Vg"][g]
    U[:, s] = U[:, d]
    return U


def buscar(M, x):
    """Celda que contiene cada punto x (m, desde la esquina de la malla), o −1."""
    return M["ind"].punto(x, M["H0"])


def paredes(M, carpeta, con_q, con_r, motor):
    """Lo mismo que paredes_3d de cfd_general_3d, con el lado de cada celda."""
    C = {k: [] for k in ("c", "n", "A", "tag", "pos")}
    for D in M["dirs"]:
        i = D["borde"]
        c = np.maximum(D["L"][i], D["R"][i])
        ok = (con_q | con_r)[D["tag"]] & motor[c]
        for k, v in (("c", c), ("n", D["n_in"]), ("A", D["A"][i] * D["peso"]), ("tag", D["tag"]), ("pos", D["pos"])):
            C[k].append(v[ok])
    P = {k: np.concatenate(v) for k, v in C.items()}
    x = M["x"] - M["lo"]
    if M.get("corte"):                                                          # una por celda cortada, con la pared de verdad
        K = M["corte"]
        ok = (con_q | con_r)[K["tag"]] & motor[K["c"]] & (K["Am"] > 1e-9 * M["hc"][K["c"]] ** 2)
        P = dict(c=K["c"][ok], n=K["n"][ok], A=K["Am"][ok], tag=K["tag"][ok], pos=(x[K["c"]] - 0.5 * M["hc"][K["c"], None] * K["n"])[ok])
    c = P["c"]
    m = buscar(M, x[c] + P["n"] * M["hc"][c, None])                             # una celda más adentro que la de la pared
    P["m"] = np.where((m >= 0) & motor[m], m, c)
    if M["eje"] is not None:
        s = (x - M["eje"][0]) @ M["eje"][1]
        b = np.floor((s - s.min()) / M["h"]).astype(int)
        P["D"] = np.sqrt(4 / np.pi / M["h"] * np.maximum(np.bincount(b, weights=motor * M["V"], minlength=b.max() + 1), M["h"] ** 3))[b[c]]
    else:
        P["D"] = np.full(len(c), 4 * (motor * M["V"]).sum() / P["A"].sum())
    P.update(q=con_q[P["tag"]], roz=con_r[P["tag"]], Tw=G2.t_pared(carpeta, M["cont"], P["tag"], (P["pos"] + M["lo"]) * 1e3, None))
    return P


# ------------------------------------------------------------------------------------------- de la malla a arreglos de JAX
def medidas(M):
    """Cuántas cosas de cada tipo hay (para reservar espacio cuando la malla cambia durante la corrida)."""
    t = dict(N=M["N"], P=len(M["pared"]["c"]) if M.get("pared") is not None else 0)
    if M.get("corte"):
        t["W"], t["fus"] = len(M["corte"]["c"]), len(M["corte"]["fs"])
    for d, D in enumerate(M["dirs"]):
        t[f"F{d}"], t[f"b{d}"] = len(D["L"]), len(D["borde"])
        for k in ("xhi_c", "xlo_c", "xvhi_c", "xvlo_c", "glo", "ghi", "qL", "qR"):
            t[f"{k}{d}"] = len(D[k])
    return t


def reservar(M, holgura=1.35, piso=1024, piso_listas=64):
    """Tamaños con espacio de sobra: mientras la malla quepa, no hay que recompilar.
    Las listas de los cambios de tamaño son cortas y se ESCRIBEN dispersas, que en CPU cuesta ~40 ns por número: rellenarlas de más sale muy caro
    (con un mínimo de 4096 el paso costaba 7 veces más)."""
    p = lambda k: piso if k[0] in "NF" else piso_listas
    return {k: 0 if k == "P" and not v else int(math.ceil((v * holgura + 1) / p(k)) * p(k)) for k, v in medidas(M).items()}


def cabe(M, tam):
    return all(v + 1 <= tam[k] or (k == "P" and v == 0) for k, v in medidas(M).items())


def arreglos(M, tipo, tam=None):
    """(G, B): la malla y los contornos como arreglos. Con `tam`, rellenos hasta ese tamaño: lo que sobra apunta a una celda y una cara
    ficticias (las últimas) de área cero, que no cambian nada."""
    N = tam["N"] if tam else M["N"]
    cz = N - 1

    def lle(a, n, v, t):
        a = np.asarray(a)
        if tam and a.shape[-1] < n:
            a = np.concatenate([a, np.full(a.shape[:-1] + (n - a.shape[-1],), v, a.dtype if a.size else float)], -1)
        return jnp.asarray(a, t)
    I, Z = jnp.int32, tipo
    K = M.get("corte")
    G = dict(iV=lle(1 / (K["Vg"] if K else M["V"]), N, 1.0, Z), ih=lle(1 / M["hc"], N, 0.0, Z), dirs=[])
    if K:
        nW, nf = (tam["W"], tam["fus"]) if tam else (0, 0)
        G.update(wc=lle(K["c"], nW, cz, I), wS=lle(K["S"], nW, 0.0, Z), wn=lle(K["n"].T, nW, 0.0, Z), fs=lle(K["fs"], nf, cz, I), fd=lle(K["fd"], nf, cz, I),
                 fV=lle(M["V"], N, 1.0, Z))
    B = []
    for d, D in enumerate(M["dirs"]):
        nF = tam[f"F{d}"] if tam else len(D["L"])
        fz, nb = nF - 1, tam[f"b{d}"] if tam else len(D["borde"])
        L, R = D["L"], D["R"]
        L, R = np.where(L < 0, R, L), np.where(R < 0, L, R)
        t = lambda k: tam[f"{k}{d}"] if tam else 0
        g = dict(L=lle(L, nF, cz, I), R=lle(R, nF, cz, I), A=lle(D["A"], nF, 0.0, Z), idist=lle(((D["L"] >= 0) & (D["R"] >= 0)) / D["dist"], nF, 0.0, Z), borde=lle(D["borde"], nb, fz, I))
        for s in ("lo", "hi"):
            nx, nv, ng = t(f"x{s}_c"), t(f"xv{s}_c"), t(f"g{s}")
            if K:                                              # de este lado hay pared: no hay vecina de donde sacar la pendiente
                g["u" + s] = lle(D["v" + s] == np.arange(M["N"]), N, True, bool)
            g.update({"f" + s: lle(D["f" + s], N, fz, I), "v" + s: lle(D["v" + s], N, cz, I), "c" + s: lle(D["c" + s], N, 1.0, Z), "r" + s: lle(D["r" + s], N, 1.0, Z),
                      f"x{s}_c": lle(D[f"x{s}_c"], nx, cz, I), f"x{s}_f": lle(D[f"x{s}_f"], nx, fz, I), f"xv{s}_c": lle(D[f"xv{s}_c"], nv, cz, I), f"xv{s}_v": lle(D[f"xv{s}_v"], nv, cz, I),
                      "g" + s: lle(D["g" + s], ng, cz, I), "s" + s: lle(D["s" + s].T, ng, 0.0, Z)})
        for s in "LR":
            g["q" + s], g["sq" + s] = lle(D["q" + s], t("q" + s), fz, I), lle(D["sq" + s].T, t("q" + s), 0.0, Z)
        G["dirs"].append(g)
        B.append(dict(tipo=lle(D["tipo"], nb, 1, I), lado=lle(D["lado"], nb, 1.0, Z), **{k: lle(D[k], nb, 1.0 if k == "P2" else 0.0, Z) for k in ("P1", "P2", "Yo", "Yf", "C", "peso")},
                      dirv=lle(np.roll(D["dirv"], -d, axis=1).T, nb, 0.0, Z)))
    P = M.get("pared")
    if P is not None:
        nP = tam["P"] if tam else len(P["c"])
        G["pared"] = dict(c=lle(P["c"], nP, cz, I), m=lle(P["m"], nP, cz, I), n=lle(P["n"].T, nP, 0.0, jnp.float64).T, **{k: lle(P[k], nP, v, jnp.float64) for k, v in (("A", 0.0), ("D", 1.0), ("Tw", 300.0))},
                          **{k: lle(P[k], nP, False, bool) for k in ("q", "roz")})
    return G, B


def rellenar(U, n):
    """Estado con las celdas ficticias (gas quieto a 1 bar) al final."""
    U = np.asarray(U)
    if U.shape[1] >= n:
        return U
    x = np.zeros((U.shape[0], n - U.shape[1]), U.dtype)
    x[0], x[4], x[7] = 1.2, 2.5e5, 1.2
    return np.concatenate([U, x], 1)


# ------------------------------------------------------------------------------------------- solver
def construir(M, gas, cfl, tau, Dt=0.0, tipo=jnp.float32, liq=None, tam=None):
    """Lo mismo que construir() de cfd_general_3d. Aquí B lleva también la malla: B = dict(G=…, b=[…]), y así se puede cambiar de malla sin
    volver a compilar (mientras quepa en `tam`)."""
    Fi = G3.fisica(gas, G3.salida_blanda(M), tipo)
    mezcla, prim, cons, hllc, contorno, minmod, cpk, q = (Fi[k] for k in ("mezcla", "prim", "cons", "hllc", "contorno", "minmod", "cpk", "q"))
    so, sf = float(gas["so"]), float(gas["sf"])
    perm = [np.array([0, 1 + d, 1 + (d + 1) % 3, 1 + (d + 2) % 3, 4, 5, 6, 7]) for d in range(3)]
    inv = [np.argsort(p) for p in perm]
    hay_pared = M.get("pared") is not None
    corta = bool(M.get("corte"))

    def mc(a, b):
        """Limitador MC: la pendiente centrada, sin pasar de 1.5 veces la menor de las dos de un lado."""
        return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(0.5 * jnp.abs(a + b), 1.5 * jnp.minimum(jnp.abs(a), jnp.abs(b))), 0.0)
    lim = mc if corta else minmod
    tope = jnp.asarray([0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0], tipo)[:, None]      # densidad y presión no bajan de la mitad en la cara

    def acotar(s, W):
        if not corta:
            return s
        m = tope * jnp.abs(W)
        s = s.at[0].set(jnp.clip(s[0], -m[0], m[0])).at[4].set(jnp.clip(s[4], -m[4], m[4]))
        return s.at[5:].set(jnp.clip(s[5:], -jnp.minimum(W[5:], 1 - W[5:]), jnp.minimum(W[5:], 1 - W[5:])))

    def pendientes(W, G):
        """Cuánto cambia W del centro de cada celda a su cara, en cada dirección (3 arreglos como W)."""
        s, guarda = [], []
        for D in G["dirs"]:
            lo = W[:, D["vlo"]].at[:, D["xvlo_c"]].add(W[:, D["xvlo_v"]]) * D["clo"]
            hi = W[:, D["vhi"]].at[:, D["xvhi_c"]].add(W[:, D["xvhi_v"]]) * D["chi"]
            a, b = (W - lo) * D["rlo"], (hi - W) * D["rhi"]
            if corta:                                          # junto a la pared, la del lado que sí tiene vecina
                a, b = jnp.where(D["ulo"], b, a), jnp.where(D["uhi"], a, b)
            s.append(acotar(0.5 * lim(a, b), W))
            guarda.append((b[:, D["glo"]], a[:, D["ghi"]]))
        out = []
        for d, D in enumerate(G["dirs"]):
            t1, t2 = A.T12[d]
            sd = s[d]
            for lado, otra, sg in (("lo", guarda[d][0], 1.0), ("hi", guarda[d][1], -1.0)):
                f = D["g" + lado]
                c = D["v" + lado][f]
                Wc = W[:, c] + 0.5 * (D["s" + lado][0] * s[t1][:, c] + D["s" + lado][1] * s[t2][:, c])
                sd = sd.at[:, f].set(acotar(0.5 * lim(sg * (W[:, f] - Wc) * D["r" + lado][f], otra), W[:, f]))
            out.append(sd)
        return out

    def flujos(W, B):
        """Flujo (en ejes x, y, z) por m² en todas las caras, una lista por dirección."""
        G = B["G"]
        s = pendientes(W, G)
        if Dt > 0:
            cp, Rm, _ = mezcla(W[5], W[6], W[7])
            X = jnp.stack([W[4] / (W[0] * Rm), W[5], W[6], W[7]])
        out = []
        for d, (D, b) in enumerate(zip(G["dirs"], B["b"])):
            t1, t2 = A.T12[d]
            L, R, i = D["L"], D["R"], D["borde"]
            WL, WR = (W + s[d])[:, L], (W - s[d])[:, R]
            corre = {}
            for k, c_, sg in (("L", L, 1.0), ("R", R, -1.0)):          # la celda gruesa, vista desde cada una de sus 4 caras finas
                qf = D["q" + k]
                c = c_[qf]
                lat = 0.5 * (D["sq" + k][0] * s[t1][:, c] + D["sq" + k][1] * s[t2][:, c])
                Wc = W[:, c]
                Wq = Wc + sg * s[d][:, c] + lat
                bien = (Wq[0] > 0.05 * Wc[0]) & (Wq[4] > 0.05 * Wc[4])
                Wq = jnp.where(bien, Wq, Wc)
                Wq = Wq.at[5:].set(jnp.clip(Wq[5:], 0.0, 1.0))
                if k == "L":
                    WL = WL.at[:, qf].set(Wq)
                else:
                    WR = WR.at[:, qf].set(Wq)
                if Dt > 0:
                    Wl = jnp.where(bien, Wc + lat, Wc)
                    corre[k] = jnp.stack([Wl[4] / (Wl[0] * mezcla(Wl[5], Wl[6], Wl[7])[1]), Wl[5], Wl[6], Wl[7]])
            WL, WR = WL[perm[d]], WR[perm[d]]
            lado = b["lado"]
            Wf = W[perm[d]][:, L[i]]
            Gh, Fm = contorno(Wf, b)
            WL = WL.at[:, i].set(jnp.where(lado > 0, Gh, Wf))
            WR = WR.at[:, i].set(jnp.where(lado < 0, Gh, Wf))
            F = hllc(WL, WR)
            F = F.at[:, i].set(jnp.where(b["tipo"] == 2, Fm, F[:, i]))
            if Dt > 0:
                XL, XR = X[:, L].at[:, D["qL"]].set(corre["L"]), X[:, R].at[:, D["qR"]].set(corre["R"])
                kf = 0.5 * (W[0][L] + W[0][R]) * Dt * D["idist"]
                Tf, cpf = 0.5 * (XL[0] + XR[0]), 0.5 * (cp[L] + cp[R])
                J = -kf * (XR - XL)
                Jp = -(J[1] + J[2] + J[3])
                JE = J[1] * (cpk[0] * Tf + q) + J[2] * (cpk[1] * Tf + q) + J[3] * cpk[2] * Tf + Jp * cpk[3] * Tf + cpf * J[0]
                F = F.at[4:].add(jnp.stack([JE, J[1], J[2], J[3]]))
            out.append(F[inv[d]])
        return out

    def pared(W, B):
        return G2.fuente_pared(mezcla, B["G"]["pared"])(W[0], W[1:4], W[4], W[5], W[6], W[7])

    def rhs(U, B):
        W, G = prim(U), B["G"]
        div = 0.0
        for D, F in zip(G["dirs"], flujos(W, B)):
            F = F * D["A"]
            div = div + F[:, D["fhi"]] - F[:, D["flo"]]
            div = div.at[:, D["xhi_c"]].add(F[:, D["xhi_f"]]).at[:, D["xlo_c"]].add(-F[:, D["xlo_f"]])
        if corta:
            Wc, n_ = W[:, G["wc"]], G["wn"]
            # n_ apunta hacia lo abierto (adentro del gas): u·n_ < 0 es ir contra la pared. S = cierre: el empuje de la pared al gas es +p·S
            pw = Wc[4] - Wc[0] * jnp.sqrt(mezcla(Wc[5], Wc[6], Wc[7])[2] * Wc[4] / Wc[0]) * (Wc[1:4] * n_).sum(0)
            div = div.at[1:4, G["wc"]].add(-jnp.maximum(pw, 0.05 * Wc[4]) * G["wS"])
        if hay_pared:
            fz, qw = pared(W, B)
            div = div.at[1:4].add(-fz).at[4].add(-qw)
        if corta:
            div = div.at[:, G["fd"]].add(div[:, G["fs"]])
        om = W[0] * jnp.minimum(W[5] / so, W[6] / sf) / tau
        k = -div * G["iV"]
        if corta:
            k = k.at[:, G["fs"]].set(k[:, G["fd"]])
        return k.at[5].add(-so * om).at[6].add(-sf * om), W

    def dt_de(W, B):
        ih = B["G"]["ih"]
        c = jnp.sqrt(mezcla(W[5], W[6], W[7])[2] * W[4] / W[0])
        dt = cfl / jnp.max((jnp.abs(W[1]) + jnp.abs(W[2]) + jnp.abs(W[3]) + 3 * c) * ih)
        return jnp.minimum(dt, 0.12 / (Dt * jnp.max(ih) ** 2)) if Dt > 0 else dt

    def _paso(U, B):
        k1, W = rhs(U, B)
        dt = dt_de(W, B)
        U1 = U + dt * k1
        k2, _ = rhs(U1, B)
        return 0.5 * (U + U1 + dt * k2), W, dt

    @jax.jit
    def avanzar(U, n, B):
        def cuerpo(_, c):
            U, t, _ = c
            U, _, dt = _paso(U, B)
            return U, t + dt, dt
        z = jnp.zeros((), tipo)
        return jax.lax.fori_loop(0, n, cuerpo, (U, z, z))

    def funde(U, G):
        """Después de las gotas, que sueltan lo suyo en una sola celda."""
        s = G["fs"]
        U = U.at[:, G["fd"]].set(((U * G["fV"]).at[:, G["fd"]].add(U[:, s] * G["fV"][s]) * G["iV"])[:, G["fd"]])
        return U.at[:, s].set(U[:, G["fd"]])

    nc = tam["N"] if tam else M["N"]
    gotas = GO.construir(M, liq, dict(mezcla=mezcla), dict(v=(1, 2, 3), p=4, Y=(5, 6, 7)), gas, np.pad(M["V"], (0, nc - M["N"]), constant_values=1.0), tipo) if liq else None

    @jax.jit
    def avanzar_g(U, P, n, B):
        def cuerpo(_, c):
            U, P, t, _ = c
            U, W, dt = _paso(U, B)
            U, P = gotas["paso"](U, P, W, dt, B["mz"])
            U = funde(U, B["G"]) if corta else U
            return U, P, t + dt, dt
        z = jnp.zeros((), tipo)
        return jax.lax.fori_loop(0, n, cuerpo, (U, P, z, z))

    def salto(W, B):
        """Qué tan brusco es el gas en cada celda: el mayor cambio de una vecina a la de enfrente (0 = parejo, 1 = de todo a nada)."""
        s = 0.0
        for D in B["G"]["dirs"]:
            lo, hi = W[:, D["vlo"]], W[:, D["vhi"]]
            r = jnp.abs(hi - lo)
            s = jnp.maximum(s, jnp.maximum(jnp.maximum(r[0] / (hi[0] + lo[0]), r[4] / (hi[4] + lo[4])), 0.5 * jnp.max(r[5:], axis=0)))
        return s

    G, b = arreglos(M, tipo, tam)
    B0, dt_j = dict(G=G, b=b, **(dict(mz=gotas["mz"]) if gotas else {})), jax.jit(dt_de)
    return dict(prim=prim, cons=cons, rhs=jax.jit(rhs), avanzar=avanzar, avanzar_g=avanzar_g, gotas=gotas, mezcla=mezcla, dt_de=lambda W, B=None: dt_j(W, B or B0), flujos=flujos,
                todo_pared=lambda B: dict(B, b=[dict(q_, tipo=jnp.ones_like(q_["tipo"])) for q_ in B["b"]]), pared=pared if hay_pared else None, B=B0, tipo=tipo,
                salto=jax.jit(salto), pendientes=jax.jit(pendientes), tam=tam)


# ------------------------------------------------------------------------------------------- la malla sigue al flujo
class Adaptador:
    """Parte y junta celdas durante la corrida. La malla hecha a partir del CAD (la de `M` al empezar) es el piso: nunca queda más gruesa."""

    def __init__(self, M, carpeta, hasta, umbral, junta, capas, max_celdas):
        """hasta: lado más chico al que se parte (m). umbral, junta: salto (0 a 1) que parte una celda y por debajo del cual se junta."""
        self.carpeta, self.umbral, self.junta, self.capas, self.max_celdas = carpeta, umbral, junta, capas, int(max_celdas)
        self.Lmax = int(round(math.log2(M["H0"] / hasta)))
        self.niv0, self.ind0, self.ijk0 = M["nivel"], M["ind"], M["ijk"]
        self.fijo = {k: M[k] for k in ("lo", "h", "H0", "n", "cont", "of", "eje", "T_amb", "cen", "disco")}
        # celdas cortadas: las que tocan la pared no se parten (habría que volver a medirlas contra el CAD). Se guarda lo suyo para reconocerlas
        self.corte = C = M.get("corte")
        if C:
            self.quieta = np.asarray(C["vf"]) < 1 - 1e-9
            self.recortadas, caras0 = [], A.caras(M["nivel"], M["ijk"], M["ind"])
            i = np.cumsum([0] + [len(D["L"]) for D in M["dirs"]])
            for d, D in enumerate(M["dirs"]):
                ap = np.asarray(C["ap"][i[d]:i[d + 1]])
                m = np.flatnonzero(ap < 1 - 1e-12)
                for c in (D["L"][m], D["R"][m]):
                    self.quieta[c[c >= 0]] = True
                self.recortadas.append((A.Indice(D["lf"][m], caras0[d]["pos"][m]), ap[m]) if len(m) else None)
            s_ = np.flatnonzero(np.asarray(C["raiz"]) != np.arange(M["N"]))
            self.quieta[s_] = True; self.quieta[np.asarray(C["raiz"])[s_]] = True
        self.bordes = []                                       # cara de borde de la malla del CAD → su cara, su normal y su contorno
        for d, D in enumerate(M["dirs"]):
            b = D["borde"]
            lf = D["lf"][b].astype(int)
            pos = np.round(D["pos"] / (M["H0"] / 2.0 ** lf)[:, None] - 0.5 * (np.arange(3) != d)).astype(np.int64)
            for s in (1.0, -1.0):
                m = np.flatnonzero(D["lado"] == s)
                self.bordes.append((A.Indice(lf[m], pos[m]), m, D["tag"], D["n_in"], D["de_cad"]))

    def malla(self, nivel, ijk):
        """Tablas de una malla que sale de partir la del CAD. Cada cara de borde hereda lo de la cara de la que es pedazo."""
        F = A.caras(nivel, ijk)
        tag, nor, dc = [], [], []
        for d, C in enumerate(F):
            b = np.flatnonzero((C["L"] < 0) | (C["R"] < 0))
            lado, lf, pos = np.where(C["L"][b] < 0, 1, -1), C["lf"][b].astype(int), C["pos"][b]
            t, n_, q_ = np.zeros(len(b), int), np.zeros((len(b), 3), np.float32), np.zeros(len(b), np.int64)
            for j, s in enumerate((1, -1)):
                ind, fila, T, NN, Q = self.bordes[2 * d + j]
                falta = np.flatnonzero(lado == s)
                for l in reversed(ind.niveles):
                    k = lf[falta] - l
                    si = (k >= 0) & (pos[falta, d] % (1 << np.maximum(k, 0)) == 0)
                    r = np.full(len(falta), -1, np.int64)
                    r[si] = ind.en(l, pos[falta[si]] >> k[si][:, None])
                    ya = r >= 0
                    f, o = falta[ya], fila[r[ya]]
                    t[f], n_[f], q_[f] = T[o], NN[o], Q[o]
                    falta = falta[~ya]
                if len(falta):
                    raise RuntimeError(f"{len(falta)} caras de borde sin cara de origen: la malla quedó mal partida")
            tag.append(t); nor.append(n_); dc.append(q_)
        x, corte = self.fijo, None
        if self.corte:
            C, ap = self.corte, [np.ones(len(q["L"])) for q in F]
            for a_, q, r in zip(ap, F, self.recortadas):
                for l in r[0].niveles if r else ():
                    m = np.flatnonzero(q["lf"] == l)
                    j = r[0].en(l, q["pos"][m])
                    a_[m[j >= 0]] = r[1][j[j >= 0]]
            nuevo, ind = np.full(len(C["vf"]), -1, np.int64), A.Indice(nivel, ijk)
            for l in self.ind0.niveles:                        # dónde quedó cada celda del CAD que sigue entera
                m = self.ind0.t[l][1]
                nuevo[m] = ind.en(l, self.ijk0[m])
            vf, raiz = np.ones(len(nivel)), np.arange(len(nivel))
            m = np.flatnonzero(self.quieta)
            vf[nuevo[m]] = np.asarray(C["vf"])[m]
            raiz[nuevo[m]] = nuevo[np.asarray(C["raiz"])[m]]
            corte = dict(vf=vf, ap=np.concatenate(ap), raiz=raiz, pc=nuevo[C["pc"]], ptag=C["ptag"], pcad=C["pcad"])
        M = armar(nivel, ijk, x["lo"], x["h"], x["H0"], x["n"], np.concatenate(tag), np.concatenate(nor), np.concatenate(dc), x["cont"], x["of"], x["eje"], x["T_amb"], x["cen"], F, corte)
        M["disco"] = x["disco"]
        if "Lmax" in x:
            M["Lmax"] = x["Lmax"]
        if self.carpeta is not None:
            M["pluma"] = G3.mascara_pluma(M, self.carpeta)
            M["pared"] = G3.paredes_3d(M, self.carpeta)
        return M

    def decidir(self, M, salto):
        """(qué celdas se parten, qué celdas se juntan) según el salto en cada una."""
        niv, N = M["nivel"].astype(int), M["N"]
        inter = [(D["L"], D["R"]) for D in M["dirs"]]
        inter = [(L[(L >= 0) & (R >= 0)], R[(L >= 0) & (R >= 0)]) for L, R in inter]
        a, b = (np.concatenate(z) for z in zip(*inter))
        cupo = max(0, (self.max_celdas - N) // 7)
        quieta = np.zeros(N, bool)
        if self.corte:
            i = self.ind0.punto((M["ijk"] + 0.5) * M["hc"][:, None], M["H0"])
            quieta = (i >= 0) & self.quieta[i] & (niv == self.niv0[i])

        def completar(m):
            """Con sus capas de resguardo y las que exige la regla 2:1."""
            for _ in range(self.capas):
                v = m.copy()
                v[a[m[b]]] = True; v[b[m[a]]] = True
                m = v & (niv < self.Lmax)
            m = m & ~quieta
            while quieta.any():                                # si obligaría a partir una que no se puede, tampoco se parte
                f = m[a] & (niv[b] < niv[a]) & quieta[b], m[b] & (niv[a] < niv[b]) & quieta[a]
                if not (f[0].any() or f[1].any()):
                    break
                m = m.copy(); m[a[f[0]]] = False; m[b[f[1]]] = False
            while True:
                f = (m[a] & (niv[b] < niv[a]) & ~m[b] & ~quieta[b]), (m[b] & (niv[a] < niv[b]) & ~m[a] & ~quieta[a])
                if not (f[0].any() or f[1].any()):
                    return m
                m = m.copy(); m[b[f[0]]] = True; m[a[f[1]]] = True
        u = self.umbral
        while True:
            parte = completar((salto > u) & (niv < self.Lmax))
            if parte.sum() <= cupo or u > 1:
                break
            u *= 1.25                                          # no caben todas: primero las de mayor salto
        if parte.sum() > cupo:
            parte[:] = False
        self.umbral_usado = u
        # juntar: las 8 hermanas, todas tranquilas, ninguna de la malla del CAD, y sin que una vecina quede a más de un nivel
        nuevo = niv + parte
        no = parte | (salto > self.junta)
        no[a[nuevo[b] > niv[a]]] = True; no[b[nuevo[a] > niv[b]]] = True
        no |= self.ind0.punto((M["ijk"] + 0.5) * M["hc"][:, None], M["H0"]) < 0
        q = np.flatnonzero(~no & (niv > self.niv0.min()))
        q = q[niv[q] > self.niv0[self.ind0.punto((M["ijk"][q] + 0.5) * M["hc"][q, None], M["H0"])]]
        madre = A.clave(M["ijk"][q] >> 1) * 32 + niv[q]        # 21 bits por eje dejan libre el lugar del nivel
        o = np.argsort(madre, kind="stable")
        _, ini, cu = np.unique(madre[o], return_index=True, return_counts=True)
        g = o[(ini[cu == 8][:, None] + np.arange(8)).reshape(-1)] if (cu == 8).any() else np.zeros(0, int)
        return parte, q[g].reshape(-1, 8)

    def aplicar(self, M, U, parte, grupos, pend=None):
        """Malla y estado nuevos. pend: pendientes de U (3 arreglos como U) para repartir dentro de cada celda partida."""
        niv, ijk = M["nivel"].astype(int), M["ijk"]
        p = np.flatnonzero(parte)
        queda = np.ones(M["N"], bool); queda[p] = False; queda[grupos.reshape(-1)] = False
        Uh = np.repeat(U[:, p], 8, axis=1)
        if pend is not None and len(p):
            sg = 2.0 * (A.hijas(ijk[p]) & 1) - 1.0
            dU = 0.5 * sum(np.repeat(s[:, p], 8, axis=1) * sg[:, d] for d, s in enumerate(pend))
            V = Uh + dU
            interna = lambda Z: Z[4] - 0.5 * (Z[1:4] ** 2).sum(0) / Z[0]
            bien = (V[0] > 0.2 * Uh[0]) & (V[5:] >= 0).all(0) & (interna(V) > 0.5 * interna(Uh))
            Uh = np.where(np.repeat(bien.reshape(-1, 8).all(1), 8), V, Uh)
        Um = U[:, grupos.reshape(-1)].reshape(U.shape[0], -1, 8).mean(2)
        n2 = np.concatenate([niv[queda], np.repeat(niv[p] + 1, 8), niv[grupos[:, 0]] - 1])
        q2 = np.concatenate([ijk[queda], A.hijas(ijk[p]), ijk[grupos[:, 0]] >> 1])
        o = A.morton(n2, q2)
        return self.malla(n2[o].astype(np.int8), q2[o]), np.concatenate([U[:, queda], Uh, Um], 1)[:, o]

    def __call__(self, S, M, U):
        """Mide, decide y aplica. Devuelve (M, U, cuántas se partieron, cuántas se juntaron), con U sin celdas ficticias."""
        N = M["N"]
        Uj = jnp.asarray(U)
        s = np.asarray(S["salto"](S["prim"](Uj), S["B"]))[:N]
        parte, grupos = self.decidir(M, s)
        U = np.asarray(U)[:, :N]
        if parte.sum() + len(grupos) < 0.002 * N:              # casi nada que cambiar: no vale la pena
            return M, U, 0, 0
        pend = [np.asarray(q)[:, :N] for q in S["pendientes"](Uj, S["B"]["G"])]
        M2, U2 = self.aplicar(M, U, parte, grupos, pend)
        return M2, U2, int(parte.sum()), grupos.size
