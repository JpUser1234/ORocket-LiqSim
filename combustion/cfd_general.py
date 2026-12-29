"""CFD 2D axisimétrico sobre la malla de celdas del programa (programa/mallador.py), con los contornos del usuario.

    python combustion/cfd_general.py --proyecto proyectos/<nombre> [--t-fin-ms 1] [--dt-guardar-ms 0.025]

Qué resuelve
    Euler compresible en (x, r) por radián, volúmenes finitos sobre celdas cuadradas de lado h. Solo cuentan las
    celdas de gas; las caras entre una celda de gas y una que no lo es son contorno y toman la condición del grupo.
    Cuatro especies "congeladas" (cp y R constantes cada una): vapor de oxidante, vapor de combustible, aire y
    productos (el resto). La reacción está limitada por la mezcla:
        ω = ρ · min(Y_ox / s_ox, Y_comb / s_comb) / τ,     s_ox = OF/(1+OF), s_comb = 1/(1+OF)
    o sea: en un tiempo τ se quema todo lo que encuentra pareja en la proporción O/F. La energía química va dentro
    de E: los reactivos llevan q = cp_p·Tc − cp_r·T_ref por kg, así que quemar a T_ref da exactamente Tc (la
    temperatura de llama del equilibrio, combustion/equilibrio.py).

Geometría por radián (de dónde sale)
    Una celda es un anillo: volumen V = h·h·r_c (el área h² barrida por el radio r_c, por radián). Sus caras
    verticales son anillos de área h·r_c y las horizontales h·r_cara. Al sumar fuerzas de presión sobre un anillo
    queda una fuerza neta hacia fuera p·h² (las caras laterales del anillo no son paralelas); por eso la ecuación
    de cantidad de movimiento radial lleva la fuente p·h². Con presión uniforme y gas quieto, esa fuente cancela
    exactamente la diferencia de flujos p·h·(r_sup − r_inf) = p·h²: es la primera comprobación de cada corrida.

Corte plano (cuando el usuario elige no suponer simetría)
    La malla es el plano entero (s, y) y cada celda es un prisma de base h² y profundidad L. Las dos caras de arriba y abajo
    miden lo mismo (h·L) y son paralelas: ya no queda esa fuerza neta hacia fuera, así que no hay fuente p·h² ni términos de
    giro. Lo que cambia de fondo es cómo crecen las áreas: aquí con la altura (A = 2·y·L) y en un motor redondo con su
    cuadrado (A = π·y²). Por eso la relación de áreas de la tobera, y con ella la Pc y el Mach, no son los del motor: el corte
    plano enseña por dónde va el flujo cuando la pieza no es de revolución, no cuánto empuja.

Contornos (combustion/CONFIGURACION_Y_LECCIONES.md §3)
    pared / simetría   el fantasma refleja la velocidad normal: no pasa masa y la presión empuja
    entrada ṁ          flujo impuesto: G = ṁ/A (A = área de esas caras en la malla, así entra justo ṁ), T dada,
                       p del interior, ρ = p/(R·T), velocidad normal a la cara hacia dentro
    entrada p₀         depósito: p₀, T₀; el Mach sale de la presión interior (nunca se fijan a la vez p y u)
    salida             si sale: conserva su estado y sale a p_amb (si es supersónico, nada se impone); si entra:
                       entra aire desde una atmósfera en reposo (p₀ = p_amb, T₀ = T_amb)
    eje                cara de área cero; el espejo v → −v (y w → −w) solo sirve para reconstruir

Giro (swirl) en 2D
    Axisimétrico no quiere decir sin giro: se agrega w = u_θ, igual en todo θ. Al pasar a coordenadas cilíndricas
    aparecen dos términos: la fuerza centrífuga ρw²/r empuja hacia fuera (ecuación radial) y −ρ·v·w/r frena el
    giro cuando el gas se aleja del eje. Juntos dicen que r·w se conserva en cada partícula: un chorro que entra
    girando a radio R y baja a radio r gira más rápido, w = w_R·R/r (como una patinadora que recoge los brazos).
"""
import argparse
import json
import math
import os
import pathlib
import shutil
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
import entradas as E  # noqa: E402
import compilado as CP  # noqa: E402
import cuadros as CU  # noqa: E402
import gotas as GO  # noqa: E402
from programa.trabajos import progreso  # noqa: E402

PSI = 6894.757293168
NV = 8                          # ρ, u, v, p, Y_ox, Y_comb, Y_aire, w  (productos = 1 − el resto; w = u_θ, el giro)
CODIGO = {"wall": 1, "sym": 1, "in_m": 2, "in_p": 3, "out": 4, "eje": 5}
T_AMB = 288.15 - 6.5e-3 * E.OPERACION["altitud_ft"] * 0.3048


# ------------------------------------------------------------------------------------------- gas
def modelo_gas(of, pc, T_ref, clave=None, liquidos=None):
    """cp, R y energía química de los cuatro gases, para un preset de entradas.REACCIONES (por defecto, el activo).
    liquidos: (oxidante, combustible) que entran como gotas; su calor latente lo pone la gota y no q (gotas.ajustar_q)."""
    import equilibrio as eq
    clave = clave or E.REACCIONES["activa"]
    if clave not in E.REACCIONES["presets"]:
        raise SystemExit(f"no existe la reacción «{clave}»: hay {', '.join(E.REACCIONES['presets'])}")
    P = E.REACCIONES["presets"][clave]
    ok, motivo = eq.apto_cfd(P, liquidos)
    if not ok:
        raise SystemExit(f"{P['nombre']}: {motivo}")
    b0, h0 = eq.reactivos_mezcla(P["oxidante"], P["combustible"], of)
    Tc, nc = eq.equilibrio_HP(h0, pc, b0)
    pp = eq.propiedades(Tc, pc, nc)
    po = eq.propiedades_vapor(P["oxidante"], T_ref, pc)
    pf = eq.propiedades_vapor(P["combustible"], T_ref, pc)
    so, sf = of / (1 + of), 1 / (1 + of)
    cp_r = so * po["cp"] + sf * pf["cp"]
    q = pp["cp"] * Tc - cp_r * T_ref
    x = np.asarray(nc) / float(np.sum(nc))
    comp = {eq.ESPECIES[i].split(",")[0]: round(float(x[i]), 4) for i in np.argsort(-x)[:6]}
    gas = dict(clave=clave, nombre=P["nombre"], of=of, pc=pc, Tc=float(Tc), T_ref=T_ref, q=float(q), so=so, sf=sf,
               cp=[po["cp"], pf["cp"], E.AIRE["cp"], pp["cp"]], R=[po["R"], pf["R"], E.AIRE["R"], pp["R"]],
               MW_p=pp["MW"], gamma_p=pp["gamma"], composicion=comp)
    if liquidos and any(liquidos):
        try:
            gas = GO.ajustar_q(gas, P, liquidos)
        except ValueError as e:
            raise SystemExit(f"{P['nombre']}: {e}. Pon esa entrada como gas")
    return gas


def misma_reaccion(info, gas):
    """Continuar una corrida exige el mismo gas: la energía guardada lleva dentro el calor químico de SU reacción, y
    leída con el de otra da otra temperatura sin ningún error visible."""
    v = (info.get("reaccion", "E85_N2O"), info.get("of"), info.get("p_ini_psi"))
    n = (gas["clave"], gas["of"], gas["pc"] / PSI)
    if v[0] != n[0] or abs(v[1] - n[1]) > 1e-9 or abs(v[2] / n[2] - 1) > 1e-6:
        raise SystemExit(f"la corrida anterior es de {v[0]} a O/F {v[1]:g} y {v[2]:g} psi, y ahora se pide {n[0]} a O/F "
                         f"{n[1]:g} y {n[2]:g} psi: lanza una corrida nueva en vez de continuar")


# ------------------------------------------------------------------------------------------- malla y contornos
def contornos_al_dia(carpeta, D):
    """Contornos de la malla con el tipo y los parámetros que tienen ahora sus grupos en proyecto.json.

    La malla solo fija qué caras son de cada grupo. Las condiciones (p₀, ṁ, T, tipo…) se leen al correr: así, cambiar
    una presión no obliga a mallar otra vez, y no se corre en silencio con el valor viejo."""
    cont = json.loads(str(D["contornos"]))
    f = pathlib.Path(carpeta) / "proyecto.json"
    grupos = {g["id"]: g for g in (json.loads(f.read_text()).get("grupos") or [])} if f.exists() else {}
    for c in cont:
        g = grupos.get(c.get("id"))
        if g:
            c.update(n=g["n"], t=g["t"], p=g.get("p", {}), c=g.get("c", c.get("c")))
    return cont


def guardar_origen(carpeta, sal, malla):
    """La corrida se queda con copia de su malla, de su corte y de la superficie del gas: así se puede ver (y usar en el térmico y los videos) aunque
    después se vuelva a mallar, o se cambie el eje, en el mismo proyecto."""
    for f, g in ((malla, "malla.npz"), ("gas_seccion.json", "gas_seccion.json"), ("gas_superficie.npz", "gas_superficie.npz")):
        if (carpeta / f).exists():
            shutil.copyfile(carpeta / f, sal / g)
    for f in ("volumen_final.npz", "volumen_final.error"):   # los arma el visor para las corridas que solo guardaron cortes
        (sal / f).unlink(missing_ok=True)


def origen(carpeta, sal, malla):
    """(malla de la corrida, carpeta donde está su gas_seccion.json). Las corridas de versiones anteriores no traen copia."""
    if (sal / "malla.npz").exists():
        return sal / "malla.npz", sal if (sal / "gas_seccion.json").exists() else carpeta
    return carpeta / malla, carpeta


def cargar(carpeta, of, T_amb):
    D = np.load(carpeta / "malla_2d.npz")
    cont = contornos_al_dia(carpeta, D)
    h = float(D["h"]) * 1e-3
    nx, nr = int(D["nx"]), int(D["nr"])
    fl = D["fluido"].astype(bool)
    bx, br = D["bx"].astype(int), D["br"].astype(int)
    area = D["area"] * 1e-6                          # m², vuelta completa
    s0 = float(D["s0"]) * 1e-3
    pl = json.loads(str(D["plano"])) if "plano" in D else None
    if pl:                                           # corte plano: la malla trae el largo de cada contorno; el área es largo·L
        f = carpeta / "proyecto.json"
        c2 = (json.loads(f.read_text()).get("corte2d") or {}) if f.exists() else {}
        pl["prof"] = float(str(c2.get("prof") or pl["prof_auto"]).replace(",", "."))
        if not pl["prof"] > 0:
            raise SystemExit("la profundidad del corte plano tiene que ser mayor que 0")
        area = area * 1e3 * pl["prof"] * 1e-3
        if not any(c["t"] in ("in_m", "in_p") and area[k] > 0 for k, c in enumerate(cont, start=1)):
            raise SystemExit("ninguna entrada pasa por este corte: gíralo (θ) hasta que cruce una, o usa la Corrida 3D")
    so, sf = of / (1 + of), 1 / (1 + of)
    comp = [(1.0, 0.0), (0.0, 1.0), (so, sf)]
    K = len(cont)
    cod = np.zeros(K + 1, int)
    P1, P2, PYo, PYf, PC, PTw = (np.zeros(K + 1) for _ in range(6))
    for k, c in enumerate(cont, start=1):
        t, p = c["t"], c.get("p") or {}
        cod[k] = CODIGO.get(t, 1)
        g = lambda key, d: float(str(p.get(key, d)).replace(",", ".") or d)
        if pl and area[k] <= 0:
            if t in ("in_m", "in_p", "out"):
                print(f"AVISO: «{c['n']}» no pasa por este corte: en esta corrida no existe", flush=True)
            continue
        if t in ("in_m", "in_p") and area[k] <= 0:
            raise SystemExit(f"la entrada «{c['n']}» no tiene caras en la malla 2D: sus caras no pasan por el corte y no "
                             "se pudieron repartir en un anillo. Usa la Corrida 3D o cambia ese grupo a pared")
        if t == "in_m":
            A = area[k]
            P1[k] = g("m", 0.5) / A
            P2[k] = g("T", 300)
            PYo[k], PYf[k] = comp[int(p.get("prop", 0))]
        if t == "in_m" or GO.es_liquida(c):
            # giro: tan del ángulo entre la velocidad y la normal de la cara (u_θ / u_n)
            d = int(p.get("dir", 0))
            if d == 1:
                PTw[k] = math.tan(math.radians(g("alfa", 30)))
            elif d == 2:
                un_ = math.hypot(g("uax", 20), g("ur", 0))
                PTw[k] = g("ut", 0) / un_ if un_ > 0 else 0.0
        if t == "in_p":
            P1[k] = g("p0", 300) * PSI
            P2[k] = g("T0", 300)
            PYo[k], PYf[k] = comp[int(p.get("prop", 0))]
        elif t == "out":
            P1[k] = g("p", E.OPERACION["p_amb_psi"]) * PSI
            P2[k] = g("T", T_amb)
            PC[k] = int(p.get("cond", 0))
    # de qué lado está el gas en cada cara de contorno: +1 si la celda de gas es la de índice mayor
    flx = np.zeros((nx + 2, nr), bool); flx[1:-1] = fl
    lado_x = np.where(flx[1:], 1, -1)                 # (nx+1, nr): celda de la derecha es gas → +1
    flr = np.zeros((nx, nr + 2), bool); flr[:, 1:-1] = fl
    lado_r = np.where(flr[:, 1:], 1, -1)              # (nx, nr+1)
    lado_r[:, 0] = 1                                  # el eje (en un corte plano esa fila es siempre sólido)
    codt = np.where([False] + [GO.es_liquida(c) for c in cont], 1, cod)      # por una entrada líquida no pasa gas: para él es pared
    def caras(tag, lado):
        return dict(tag=tag, tipo=codt[tag], lado=lado.astype(float), P1=P1[tag], P2=P2[tag], Yo=PYo[tag], Yf=PYf[tag], C=PC[tag], Tw=PTw[tag])
    B = dict(x=caras(bx, lado_x), r=caras(br, lado_r))
    # fracción abierta de cada cara (< 1 solo en los anillos más finos que una celda; mallador._anillos)
    B["x"]["Ab"] = D["apx"].astype(float) if "apx" in D else np.ones(bx.shape)
    B["r"]["Ab"] = D["apr"].astype(float) if "apr" in D else np.ones(br.shape)
    # para el solver, solo las caras de contorno (unas pocas miles de las decenas de miles): índice plano y parámetros
    Bc = {}
    for d, b in B.items():
        i = np.flatnonzero(b["tipo"].ravel() > 0)
        Bc[d] = {k: v.ravel()[i] for k, v in b.items() if k != "tag"}
        Bc[d]["idx"] = i
        # caras activas: con al menos una celda de gas a un lado (las demás no tocan a nadie)
        if d == "x":
            act = (flx[1:] | flx[:-1]).ravel()
        else:
            act = (flr[:, 1:] | flr[:, :-1]).ravel()
        ia = np.flatnonzero(act)
        Bc[d]["act"] = ia
        pos = np.full(act.size, -1); pos[ia] = np.arange(len(ia))
        Bc[d]["idx_a"] = pos[i]                        # posición de cada cara de contorno dentro de las activas
    return dict(parcial=bool((B["x"]["Ab"] < 1).any() or (B["r"]["Ab"] < 1).any()), h=h, nx=nx, nr=nr, fl=fl, s0=s0, cont=cont, K=K, area=area, B=B, Bc=Bc, bx=bx, br=br, cod=cod, P1=P1, Tw=PTw,
                **(dict(plano=pl, r0=float(D["r0"]) * 1e-3, vuelta=1.0) if pl else dict(plano=None, r0=0.0, vuelta=2 * math.pi)))


# ------------------------------------------------------------------------------------------- pared con rozamiento y calor
# El solver es de Euler: la capa límite (décimas de mm) no cabe en una celda. En vez de resolverla, se le pide a la correlación
# lo que hace: cuánto calor y cuánta cantidad de movimiento cruzan hacia la pared, y se le quitan a la celda pegada a ella.
#   Calor:  q = h·(T_aw − T_pared), con la misma h de Bartz del térmico (sim/termico_general.py).
#   Roce:   el remolino que acerca gas caliente a la pared es el mismo que acerca gas rápido. Por eso los dos flujos, divididos
#           entre lo que transportan, valen casi lo mismo (analogía de Reynolds): h/(ρV·cp) ≈ τ/(ρV²). Como la capa de
#           velocidad y la de temperatura no miden igual, Colburn lo corrige con el Prandtl:
#           τ/(ρV²) = h/(ρV·cp) · Pr^(2/3)   →   τ = h·Pr^(2/3)·V/cp.
#   El roce no quita energía: la pared no se mueve, así que la fuerza no hace trabajo; lo que el gas pierde de cinética queda en
#   él como calor.
def pide_pared(cont):
    """Para cada contorno: (con calor, con roce)."""
    P = [(c.get("p") or {}) if c["t"] == "wall" else {} for c in cont]
    return np.array([False] + [int(p.get("term") or 0) > 0 for p in P]), np.array([False] + [int(p.get("roz") or 0) > 0 for p in P])


def t_pared(carpeta, cont, tag, pos_mm, sr_mm):
    """Temperatura de cada cara de pared: la fija del grupo, o la del térmico (el punto más cercano, al apagar el motor)."""
    Tw = np.zeros(len(tag))
    for k, c in enumerate(cont, start=1):
        m = tag == k
        p = c.get("p") or {}
        if c["t"] != "wall" or not m.any() or int(p.get("term") or 0) == 0:
            continue
        if int(p["term"]) == 1:
            Tw[m] = float(str(p.get("Tw", 600)).replace(",", "."))
        else:
            f = pathlib.Path(carpeta) / "pared_T.npz"
            if not f.exists():
                raise SystemExit(f"«{c['n']}» pide la temperatura del térmico y todavía no hay. Ponla en «Adiabática», corre el CFD, calcula Térmico → Pared del motor y después vuelve a elegir «La del térmico»")
            from scipy.spatial import cKDTree
            D = np.load(f)
            Tw[m] = D["T"][cKDTree(D["x"]).query(pos_mm[m])[1]] if pos_mm is not None else D["T"][cKDTree(D["sr"]).query(sr_mm[m])[1]]
    return Tw


def fuente_pared(mezcla, P):
    """P: caras de pared con su celda c, la celda de medida m, normal n hacia el gas, área A, diámetro D, T_pared, y si llevan
    calor y roce. Devuelve una función (ρ, V, p, Yo, Yf, Ya) → (fuerza, calor) por celda, con el signo de lo que GANA el gas."""
    c, m, n, A = jnp.asarray(P["c"], jnp.int32), jnp.asarray(P["m"], jnp.int32), jnp.asarray(P["n"].T), jnp.asarray(P["A"])
    D, Tw, qon, roz = (jnp.asarray(P[k]) for k in ("D", "Tw", "q", "roz"))

    def f(rho, V, p, Yo, Yf, Ya):
        # se mide a celda y media: la primera celda está frenada por la escalera
        r, v, pm = rho[m], V[:, m], p[m]
        cp, R, g = mezcla(Yo[m], Yf[m], Ya[m])
        T = pm / (r * R)
        vt = v - (v * n).sum(0) * n
        V2 = (vt * vt).sum(0)
        v1 = V[:, c]
        # si la celda de la pared está quieta o va al revés (un rincón), no se la empuja hacia atrás
        si = jnp.clip((v1 * vt).sum(0) / jnp.maximum(0.2 * V2, 1e-6), 0.0, 1.0)
        Pr = 4 * g / (9 * g - 5)
        T0, Taw = T + V2 / (2 * cp), T + Pr ** (1 / 3) * V2 / (2 * cp)
        tw = jnp.where(qon, Tw, Taw)
        mu = 46.6e-10 * 17.857967 * jnp.sqrt(8314.462618 / R) * (1.8 * T0) ** 0.6
        F = 1 + 0.5 * V2 / (g * R * T) * (g - 1)
        sig = (0.5 * tw / T0 * F + 0.5) ** -0.68 * F ** -0.12
        h = 0.026 / D ** 0.2 * mu ** 0.2 * cp / Pr ** 0.6 * (r * jnp.sqrt(V2 + 1e-12)) ** 0.8 * sig
        fza = -jnp.where(roz, h * Pr ** (2 / 3) / cp * si, 0.0) * vt * A
        cal = -jnp.where(qon, h * (Taw - tw), 0.0) * A
        N = rho.shape[0]
        return jnp.zeros((3, N), rho.dtype).at[:, c].add(fza.astype(rho.dtype)), jnp.zeros(N, rho.dtype).at[c].add(cal.astype(rho.dtype))
    return f


def paredes_2d(M, carpeta):
    """Caras de pared con calor o roce, o None. La normal sale de suavizar la escalera de celdas; con ella, cada cara cuenta
    como h·|n·e|, y la suma es el largo verdadero de la pared inclinada."""
    con_q, con_r = pide_pared(M["cont"])
    fl, h, nr = M["fl"], M["h"], M["nr"]
    if not (con_q | con_r).any():
        return None
    plano = M.get("plano")
    G = GO.gradiente_pared(M)
    pl = M.get("pluma")
    rc = (np.arange(nr) + 0.5) * h
    motor = fl if pl is None else fl & ~pl
    Dc = np.sqrt(8 * h * (motor * rc[None]).sum(1))                            # √(4A/π), A = 2π·Σ r·h
    if plano:                                                                  # el corte de un tubo redondo mide su diámetro
        Dc = h * motor.sum(1)
    C = {k: [] for k in ("c", "m", "n", "A", "D", "tag", "sr")}
    for d, b in ((0, M["bx"]), (1, M["br"])):
        for sg in (1, -1):                                                    # sg = +1: el gas está del lado de índice mayor
            i, j = np.nonzero((con_q | con_r)[b])
            ci, cj = (i if d == 0 else i) - (d == 0 and sg < 0), j - (d == 1 and sg < 0)
            ok = (ci >= 0) & (cj >= 0) & (ci < M["nx"]) & (cj < nr)
            ok[ok] = motor[ci[ok], cj[ok]]
            i, j, ci, cj = i[ok], j[ok], ci[ok], cj[ok]
            n = np.stack([G[0][ci, cj], G[1][ci, cj], 0.0 * ci], 1)
            nn = np.linalg.norm(n, axis=1, keepdims=True)
            e = np.zeros((len(i), 3)); e[:, d] = sg
            n = np.where(nn > 1e-6, n / np.maximum(nn, 1e-9), e)
            n = np.where((n * e).sum(1, keepdims=True) > 0.05, n, e)
            r = rc[cj] if d == 0 else j * h
            mi, mj = (np.floor(x).astype(int) for x in (ci + 0.5 + 1.0 * n[:, 0], np.abs(cj + 0.5 + 1.0 * n[:, 1])))
            if plano:
                r = np.full(len(cj), plano["prof"] * 1e-3)                    # área de la cara: h·L en vez de h·r
            dentro = (mi >= 0) & (mi < M["nx"]) & (mj < nr)
            dentro[dentro] = motor[mi[dentro], mj[dentro]]
            C["c"].append(ci * nr + cj); C["m"].append(np.where(dentro, mi * nr + mj, ci * nr + cj)); C["n"].append(n)
            C["A"].append(h * r * np.abs((n * e).sum(1))); C["D"].append(Dc[ci]); C["tag"].append(b[i, j])
            y = (j + 0.5 if d == 0 else j) * h * 1e3
            if plano:                                                          # distancia al eje, para leer la T del térmico
                y = np.hypot(M["r0"] * 1e3 + y, plano["desfase"])
            C["sr"].append(np.stack([(M["s0"] + (i if d == 0 else i + 0.5) * h) * 1e3, y], 1))
    P = {k: np.concatenate(v) for k, v in C.items()}
    P.update(q=con_q[P["tag"]], roz=con_r[P["tag"]], Tw=t_pared(carpeta, M["cont"], P["tag"], None, P["sr"]))
    return P


# ------------------------------------------------------------------------------------------- solver
def salida_blanda(M):
    """Cuánto jala hacia la presión ambiente la salida no reflejante, por celda recorrida: ver fantasma()."""
    return 0.25 / max(M["nx"], M["nr"])


def construir(M, gas, cfl, tau, Dt=0.0, liq=None):
    h, nx, nr = M["h"], M["nx"], M["nr"]
    fl = jnp.asarray(M["fl"])
    flf = fl.astype(float)
    rc = (jnp.arange(nr) + 0.5) * h
    rf = jnp.arange(nr + 1) * h
    V = (h * h * rc)[None, :] * jnp.ones((nx, 1))
    Sx = (h * rc)[None, :]
    Sr = (h * rf)[None, :]
    A = h * h
    if M.get("plano"):                                    # prismas de profundidad L: caras paralelas, sin fuentes de curvatura
        L = M["plano"]["prof"] * 1e-3
        V, Sx, Sr, A = jnp.full((nx, nr), h * h * L), jnp.full((1, nr), h * L), jnp.full((1, nr + 1), h * L), 0.0
    cpk = jnp.asarray(gas["cp"]); Rk = jnp.asarray(gas["R"])
    q, so, sf = gas["q"], gas["so"], gas["sf"]
    # pendientes permitidas: la celda y sus dos vecinas en esa dirección son de gas (junto a un contorno, primer orden)
    fx = jnp.pad(fl, ((1, 1), (0, 0)))
    okx = (fx[:-2] & fx[1:-1] & fx[2:]).astype(float)
    fr = jnp.concatenate([fl[:, :1], fl, jnp.zeros((nx, 1), bool)], axis=1)     # bajo el eje: espejo de j = 0
    okr = (fr[:, :-2] & fr[:, 1:-1] & fr[:, 2:]).astype(float)
    intx = (fl[1:] & fl[:-1]).astype(float)              # caras x con gas a los dos lados (nx−1, nr)
    intr = (fl[:, 1:] & fl[:, :-1]).astype(float)        # caras r interiores (nx, nr−1)

    def mezcla(Yo, Yf, Ya):
        Yp = 1 - Yo - Yf - Ya
        cp = Yo * cpk[0] + Yf * cpk[1] + Ya * cpk[2] + Yp * cpk[3]
        R = Yo * Rk[0] + Yf * Rk[1] + Ya * Rk[2] + Yp * Rk[3]
        return cp, R, cp / (cp - R)

    def prim(U):
        rho = jnp.maximum(U[0], 1e-6)
        u, v = U[1] / rho, U[2] / rho
        Yo = jnp.clip(U[4] / rho, 0.0, 1.0)
        Yf = jnp.clip(U[5] / rho, 0.0, 1.0 - Yo)
        Ya = jnp.clip(U[6] / rho, 0.0, 1.0 - Yo - Yf)
        _, _, g = mezcla(Yo, Yf, Ya)
        w = U[7] / rho
        p = (g - 1) * (U[3] - 0.5 * rho * (u * u + v * v + w * w) - rho * (Yo + Yf) * q)
        return jnp.stack([rho, u, v, jnp.maximum(p, 1e2), Yo, Yf, Ya, w])

    def cons(W):
        rho, u, v, p, Yo, Yf, Ya, w = W
        _, _, g = mezcla(Yo, Yf, Ya)
        Et = p / (g - 1) + rho * (Yo + Yf) * q + 0.5 * rho * (u * u + v * v + w * w)
        return jnp.stack([rho, rho * u, rho * v, Et, rho * Yo, rho * Yf, rho * Ya, rho * w])

    def flujo(W, nx_, nr_):
        rho, u, v, p, Yo, Yf, Ya, w = W
        _, _, g = mezcla(Yo, Yf, Ya)
        un = u * nx_ + v * nr_
        Et = p / (g - 1) + rho * (Yo + Yf) * q + 0.5 * rho * (u * u + v * v + w * w)
        return jnp.stack([rho * un, rho * u * un + p * nx_, rho * v * un + p * nr_, (Et + p) * un,
                          rho * Yo * un, rho * Yf * un, rho * Ya * un, rho * w * un])

    def hllc(WL, WR, nx_, nr_):
        def lado(W):
            rho, u, v, p, Yo, Yf, Ya, w = W
            _, _, g = mezcla(Yo, Yf, Ya)
            c = jnp.sqrt(g * p / rho)
            un = u * nx_ + v * nr_
            Et = p / (g - 1) + rho * (Yo + Yf) * q + 0.5 * rho * (u * u + v * v + w * w)
            U = jnp.stack([rho, rho * u, rho * v, Et, rho * Yo, rho * Yf, rho * Ya, rho * w])
            F = jnp.stack([rho * un, rho * u * un + p * nx_, rho * v * un + p * nr_, (Et + p) * un,
                           rho * Yo * un, rho * Yf * un, rho * Ya * un, rho * w * un])
            return rho, u, v, p, Yo, Yf, Ya, w, c, un, Et, U, F
        rL, uL, vL, pL, YoL, YfL, YaL, wL, cL, unL, EL, UL, FL = lado(WL)
        rR, uR, vR, pR, YoR, YfR, YaR, wR, cR, unR, ER, UR, FR = lado(WR)
        SL = jnp.minimum(unL - cL, unR - cR)
        SR = jnp.maximum(unL + cL, unR + cR)
        Ss = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / (rL * (SL - unL) - rR * (SR - unR))

        def estrella(r, u, v, p, Yo, Yf, Ya, w, un, Et, S):
            f = r * (S - un) / (S - Ss)
            return jnp.stack([f, f * (u + (Ss - un) * nx_), f * (v + (Ss - un) * nr_),
                              f * (Et / r + (Ss - un) * (Ss + p / (r * (S - un)))), f * Yo, f * Yf, f * Ya, f * w])
        UsL = estrella(rL, uL, vL, pL, YoL, YfL, YaL, wL, unL, EL, SL)
        UsR = estrella(rR, uR, vR, pR, YoR, YfR, YaR, wR, unR, ER, SR)
        return jnp.where(SL >= 0, FL, jnp.where(Ss >= 0, FL + SL * (UsL - UL), jnp.where(SR > 0, FR + SR * (UsR - UR), FR)))

    pared = fuente_pared(mezcla, M["pared"]) if M.get("pared") is not None else None
    kap = salida_blanda(M)                                # salida no reflejante: ver fantasma()

    def minmod(a, b):
        return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)

    def espejo(Wf, nox, nor):
        """Pared deslizante: el mismo gas con la velocidad normal invertida (el giro sigue)."""
        rho, u, v, p, Yo, Yf, Ya, w = Wf
        un = u * nox + v * nor
        return jnp.stack([rho, u - 2 * un * nox, v - 2 * un * nor, p, Yo, Yf, Ya, w])

    def fantasma(Wf, b, nox, nor):
        """Estado al otro lado de una cara de contorno. (nox, nor): normal que sale del gas."""
        rho, u, v, p, Yo, Yf, Ya, w = Wf
        un = u * nox + v * nor
        pared = espejo(Wf, nox, nor)
        # entrada a presión total: expansión isentrópica desde el depósito hasta la presión del interior
        _, Ri, gi = mezcla(b["Yo"], b["Yf"], 0.0)
        p0 = jnp.maximum(b["P1"], 1e3)
        # Por la cara de un depósito no pasa gas a más de Mach 1: para acelerarlo más hace falta un conducto que se abra. Si adentro hay menos que la
        # presión crítica p* = p0·(2/(γ+1))^(γ/(γ−1)), la cara se queda en p* y el caudal en su máximo (estrangulado), en lugar de seguir bajando.
        pe = jnp.clip(p, p0 * (2 / (gi + 1)) ** (gi / (gi - 1)), p0 * (1 - 1e-6))
        M2 = 2 / (gi - 1) * ((p0 / pe) ** ((gi - 1) / gi) - 1)
        Te = b["P2"] / (1 + 0.5 * (gi - 1) * M2)
        Ve = jnp.sqrt(M2 * gi * Ri * Te)
        ent_p = jnp.stack([pe / (Ri * Te), -Ve * nox, -Ve * nor, pe, b["Yo"] + 0 * pe, b["Yf"] + 0 * pe, 0 * pe, 0 * pe])
        # entrada de caudal: p del interior, T dada, ρ·u_n = G hacia dentro; con swirl, u_θ = u_n·tan α
        rm = p / (Ri * jnp.maximum(b["P2"], 1.0))
        Vm = b["P1"] / rm
        ent_m = jnp.stack([rm, -Vm * nox, -Vm * nor, p, b["Yo"] + 0 * p, b["Yf"] + 0 * p, 0 * p, Vm * b["Tw"]])
        # salida (borde abierto)
        _, _, g = mezcla(Yo, Yf, Ya)
        c = jnp.sqrt(g * p / rho)
        pa = jnp.maximum(b["P1"], 1e2)
        # no reflejante (C = 1): imponer p_amb en el borde devuelve cada onda hacia dentro con el signo cambiado. Si en cambio el
        # fantasma copia la presión del gas, la onda sale sin eco, pero nada sujeta la presión media. Se copia y se la jala
        # poco a poco hacia p_amb: una fracción 0.25·h/L por celda recorrida, o sea en ~4 viajes de onda a lo largo del dominio.
        pn = p - kap * (p - pa)
        sale = Wf.at[3].set(jnp.where((un < c) & (b["C"] != 2), jnp.where(b["C"] == 1, pn, pa), p))
        ga = cpk[2] / (cpk[2] - Rk[2])
        pi = jnp.minimum(p, pa)
        M2a = 2 / (ga - 1) * ((pa / pi) ** ((ga - 1) / ga) - 1)
        Ta = jnp.maximum(b["P2"], 1.0) / (1 + 0.5 * (ga - 1) * M2a)
        Va = jnp.sqrt(M2a * ga * Rk[2] * Ta)
        entra = jnp.stack([pi / (Rk[2] * Ta), -Va * nox, -Va * nor, pi, 0 * pi, 0 * pi, 1 + 0 * pi, 0 * pi])
        entra = jnp.where(b["C"] == 1, jnp.stack([pn / (Rk[2] * jnp.maximum(b["P2"], 1.0)), u, v, pn, 0 * pi, 0 * pi, 1 + 0 * pi, w]), entra)
        salida = jnp.where(un >= 0, sale, entra)
        t = b["tipo"]
        return jnp.where(t == 2, ent_m, jnp.where(t == 3, ent_p, jnp.where(t == 4, salida, pared)))

    def caras(WL, WR, b, nfx, nfr):
        """Flujo en las caras de una dirección; (nfx, nfr) es la normal de la cara (de L a R).
        Los fantasmas se calculan solo en las caras de contorno (índices b["idx"]) y se escriben en su lugar."""
        forma = WL.shape
        act = b["act"]
        WL, WR = WL.reshape(NV, -1)[:, act], WR.reshape(NV, -1)[:, act]
        i, lado = b["idx_a"], b["lado"]
        L, R = WL[:, i], WR[:, i]
        Wf = jnp.where(lado > 0, R, L)
        G = fantasma(Wf, b, -lado * nfx, -lado * nfr)
        WL = WL.at[:, i].set(jnp.where(lado > 0, G, L))
        WR = WR.at[:, i].set(jnp.where(lado < 0, G, R))
        F = hllc(WL, WR, nfx, nfr)
        Fb = jnp.where(b["tipo"] == 2, flujo(G, nfx, nfr), F[:, i])
        if M["parcial"]:            # cara abierta en una fracción φ: por φ entra el flujo de la condición y el resto es pared
            E_ = espejo(Wf, -lado * nfx, -lado * nfr)
            Fp = hllc(jnp.where(lado > 0, E_, L), jnp.where(lado < 0, E_, R), nfx, nfr)
            Fb = b["Ab"] * Fb + (1 - b["Ab"]) * Fp
        F = F.at[:, i].set(Fb)
        return jnp.zeros((NV, forma[1] * forma[2])).at[:, act].set(F).reshape(forma)

    def difusion(W):
        """Mezcla turbulenta (Fick, Le = 1): J_k = −ρ·D_t·∂Y_k/∂n para cada especie, y en la energía la entalpía
        que acarrean, Σ h_k·J_k (con h_k = cp_k·T + energía química), más la conducción −ρ·cp·D_t·∂T/∂n.
        Solo en caras con gas a los dos lados; en los contornos no hay flujo difusivo."""
        rho, Yo, Yf, Ya = W[0], W[4], W[5], W[6]
        cp, R, _ = mezcla(Yo, Yf, Ya)
        T = W[3] / (rho * R)
        def una(eje, S_, m_):
            d = lambda a: (jax.lax.slice_in_dim(a, 1, None, axis=eje) - jax.lax.slice_in_dim(a, 0, -1, axis=eje)) / h
            med = lambda a: 0.5 * (jax.lax.slice_in_dim(a, 1, None, axis=eje) + jax.lax.slice_in_dim(a, 0, -1, axis=eje))
            rf, Tf, cpf = med(rho), med(T), med(cp)
            Jo, Jf, Ja = -rf * Dt * d(Yo), -rf * Dt * d(Yf), -rf * Dt * d(Ya)
            Jp = -(Jo + Jf + Ja)
            JE = Jo * (cpk[0] * Tf + q) + Jf * (cpk[1] * Tf + q) + Ja * cpk[2] * Tf + Jp * cpk[3] * Tf - rf * cpf * Dt * d(T)
            J = jnp.stack([JE, Jo, Jf, Ja]) * m_
            pad = [(0, 0), (0, 0), (0, 0)]
            pad[eje + 1] = (1, 1)
            return jnp.pad(J, pad) * S_
        return una(0, Sx, intx), una(1, Sr, intr)

    def rhs(U, B):
        W = prim(U)
        # x: celdas con un borde replicado a cada lado
        Wp = jnp.pad(W, ((0, 0), (1, 1), (0, 0)), mode="edge")
        s = minmod(Wp[:, 1:-1] - Wp[:, :-2], Wp[:, 2:] - Wp[:, 1:-1]) * okx
        sp = jnp.pad(s, ((0, 0), (1, 1), (0, 0)))
        Fx = caras(Wp[:, :-1] + 0.5 * sp[:, :-1], Wp[:, 1:] - 0.5 * sp[:, 1:], B["x"], 1.0, 0.0) * Sx
        # r: bajo el eje el espejo (v → −v); arriba, borde replicado
        esp = W[:, :, :1].at[2].multiply(-1).at[7].multiply(-1)      # bajo el eje: v y w cambian de signo
        Wq = jnp.concatenate([esp, W, W[:, :, -1:]], axis=2)
        s = minmod(Wq[:, :, 1:-1] - Wq[:, :, :-2], Wq[:, :, 2:] - Wq[:, :, 1:-1]) * okr
        sq = jnp.pad(s, ((0, 0), (0, 0), (1, 1)))
        Fr = caras(Wq[:, :, :-1] + 0.5 * sq[:, :, :-1], Wq[:, :, 1:] - 0.5 * sq[:, :, 1:], B["r"], 0.0, 1.0) * Sr
        if Dt > 0:
            Jx, Jr = difusion(W)
            Fx = Fx.at[3:7].add(Jx)
            Fr = Fr.at[3:7].add(Jr)
        div = (Fx[:, 1:] - Fx[:, :-1]) + (Fr[:, :, 1:] - Fr[:, :, :-1])
        rho, Yo, Yf = W[0], W[4], W[5]
        om = rho * jnp.minimum(Yo / so, Yf / sf) / tau
        # con giro: fuerza centrífuga ρw²/r en la ecuación radial y −ρ·v·w/r en la tangencial (por radián, ×r·h²)
        w = W[7]
        src = (jnp.zeros_like(U).at[2].set((W[3] + rho * w * w) * A).at[4].set(-so * om * V).at[5].set(-sf * om * V)
               .at[7].set(-rho * W[2] * w * A))
        if pared is not None:
            P_ = W.reshape(NV, -1)
            fz, qw = pared(P_[0], P_[jnp.array([1, 2, 7])], P_[3], P_[4], P_[5], P_[6])
            src = src.at[jnp.array([1, 2, 7])].add(fz.reshape(3, nx, nr)).at[3].add(qw.reshape(nx, nr))
        return (src - div) / V * flf, W, Fx, Fr

    def dt_de(W):
        _, _, g = mezcla(W[4], W[5], W[6])
        c = jnp.sqrt(g * W[3] / W[0])
        lam = ((jnp.abs(W[1]) + c) + (jnp.abs(W[2]) + c)) / h
        dt = cfl / jnp.max(jnp.where(fl, lam, 0.0))
        # difusión explícita: estable si Δt < h²/(4·D) en 2D; con margen
        return jnp.minimum(dt, 0.2 * h * h / Dt) if Dt > 0 else dt

    def paso(U, B):
        k1, W, _, _ = rhs(U, B)
        dt = dt_de(W)
        U1 = U + dt * k1
        k2, _, _, _ = rhs(U1, B)
        return 0.5 * (U + U1 + dt * k2), dt

    @jax.jit
    def avanzar(U, t, n, B):
        def cuerpo(_, c):
            U, t, _ = c
            U, dt = paso(U, B)
            return U, t + dt, dt
        return jax.lax.fori_loop(0, n, cuerpo, (U, t, 0.0))

    gotas = GO.construir(M, liq, dict(mezcla=mezcla), dict(v=(1, 2, 7), p=3, Y=(4, 5, 6)), gas, M["vuelta"] * V, jnp.float64) if liq else None

    @jax.jit
    def avanzar_g(U, P, t, n, B):
        """Con gotas: el gas da su paso y después las gotas el suyo, con el gas del principio del paso."""
        def cuerpo(_, c):
            U, P, t, _ = c
            W = prim(U)
            U, dt = paso(U, B)
            U, P = gotas["paso"](U, P, W, dt)
            return U, P, t + dt, dt
        return jax.lax.fori_loop(0, n, cuerpo, (U, P, t, 0.0))

    return dict(prim=prim, cons=cons, rhs=jax.jit(rhs), avanzar=avanzar, avanzar_g=avanzar_g, gotas=gotas, mezcla=mezcla, V=V, Sx=Sx, Sr=Sr, dt_de=dt_de, pared=pared)


def a_jnp(B):
    return {d: {k: jnp.asarray(v) for k, v in b.items() if k != "tag"} for d, b in B.items()}


# ------------------------------------------------------------------------------------------- estado inicial
def mascara_pluma(M, carpeta):
    """Celdas del recinto (al otro lado de la boca que el motor), o None si no hay recinto."""
    f = pathlib.Path(carpeta) / "gas_seccion.json"
    sec = json.loads(f.read_text()) if f.exists() else {}
    rec, eje = sec.get("recinto") or {}, sec.get("eje")
    tapa = next((t for t in sec.get("tapas", []) if t["id"] == rec.get("desde")), None)
    if not (rec.get("on") and eje and tapa):
        return None
    o, a = np.array(eje["o"]), np.array(eje["a"])
    s = M["s0"] + (np.arange(M["nx"]) + 0.5) * M["h"]
    s_tapa = float((np.array(tapa["centro"]) - o) @ a) * 1e-3
    s_sem = float((np.array(sec["semilla"]) - o) @ a) * 1e-3
    return ((s - s_tapa) * (s_sem - s_tapa) < 0)[:, None] & M["fl"]


def estado_inicial(M, gas, S, modo, p_ini):
    W = np.zeros((NV, M["nx"], M["nr"]))
    pa = E.OPERACION["p_amb_psi"] * PSI
    aire = np.full((M["nx"], M["nr"]), modo == "aire")
    if M.get("pluma") is not None:
        aire |= M["pluma"]
    Rp, Ra = gas["R"][3], gas["R"][2]
    W[0] = np.where(aire, pa / (Ra * T_AMB), p_ini / (Rp * gas["Tc"]))
    W[3] = np.where(aire, pa, p_ini)
    W[6] = np.where(aire, 1.0, 0.0)
    return S["cons"](jnp.asarray(W))


# ------------------------------------------------------------------------------------------- diagnóstico y salida
def construir_diag(M, S):
    K = M["K"]
    tag_x, tag_r = jnp.asarray(M["bx"]), jnp.asarray(M["br"])
    B = M["B"]
    lx, lr = jnp.asarray(B["x"]["lado"]), jnp.asarray(B["r"]["lado"])
    out_x, out_r = B["x"]["tipo"] == 4, B["r"]["tipo"] == 4
    # Con recinto, el empuje se mide en la boca y no en el borde lejano: ahí también cuenta el aire que el chorro pone en
    # marcha mientras arranca. Y la cámara es solo el lado del motor. boca = +1/−1 en las caras entre motor y pluma.
    pl = M.get("pluma")
    motor = M["fl"] if pl is None else M["fl"] & ~pl
    boca = np.zeros((M["nx"] + 1, M["nr"]))
    if pl is not None:
        boca[1:-1] = (motor[:-1] & pl[1:]).astype(float) - (pl[:-1] & motor[1:]).astype(float)
        mp = np.zeros((M["nx"] + 2, M["nr"]), bool); mp[1:-1] = pl
        mr = np.zeros((M["nx"], M["nr"] + 2), bool); mr[:, 1:-1] = pl
        out_x, out_r = out_x & ~(mp[:-1] | mp[1:]), out_r & ~(mr[:, :-1] | mr[:, 1:])
    boca, motor, out_x, out_r = (jnp.asarray(x) for x in (boca, motor, out_x, out_r))
    p_amb = E.OPERACION["p_amb_psi"] * PSI
    if pl is not None and (M["cod"] == 4).any():
        p_amb = float(M["P1"][M["cod"] == 4][0])
    pout_x = jnp.asarray(B["x"]["P1"])
    # celdas pegadas a cada entrada: su presión es la de alimentación (con la de cámara da la caída del inyector)
    ents = [k for k in range(1, K + 1) if M["cod"][k] in (2, 3)]
    pegadas = []
    for k in ents:
        m = np.zeros((M["nx"], M["nr"]))
        ex = M["bx"] == k
        m += ex[:-1] + ex[1:]
        er = M["br"] == k
        m += er[:, :-1] + er[:, 1:]
        pegadas.append((m > 0) & M["fl"])
    pegadas = jnp.asarray(np.array(pegadas) if ents else np.zeros((0, M["nx"], M["nr"]), bool))
    fl = jnp.asarray(M["fl"])
    V = S["V"]
    vuelta = M.get("vuelta", 2 * math.pi)                 # por radián → vuelta completa; en un corte plano V y S ya llevan su L

    @jax.jit
    def diag(U, B):
        _, W, Fx, Fr = S["rhs"](U, B)
        mx = (lx * Fx[0]).ravel()
        mr = (lr * Fr[0]).ravel()
        mdot = vuelta * (jnp.zeros(K + 1).at[tag_x.ravel()].add(mx).at[tag_r.ravel()].add(mr))
        Fax = jnp.where(out_x, -lx * (Fx[1] - pout_x * S["Sx"]), 0.0).sum() + jnp.where(out_r, -lr * Fr[1], 0.0).sum()
        Fax = Fax + (boca * (Fx[1] - p_amb * S["Sx"])).sum()
        cp, R, g = S["mezcla"](W[4], W[5], W[6])
        T = W[3] / (W[0] * R)
        c = jnp.sqrt(g * W[3] / W[0])
        Mach = jnp.sqrt(W[1] ** 2 + W[2] ** 2 + W[7] ** 2) / c
        # la cámara es donde está casi todo el gas lento: lo que queda cerca de su mediana por volumen (ver construir_diag de cfd_general_3d.py)
        lento = motor & (Mach < 0.3)
        lento = jnp.where(lento.any(), lento, motor)
        orden = jnp.argsort(W[3].ravel())
        ac = jnp.cumsum(jnp.where(lento, V, 0.0).ravel()[orden])
        med = W[3].ravel()[orden[jnp.searchsorted(ac, 0.5 * ac[-1])]]
        cam = lento & (jnp.abs(W[3] - med) <= 0.25 * med)
        pc = jnp.sum(jnp.where(cam, W[3] * V, 0)) / jnp.maximum(jnp.sum(jnp.where(cam, V, 0)), 1e-30)
        p_ent = jnp.sum(jnp.where(pegadas, W[3] * V, 0), axis=(1, 2)) / jnp.maximum(jnp.sum(jnp.where(pegadas, V, 0), axis=(1, 2)), 1e-30)
        pm = jnp.sum(jnp.where(fl, W[3] * V, 0)) / jnp.sum(jnp.where(fl, V, 0))
        masa = vuelta * jnp.sum(jnp.where(fl, W[0] * V, 0))
        aire = fl & (W[6] > 0.95)
        M_aire = jnp.max(jnp.where(aire, Mach, 0.0))
        Yp = 1 - W[4] - W[5] - W[6]
        return dict(mdot=mdot, mboca=vuelta * (boca * Fx[0]).sum(), empuje=vuelta * Fax, pc=pc, p_ent=p_ent, pm=pm, masa=masa, Tmax=jnp.max(jnp.where(fl, T, 0)),
                    Mmax=jnp.max(jnp.where(fl, Mach, 0)), M_aire=M_aire, T=T, p=W[3], M=Mach, Yp=Yp, u=W[1], v=W[2], w=W[7],
                    wmax=jnp.max(jnp.where(fl, jnp.abs(W[7]), 0)),
                    sin_quemar=vuelta * jnp.sum(jnp.where(fl, W[0] * (W[4] + W[5]) * V, 0)))
    diag.entradas = [M["cont"][k - 1]["n"] for k in ents]
    return diag


CMAPS = {"T": "inferno", "p": "viridis", "M": "plasma", "Y": "cividis", "G": "coolwarm"}


def imagenes(d, M, carpeta, rangos, voltear, liq=None):
    import matplotlib
    from PIL import Image
    fl = M["fl"]
    for k, campo in (("T", d["T"]), ("p", np.asarray(d["p"]) / PSI), ("M", d["M"]), ("Y", d["Yp"]), ("G", d["w"])):
        a = np.asarray(campo)
        lo, hi = rangos[k]
        x = np.clip((a - lo) / max(hi - lo, 1e-30), 0, 1)
        rgba = (matplotlib.colormaps[CMAPS[k]](x) * 255).astype(np.uint8)
        if liq is not None:
            rgba = GO.pintar_gotas(rgba, *liq)
        rgba[..., 3] = np.where(fl, 255, 0)
        img = np.transpose(rgba, (1, 0, 2))[::-1]                    # filas = r, de arriba (r máx) al eje
        if not M.get("plano"):
            img = np.concatenate([img, img[::-1]], axis=0)           # espejo: el corte completo
        if voltear:
            img = img[:, ::-1]
        Image.fromarray(img, "RGBA").save(carpeta / f"vivo_{k}.png")


def recortar(serie, t, sal):
    """Deja la serie y los cuadros hasta el instante del estado guardado. La serie se escribe antes que el estado: si el proceso
    murió entre las dos, sobra un cuadro que al continuar saldría repetido."""
    n = sum(1 for x in serie["t_ms"] if x <= t * 1e3 + 1e-4)
    corta = lambda o: {k: corta(v) for k, v in o.items()} if isinstance(o, dict) else o[:n]
    for f in (sal / "campos").glob("f_*.npz"):
        if int(f.stem[2:]) >= n:
            f.unlink()
    return corta(serie)


def en_regimen(serie, masa_kg, tol):
    """¿El motor ya funciona estable? Devuelve (sí/no, desbalance, deriva de Pc, tiempo de residencia en ms).

    La masa de gas dentro del motor cambia según dm/dt = ṁ_entra − ṁ_sale: en régimen los dos son iguales. Pero basta que se
    crucen un instante para que coincidan, así que se pide durante un tiempo de residencia completo, t_r = m/ṁ: lo que tarda el
    gas que entra en reemplazar a todo el que había, o sea lo que tarda la cámara en olvidar cómo arrancó. Se comparan
    promedios (no instantes) para que un chorro que oscila alrededor de un valor fijo también cuente como estable."""
    t = np.array(serie["t_ms"])
    ent = sum(np.maximum(0.0, np.array(v)) for v in serie["mdot"].values()) if serie["mdot"] else np.zeros(len(t))
    sale = np.array(serie["mdot_boca"]) if "mdot_boca" in serie else sum(np.maximum(0.0, -np.array(v)) for v in serie["mdot"].values())
    if "liquido" in serie:                                    # las gotas que se van sin evaporar también son masa que sale
        sale = sale + np.array(serie["liquido"]["escape_kgs"])
    if len(t) < 6 or ent[-1] <= 0:
        return False, None, None, None
    t_r = masa_kg / ent[-1] * 1e3
    q = t >= t[-1] - t_r
    if t[-1] - t[0] < 1.5 * t_r or q.sum() < 5:
        return False, None, None, t_r
    pc, m = np.array(serie["pc_psi"])[q], q.sum() // 2
    des = abs(float((sale[q] - ent[q]).mean() / ent[q].mean()))
    der = abs(float(pc[-m:].mean() / max(pc[:m].mean(), 1e-9) - 1))
    return des < tol and der < tol, des, der, t_r


def parar_por_regimen(tol, serie, U, vol_motor, info):
    if tol <= 0:
        return False
    masa = float((np.asarray(U[0]) * vol_motor).sum()) + (serie["liquido"]["liquido_g"][-1] * 1e-3 if "liquido" in serie else 0.0)
    si, des, der, t_r = en_regimen(serie, masa, tol)
    if des is not None:
        info["regimen"] = dict(ok=bool(si), desbalance=des, deriva=der, t_residencia_ms=t_r, tol=tol)
    if si:
        print(f"en régimen: desbalance {100 * des:.2f} %, deriva de Pc {100 * der:.2f} % en un tiempo de residencia ({t_r:.3f} ms)", flush=True)
    return si


def main():
    O = E.OPERACION
    ap = argparse.ArgumentParser()
    ap.add_argument("--proyecto", required=True)
    ap.add_argument("--t-fin-ms", type=float, default=1.0)
    ap.add_argument("--dt-guardar-ms", type=float, default=0.025)
    ap.add_argument("--cfl", type=float, default=E.CFD["cfl"])
    ap.add_argument("--tau-ms", type=float, default=O.get("tau_combustion_ms", 0.3))
    ap.add_argument("--of", type=float, default=O["OF"])
    ap.add_argument("--reaccion", default=E.REACCIONES["activa"], help="preset de entradas.REACCIONES")
    ap.add_argument("--p-ini-psi", type=float, default=O["Pc_psi"])
    ap.add_argument("--inicial", default="camara", choices=["camara", "aire"])
    ap.add_argument("--d-turb", type=float, default=0.01, help="difusividad turbulenta de especies y calor (m²/s); 0 = Euler puro")
    ap.add_argument("--continuar", action="store_true")
    ap.add_argument("--parar-regimen", type=float, default=0.0, metavar="TOL", help="terminar antes de t-fin si el motor ya está estable (p. ej. 0.01 = 1 %%); 0 = no")
    ap.add_argument("--banco", type=int, default=0, help="solo medir: da N pasos, dice cuánto tarda y sale")
    a = ap.parse_args()
    carpeta = pathlib.Path(a.proyecto)
    sal = carpeta / "cfd"
    sal.mkdir(exist_ok=True)
    (sal / "campos").mkdir(exist_ok=True)
    t0 = time.time()
    progreso(0.0, "equilibrio químico")
    p_ini = a.p_ini_psi * PSI
    M = cargar(carpeta, a.of, T_AMB)
    gas = modelo_gas(a.of, p_ini, O["T_inyeccion_K"], a.reaccion, GO.lados_liquidos(M["cont"]))
    if a.continuar and (sal / "serie.json").exists():
        misma_reaccion(json.loads((sal / "serie.json").read_text())["info"], gas)
    for f in (sal / "campos").glob("*.npz"):
        if not (a.continuar and (sal / "estado_final.npz").exists()) and not a.banco:
            f.unlink()
    print(f"gas: {gas['nombre']} · Tc {gas['Tc']:.0f} K · γ productos {gas['gamma_p']:.3f} · q {gas['q'] / 1e6:.2f} MJ/kg · {gas['composicion']}", flush=True)
    M["pluma"] = mascara_pluma(M, carpeta)
    print(f"malla: {M['nx']} × {M['nr']} · h {M['h'] * 1e3} mm · {int(M['fl'].sum())} celdas de gas", flush=True)
    if M["plano"]:
        print(f"corte plano a θ = {M['plano']['theta']:g}° (desfase {M['plano']['desfase']:g} mm) · profundidad L = {M['plano']['prof']:.2f} mm", flush=True)
    for k, c in enumerate(M["cont"], start=1):
        extra = ""
        if c["t"] == "in_m" and not GO.es_liquida(c):
            extra = f" · G = ṁ/A = {M['P1'][k]:.0f} kg/(m²·s) sobre {M['area'][k] * 1e6:.1f} mm²"
            if M["Tw"][k]:
                extra += f" · giro u_θ/u_n = {M['Tw'][k]:.3f} (α = {math.degrees(math.atan(M['Tw'][k])):.1f}°)"
        print(f"  contorno {k}: {c['n']} ({c['t']}){extra}", flush=True)
    M["pared"] = paredes_2d(M, carpeta)
    if M["pared"] is not None:
        P = M["pared"]
        print(f"pared: {len(P['c']):,} caras con {' y '.join(t for t, x in (('roce', P['roz'].any()), ('calor', P['q'].any())) if x)}"
              + (f" · T_pared {P['Tw'][P['q']].min():.0f} a {P['Tw'][P['q']].max():.0f} K" if P["q"].any() else ""), flush=True)
    liq = GO.preparar(M, gas, E.REACCIONES["presets"][gas["clave"]], p_ini, carpeta, print)
    S = construir(M, gas, a.cfl, a.tau_ms * 1e-3, a.d_turb, liq)
    P = S["gotas"]["iniciar"]() if liq else None
    diario = GO.Diario(S["gotas"]) if liq else None
    print(f"difusión turbulenta D_t = {a.d_turb} m²/s" + (" (Euler puro: sin mezcla salvo la numérica)" if a.d_turb <= 0 else ""), flush=True)
    B = a_jnp(M["Bc"])
    diag = construir_diag(M, S)
    # orientación de las imágenes: entradas a la izquierda
    s_c = M["s0"] + (np.arange(M["nx"]) + 0.5) * M["h"]
    ent = np.isin(M["cod"], [2, 3])[M["bx"]].any(axis=1)
    ent_r = np.isin(M["cod"], [2, 3])[M["br"]].any(axis=1)
    sx = np.concatenate([np.arange(M["nx"] + 1)[ent] * M["h"] + M["s0"], s_c[ent_r]])
    voltear = bool(len(sx) and sx.mean() > s_c.mean())

    # ---- comprobación 1: presión uniforme y gas quieto, con todos los contornos como pared
    progreso(0.02, "compilando (JAX)")
    Bp = {d: dict(b, tipo=jnp.ones_like(b["tipo"])) for d, b in B.items()}
    Wq = np.zeros((NV, M["nx"], M["nr"]))
    Wq[0], Wq[3] = 1e6 / (gas["R"][3] * 2000.0), 1e6
    Uq = S["cons"](jnp.asarray(Wq))
    k, _, _, _ = S["rhs"](Uq, Bp)
    res = float(jnp.max(jnp.abs(k[1:3])) * M["h"] / 1e6)
    print(f"prueba de equilibrio (p uniforme, gas quieto, todo pared): residuo {res:.1e} (debe ser ~1e-11 o menos)", flush=True)

    U = estado_inicial(M, gas, S, a.inicial, p_ini)
    cpu = CP.Paso2D(M, gas, a.cfl, a.tau_ms * 1e-3, a.d_turb, salida_blanda(M)) if CP.sirve() and jax.devices()[0].platform == "cpu" else None
    if cpu:
        print("sin GPU: el paso va compilado para el procesador (numba)", flush=True)
    cpu_g = CP.con_gotas(cpu, S) if cpu and liq else None

    def avanzar(U, P, t, n):
        if cpu_g:
            U, P, tj, dtj = cpu_g(U, P, n)
            return U, P, t + tj, dtj
        if cpu:
            U, tj, dtj = cpu.avanzar(U, n)
            return jnp.asarray(U), None, t + tj, dtj
        return S["avanzar_g"](U, P, t, n, B) if liq else (lambda r: (r[0], None, r[1], r[2]))(S["avanzar"](U, t, n, B))

    if a.banco:
        U, P, ta, _ = avanzar(U, P, 0.0, a.banco); jax.block_until_ready(U)
        t1 = time.time()
        U, P, tb, _ = avanzar(U, P, ta, a.banco); jax.block_until_ready(U)
        s, dt = (time.time() - t1) / a.banco, float(tb - ta) / a.banco
        print(f"banco: {s * 1e3:.2f} ms por paso · Δt {dt * 1e9:.1f} ns · {s / dt * 1e-3 / 60:.1f} min por ms simulado", flush=True)
        return
    if not a.continuar or not (sal / "estado_final.npz").exists():
        guardar_origen(carpeta, sal, "malla_2d.npz")
    t = 0.0
    serie = dict(t_ms=[], pc_psi=[], pm_psi=[], empuje_N=[], Tmax=[], Mmax=[], M_aire=[], masa_g=[], sin_quemar_g=[], wmax=[],
                 mdot={c["n"]: [] for c in M["cont"] if c["t"] in ("in_m", "in_p", "out")}, p_entrada={n: [] for n in diag.entradas})
    if M.get("pluma") is not None:
        serie["mdot_boca"] = []
    if M["pared"] is not None:
        serie.update(Q_pared_kW=[], F_roce_N=[])
    if liq:
        serie["liquido"] = GO.Diario.vacia(liq)
    if a.continuar and (sal / "estado_final.npz").exists():
        D = np.load(sal / "estado_final.npz")
        s_old = json.loads((sal / "serie.json").read_text())
        if (s_old["info"].get("plano") or None) != (M["plano"] or None):
            raise SystemExit("el corte 2D cambió desde la corrida anterior: lanza una nueva en vez de continuar")
        if D["U"].shape != U.shape or set(s_old["serie"]) != set(serie) or set(s_old["serie"]["mdot"]) != set(serie["mdot"]):
            raise SystemExit("la malla o los grupos cambiaron desde la corrida anterior: lanza una nueva en vez de continuar")
        P = GO.de_disco(D, P)
        U, t, serie = jnp.asarray(D["U"]), float(D["t"]), recortar(s_old["serie"], float(D["t"]), sal)
        if liq:
            diario.seguir(P, t)
        if (s_old["info"].get("regimen") or {}).get("ok"):
            a.parar_regimen = 0.0                             # ya estaba estable: si se continúa es para ver más tiempo
        print(f"continuando desde t = {t * 1e3:.3f} ms", flush=True)
    t_fin = a.t_fin_ms * 1e-3 + (t if a.continuar else 0.0)
    vol_motor = M["vuelta"] * np.asarray(S["V"]) * (M["fl"] if M.get("pluma") is None else M["fl"] & ~np.asarray(M["pluma"]))
    dtg = a.dt_guardar_ms * 1e-3
    rangos = dict(T=[250.0, float(math.ceil(1.25 * gas["Tc"] / 100) * 100)], p=[0.0, float(p_ini * 1.8) / PSI], M=[0.0, 3.5], Y=[0.0, 1.0], G=list(E.RENDER["giro_escala"]))
    info = dict(dispositivo=jax.devices()[0].platform, reaccion=gas["clave"], reaccion_n=gas["nombre"], Tc=gas["Tc"], of=a.of, tau_ms=a.tau_ms, cfl=a.cfl, d_turb=a.d_turb, p_ini_psi=a.p_ini_psi, inicial=a.inicial, h_mm=M["h"] * 1e3,
                nx=M["nx"], nr=M["nr"], celdas=int(M["fl"].sum()), residuo_equilibrio=res, gas=dict(composicion=gas["composicion"],
                gamma_p=gas["gamma_p"], MW_p=gas["MW_p"]), contornos=[dict(n=c["n"], t=c["t"], c=c["c"]) for c in M["cont"] if c["t"] != "eje"],
                rangos=rangos, voltear=voltear, cmaps=CMAPS, t_fin_ms=t_fin * 1e3)
    if M["plano"]:
        info.update(plano=M["plano"], r0_mm=M["r0"] * 1e3)
    if liq:
        info.update(liquido=GO.resumen(S["gotas"], liq), liquidos=gas["liquidos"])

    def guardar(U, P, t, n_pasos, dt):
        d = diag(U, B)
        md_l, F_l, rho_l = diario.anotar(P, S["prim"](U), t, serie) if liq else ({}, np.zeros(3), None)
        serie["t_ms"].append(round(t * 1e3, 5))
        serie["pc_psi"].append(round(float(d["pc"]) / PSI, 3))
        serie["pm_psi"].append(round(float(d["pm"]) / PSI, 3))
        serie["empuje_N"].append(round(abs(float(d["empuje"]) + F_l[0]), 3))       # más lo que se llevan las gotas que escapan
        serie["Tmax"].append(round(float(d["Tmax"]), 1))
        serie["Mmax"].append(round(float(d["Mmax"]), 3))
        serie["M_aire"].append(round(float(d["M_aire"]), 3))
        serie["masa_g"].append(round(float(d["masa"]) * 1e3, 5))
        serie["sin_quemar_g"].append(round(float(d["sin_quemar"]) * 1e3, 5))
        serie["wmax"].append(round(float(d["wmax"]), 2))
        if M["pared"] is not None:                       # por radián → vuelta completa
            W = S["prim"](U).reshape(NV, -1)
            fz, qw = S["pared"](W[0], W[jnp.array([1, 2, 7])], W[3], W[4], W[5], W[6])
            serie["Q_pared_kW"].append(round(-M["vuelta"] * float(qw.sum()) / 1e3, 4))
            serie["F_roce_N"].append(round(abs(M["vuelta"] * float(fz[0].sum())), 4))
        if "mdot_boca" in serie:
            serie["mdot_boca"].append(round(float(d["mboca"]), 5))
        for n_, v_ in zip(diag.entradas, np.asarray(d["p_ent"])):
            serie["p_entrada"][n_].append(round(float(v_) / PSI, 3))
        md = np.asarray(d["mdot"])
        for k, c in enumerate(M["cont"], start=1):
            if c["n"] in serie["mdot"]:
                serie["mdot"][c["n"]].append(round(md_l.get(c["n"], float(md[k])), 5))
        extra = {}
        if liq:
            rho_l = rho_l.reshape(M["nx"], M["nr"])
            extra = dict(liq=rho_l.astype(np.float32), liq_ref=float(np.asarray(U[0])[M["fl"]].mean()))
        imagenes(d, M, sal, rangos, voltear, (rho_l, extra["liq_ref"]) if liq else None)
        n = len(serie["t_ms"]) - 1
        CU.guardar(sal / "campos" / f"f_{n:04d}.npz", compacto=E.CFD["volumen_tipo"] == "compacto", t=t, T=np.asarray(d["T"], np.float32), p=np.asarray(d["p"], np.float32),
                            M=np.asarray(d["M"], np.float32), Yp=np.asarray(d["Yp"], np.float32), u=np.asarray(d["u"], np.float32),
                            v=np.asarray(d["v"], np.float32), w=np.asarray(d["w"], np.float32), **extra)
        info.update(t_ms=t * 1e3, pasos=n_pasos, dt_ns=dt * 1e9, seg=round(time.time() - t0, 1), cuadros=n + 1)
        (sal / "serie.json.tmp").write_text(json.dumps(dict(info=info, serie=serie), ensure_ascii=False))
        os.replace(sal / "serie.json.tmp", sal / "serie.json")
        mtxt = " · ".join(f"{k} {v[-1]:+.3f}" for k, v in serie["mdot"].items())
        mtxt += f" · boca {serie['mdot_boca'][-1]:.3f}" if "mdot_boca" in serie else ""
        mtxt += "".join(f" · p {k} {v[-1]:.1f} psi" for k, v in serie["p_entrada"].items())
        mtxt += GO.texto(serie)
        print(f"t {t * 1e3:7.4f} ms · Pc {serie['pc_psi'][-1]:7.2f} psi · F {serie['empuje_N'][-1]:7.1f} N · Tmax {serie['Tmax'][-1]:5.0f} K"
              f" · Mmax {serie['Mmax'][-1]:.2f} · ṁ(kg/s, + entra) {mtxt}", flush=True)
        if not np.isfinite(serie["pc_psi"][-1]):
            raise SystemExit("la solución se volvió NaN")
        progreso(min(1.0, t / t_fin), f"t = {t * 1e3:.3f} de {t_fin * 1e3:.2f} ms · Pc {serie['pc_psi'][-1]:.1f} psi",
                 t_ms=t * 1e3, cuadro=n)

    if not serie["t_ms"]:                               # al continuar, ese cuadro ya está guardado
        guardar(U, P, t, 0, 0.0)
    pasos, dt = 0, float(S["dt_de"](S["prim"](U)))
    t_sig = t + dtg
    while t < t_fin - 1e-12:
        n = int(min(400, max(1, (min(t_sig, t_fin) - t) / max(dt, 1e-12) + 1)))
        U, P, tj, dtj = avanzar(U, P, t, n)
        t, dt = float(tj), float(dtj)
        pasos += n
        if not np.isfinite(t):
            raise SystemExit("paso de tiempo no finito")
        if t >= t_sig - 1e-12 or t >= t_fin - 1e-12:
            guardar(U, P, t, pasos, dt)
            t_sig += dtg
            np.savez(sal / "estado_tmp.npz", U=np.asarray(U), t=t, **GO.a_disco(P))
            os.replace(sal / "estado_tmp.npz", sal / "estado_final.npz")
            if parar_por_regimen(a.parar_regimen, serie, U, vol_motor, info):
                break
    info["estado"] = "ok"
    (sal / "serie.json").write_text(json.dumps(dict(info=info, serie=serie), ensure_ascii=False))
    print(f"listo: {pasos} pasos en {time.time() - t0:.1f} s", flush=True)
    progreso(1.0, f"listo · {pasos} pasos en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
