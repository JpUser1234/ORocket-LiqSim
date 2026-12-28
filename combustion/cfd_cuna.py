"""Flujo reactivo 3D en una CUÑA PERIÓDICA del motor (cámara + tobera + chorro), en JAX.

Es la extensión a 3D de `cfd_axi.py`: el mismo método (HLLC, MUSCL-minmod, SSP-RK2, CFL 0.4, doble
precisión), los mismos bloques I y E y las mismas condiciones de borde (ver CONFIGURACION_Y_LECCIONES.md §3).
Plan y justificación: PLAN_3D.md.

------------------------------------------------------------------------------------------------
QUÉ CAMBIA RESPECTO AL 2D (de dónde sale cada término)

Celdas: cada celda es el cuadrilátero 2D (x, r) revolucionado un ángulo Δθ = Θ/N_θ.
  volumen      V = A·r_c·Δθ             (Pappus: área × camino del centroide)
  caras x, r   área = (área por radián del 2D)·Δθ, normales en el plano (x, r) de la celda
  caras θ      planos meridianos de área A, normal e_θ

Velocidad en componentes cilíndricas (u = axial, v = radial, w = azimutal). Con ellas, la cara periódica
de la cuña es una copia pura: girar la cuña Θ no cambia (u, v, w). El precio es que la base (e_r, e_θ)
gira de una celda a la siguiente, y eso deja dos términos fuente. Salen de escribir el balance de
cantidad de movimiento en cilíndricas:
  radial    + (p + ρw²)·A·Δθ   la presión sobre las dos caras θ (que apuntan un poco hacia fuera) y la
                               fuerza centrífuga del giro. Con w = 0 es el mismo p·A del 2D.
  azimutal  − ρ v w ·A·Δθ      lo que se conserva es el momento angular r·ρw: si el gas se aleja del eje
                               (v > 0), su w baja (como una patinadora que abre los brazos).

Eje: las celdas junto al eje tienen un ancho azimutal r·Δθ diminuto, y el paso de tiempo explícito
caería en picado. En los anillos j < j_m el estado se PROMEDIA EN θ tras cada etapa de Runge-Kutta y esos
anillos no tienen flujo θ. Equivale exactamente a fusionar las N_θ celdas del anillo en una sola de ancho Θ
(conservativo: todas tienen el mismo volumen). El núcleo r < r(j_m) queda axisimétrico.

Límite físico de la cuña: con caras periódicas solo caben los modos azimutales m = k·360°/Θ.
------------------------------------------------------------------------------------------------
"""
import argparse
import glob
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import cfd_axi as ax  # noqa: E402
import entradas as E  # noqa: E402  (cfd_axi deja la raíz en sys.path)

AQUI, RAIZ = ax.AQUI, ax.RAIZ
PSI = ax.PSI
NV = 7   # ρ, u, v, w, p, Y_r, Y_a


def mallas(h=E.CFD["h_mm"], nr=E.CFD["nr"], largo_mm=E.CUNA["largo_mm"], r_lejos_mm=E.CUNA["r_lejos_mm"]):
    """Malla I igual a la 2D y malla E = recorte de la del chorro 2D (entradas.CFD: pluma_largo_mm × pluma_r_mm)."""
    xn, rn = ax.malla(h, nr)
    xE, rE, nr_sal, n_lab = ax.malla_exterior(xn, rn)
    ix = int((xE[:, 0] <= xE[0, 0] + largo_mm + 1e-9).sum())
    jr = int((rE[0] <= r_lejos_mm + 1e-9).sum())
    return xn, rn, xE[:ix, :jr].copy(), rE[:ix, :jr].copy(), nr_sal, n_lab, ix, jr


def _corto(ruta):
    """Ruta relativa al proyecto si está dentro; si no, completa."""
    r = os.path.relpath(ruta, RAIZ)
    return os.path.abspath(ruta) if r.startswith("..") else r


def leer_origen(ruta):
    """(gas, nodos) de la corrida que dejó `ruta`: el modelo de gas y las mallas x_nodos, r_nodos, x_nodos_E, r_nodos_E.
    Los traen las salidas de cfd_axi.py y los reinicios empaquetados para la GPU; un `reinicio.npz` local los tiene en
    el `malla.npz` de su carpeta. Lo que no se encuentre vuelve como None."""
    d = np.load(ruta)
    vecino = os.path.join(os.path.dirname(os.path.abspath(ruta)), "malla.npz")
    m = np.load(vecino) if "x_nodos" not in d.files and os.path.exists(vecino) else None
    gas = json.loads(str(d["gas"])) if "gas" in d.files else json.loads(str(m["meta"]))["gas"] if m is not None else None
    f = d if "x_nodos" in d.files else m
    claves = ("x_nodos", "r_nodos", "x_nodos_E", "r_nodos_E")
    return gas, None if f is None else {k: f[k] for k in claves if k in f.files}


def comprobar_origen(ruta, gas, xn, rn, xE, rE):
    """El estado de partida tiene que ser del mismo gas y de la misma malla que la corrida nueva.

    Por qué importa: el reinicio guarda variables conservativas, y la energía E lleva dentro el calor químico
    ρ·Y_r·q. Leer ese E con el q de otra O/F da otra temperatura sin ningún error visible. Y si la malla es de otra
    geometría, cada celda recibe el gas de otro sitio."""
    g, nodos = leer_origen(ruta)
    corto = _corto(ruta)
    if g is None:
        print(f"AVISO: {corto} no guarda su O/F ni su Pc; se supone que son los de esta corrida "
              f"(O/F {gas['of']:g}).", flush=True)
    elif abs(g["of"] - gas["of"]) > 1e-6 or abs(g["pc"] / gas["pc"] - 1) > 1e-6:
        raise SystemExit(f"{corto} se corrió a O/F {g['of']:g} y {g['pc'] / PSI:.2f} psi, y se pide O/F {gas['of']:g} y "
                         f"{gas['pc'] / PSI:.2f} psi.\nUsa --of {g['of']:g}, o genera antes el estado de partida con esa O/F "
                         f"(cadena: cfd_axi.py --pluma-mm → cfd_cuna.py → cfd_3d.py) y pásalo con --desde.")
    if nodos is None:
        print(f"AVISO: {corto} no guarda su malla; solo se comprueba el número de celdas.", flush=True)
        return
    for nombre, n in (("x_nodos", xn), ("r_nodos", rn), ("x_nodos_E", xE), ("r_nodos_E", rE)):
        v = nodos.get(nombre)
        if v is None:
            raise SystemExit(f"{corto} no tiene el bloque del chorro: hace falta una corrida con --pluma-mm")
        v = v[:n.shape[0], :n.shape[1]] if nombre.endswith("_E") else v      # la cuña usa un recorte del chorro 2D
        if v.shape != n.shape or np.abs(v - n).max() > 1e-6:
            raise SystemExit(f"La malla de {corto} no es la de esta corrida ({nombre}). ¿Se corrió con otra geometría? "
                             f"Ahora: '{E.GEOMETRIA}' (entradas.GEOMETRIA o MOTOR_GEOMETRIA).")


def proteger(salida, continuar, sobrescribir):
    """Empezar de cero borra los instantes de la carpeta de salida: no hacerlo sin que se pida."""
    if os.path.exists(os.path.join(salida, "reinicio.npz")) and not (continuar or sobrescribir):
        n = len(glob.glob(os.path.join(salida, "inst_*.npz")))
        raise SystemExit(f"{_corto(salida)} ya tiene una corrida ({n} instantes). Elige: --continuar para "
                         "seguirla, --salida OTRA para no tocarla, o --sobrescribir para borrarla.")


def construir(geoI, gas, p0, T0_in, p_amb, tau_c, theta, nt, jm, geoE=None, nr_sal=None, n_lab=None,
              cfl=E.CFD["cfl"], eje="espejo", delta_min=None):
    """eje = "espejo": cuña (la celda fantasma bajo el eje es la misma celda reflejada en r).
       eje = "opuesto": vuelta completa (Θ = 2π, N_θ par): la celda fantasma es la del lado opuesto, θ + π.
       delta_min = None: núcleo j < jm promediado en θ (solo modo m = 0), como en la cuña.
       delta_min = Δ [m]: FILTRO DE FOURIER en θ (ver cfd_3d.py). En cada anillo se conservan los modos
                    m ≤ m_max = max(1, ⌊π r/Δ⌋); el flujo θ se calcula en todas partes y el paso de tiempo
                    usa el ancho efectivo π r/m_max en los anillos filtrados."""
    dth = theta / nt
    fac = 2 * np.pi / theta                 # cuñas en una vuelta: para pasar de la cuña al motor entero
    if eje == "opuesto":
        assert abs(theta - 2 * np.pi) < 1e-12 and nt % 2 == 0, "eje opuesto: solo vuelta completa con N_θ par"

    def g3(G):
        nrr = G["V"].shape[1]
        rc = G["rc"][..., None]
        if delta_min is None:
            nucleo = (np.arange(nrr) < jm)[None, :, None]
            ht = rc * dth
            sin_nucleo = ~nucleo
            mascara = None
            jn = 0
        else:
            nk = nt // 2 + 1
            m_max = np.maximum(1, np.floor(np.pi * G["rc"] / delta_min)).astype(int)     # (Nx, Nr)
            filtrado = m_max < nt // 2
            nucleo = filtrado[..., None]
            mascara = (np.arange(nk)[None, None, :] <= m_max[..., None]).astype(float)   # (Nx, Nr, nk)
            ht = np.where(nucleo, np.maximum(rc * dth, np.pi * rc / m_max[..., None]), rc * dth)
            sin_nucleo = np.ones_like(nucleo)
            jn = int(filtrado.sum(1).max())          # anillos filtrados: j < jn (contiguos desde el eje)
        return dict(V=jnp.asarray(G["V"][..., None] * dth), A=jnp.asarray(G["A"][..., None]),
                    Sx=jnp.asarray(G["Sx"][..., None] * dth), Sr=jnp.asarray(G["Sr"][..., None] * dth),
                    nx=jnp.asarray(G["nx"][..., None]), nr=jnp.asarray(G["nr"][..., None]),
                    hx=jnp.asarray(G["hx"][..., None]), hr=jnp.asarray(G["hr"][..., None]),
                    ht=jnp.asarray(ht), sin_nucleo=jnp.asarray(sin_nucleo, dtype=float), nucleo=nucleo,
                    mascara=None if mascara is None else jnp.asarray(mascara), jn=jn)

    GI = g3(geoI)
    GE = g3(geoE) if geoE is not None else None
    cp_r, cp_p, cp_a = gas["cp_r"], gas["cp_p"], gas["cp_a"]
    R_r, R_p, R_a = gas["R_r"], gas["R_p"], gas["R_a"]
    q = gas["q"]
    g_in = gas["gamma_r"]
    g_a = cp_a / (cp_a - R_a)

    def props(Yr, Ya):
        Yp = 1 - Yr - Ya
        cp = Yr * cp_r + Ya * cp_a + Yp * cp_p
        R = Yr * R_r + Ya * R_a + Yp * R_p
        return cp, R, cp / (cp - R)

    def prim(U):
        rho = jnp.maximum(U[0], 1e-6)
        u, v, w = U[1] / rho, U[2] / rho, U[3] / rho
        Yr = jnp.clip(U[5] / rho, 0.0, 1.0)
        Ya = jnp.clip(U[6] / rho, 0.0, 1.0 - Yr)
        _, _, gam = props(Yr, Ya)
        p = (gam - 1) * (U[4] - 0.5 * rho * (u * u + v * v + w * w) - rho * Yr * q)
        return jnp.stack([rho, u, v, w, jnp.maximum(p, 1e2), Yr, Ya])

    def cons(W):
        rho, u, v, w, p, Yr, Ya = W
        _, _, gam = props(Yr, Ya)
        E = p / (gam - 1) + rho * Yr * q + 0.5 * rho * (u * u + v * v + w * w)
        return jnp.stack([rho, rho * u, rho * v, rho * w, E, rho * Yr, rho * Ya])

    def entrada(W0):
        p = jnp.minimum(W0[4], p0 * (1 - 1e-6))
        M2 = 2 / (g_in - 1) * ((p0 / p) ** ((g_in - 1) / g_in) - 1)
        T = T0_in / (1 + 0.5 * (g_in - 1) * M2)
        u = jnp.sqrt(M2 * g_in * R_r * T)
        z = 0 * u
        return jnp.stack([p / (R_r * T), u, z, z, p, 1.0 + z, z])

    def reflejar(W, nx, nr):
        un = W[1] * nx + W[2] * nr
        return W.at[1].add(-2 * un * nx).at[2].add(-2 * un * nr)

    def con_eje(Wx):
        g = Wx[:, :, 1::-1].at[2].multiply(-1).at[3].multiply(-1)
        if eje == "opuesto":
            # al cruzar el eje se llega a la celda θ + π; allí e_r y e_θ apuntan al revés, de ahí v, w → −v, −w
            g = jnp.roll(g, nt // 2, axis=3)
        return g

    nxw, nrw = geoI["nx"][:, -1], geoI["nr"][:, -1]
    nxp = jnp.asarray(np.concatenate([nxw[:1], nxw[:1], nxw, nxw[-1:], nxw[-1:]]))[:, None, None]
    nrp = jnp.asarray(np.concatenate([nrw[:1], nrw[:1], nrw, nrw[-1:], nrw[-1:]]))[:, None, None]

    def fantasmas_I(WI, WE):
        Win = entrada(WI[:, 0])
        der = jnp.stack([WI[:, -1], WI[:, -1]], axis=1) if WE is None else WE[:, 0:2, :nr_sal]
        W = jnp.concatenate([Win[:, None], Win[:, None], WI, der], axis=1)
        sup = reflejar(W[:, :, :-3:-1], nxp, nrp)
        return jnp.concatenate([con_eje(W), W, sup], axis=2)

    def abierto(Wb, nx, nr):
        """Borde abierto (normal hacia fuera). Sale: conserva el estado, p = p_amb si es subsónico.
        Entra: aire desde una atmósfera EN REPOSO (p0 = p_amb, T0 = T_amb); el Mach sale de p interior."""
        _, _, gam = props(Wb[5], Wb[6])
        c = jnp.sqrt(gam * Wb[4] / Wb[0])
        un = Wb[1] * nx + Wb[2] * nr
        sale = Wb.at[4].set(jnp.where(un < c, p_amb, Wb[4]))
        p = jnp.minimum(Wb[4], p_amb)
        M2 = 2 / (g_a - 1) * ((p_amb / p) ** ((g_a - 1) / g_a) - 1)
        T = gas["T_amb"] / (1 + 0.5 * (g_a - 1) * M2)
        vel = jnp.sqrt(M2 * g_a * R_a * T)
        entra = jnp.stack([p / (R_a * T), -vel * nx, -vel * nr, 0 * p, p, 0 * p, 1 + 0 * p])
        return jnp.where(un >= 0, sale, entra)

    def fantasmas_E(WI, WE):
        a_izq = abierto(WE[:, 0], -1.0, 0.0)
        izq = jnp.stack([a_izq, a_izq], axis=1)
        izq = izq.at[:, :, :nr_sal].set(WI[:, -2:])
        labio = WE[:, 1::-1, nr_sal:nr_sal + n_lab].at[1].multiply(-1)
        izq = izq.at[:, :, nr_sal:nr_sal + n_lab].set(labio)
        ult = abierto(WE[:, -1], 1.0, 0.0)
        W = jnp.concatenate([izq, WE, jnp.stack([ult, ult], axis=1)], axis=1)
        sup = abierto(W[:, :, -1], 0.0, 1.0)
        return jnp.concatenate([con_eje(W), W, jnp.stack([sup, sup], axis=2)], axis=2)

    def minmod(a, b):
        return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)

    def muscl(Wg, eje):
        n = Wg.shape[eje]
        sl = lambda a, b: jax.lax.slice_in_dim(Wg, a, b, axis=eje)
        s = minmod(sl(1, n - 1) - sl(0, n - 2), sl(2, n) - sl(1, n - 1))
        c = sl(1, n - 1)
        return (jax.lax.slice_in_dim(c + 0.5 * s, 0, n - 3, axis=eje),
                jax.lax.slice_in_dim(c - 0.5 * s, 1, n - 2, axis=eje))

    def hllc(WL, WR, nx, nr, nt):
        def lado(W):
            rho, u, v, w, p, Yr, Ya = W
            _, _, gam = props(Yr, Ya)
            c = jnp.sqrt(gam * p / rho)
            un = u * nx + v * nr + w * nt
            E = p / (gam - 1) + rho * Yr * q + 0.5 * rho * (u * u + v * v + w * w)
            U = jnp.stack([rho, rho * u, rho * v, rho * w, E, rho * Yr, rho * Ya])
            F = jnp.stack([rho * un, rho * u * un + p * nx, rho * v * un + p * nr, rho * w * un + p * nt,
                           (E + p) * un, rho * Yr * un, rho * Ya * un])
            return rho, u, v, w, p, Yr, Ya, c, un, E, U, F

        rL, uL, vL, wL, pL, YrL, YaL, cL, unL, EL, UL, FL = lado(WL)
        rR, uR, vR, wR, pR, YrR, YaR, cR, unR, ER, UR, FR = lado(WR)
        SL = jnp.minimum(unL - cL, unR - cR)
        SR = jnp.maximum(unL + cL, unR + cR)
        Ss = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / (rL * (SL - unL) - rR * (SR - unR))

        def estrella(r, u, v, w, p, Yr, Ya, un, E, S):
            f = r * (S - un) / (S - Ss)
            d = Ss - un
            return jnp.stack([f, f * (u + d * nx), f * (v + d * nr), f * (w + d * nt),
                              f * (E / r + d * (Ss + p / (r * (S - un)))), f * Yr, f * Ya])

        UsL = estrella(rL, uL, vL, wL, pL, YrL, YaL, unL, EL, SL)
        UsR = estrella(rR, uR, vR, wR, pR, YrR, YaR, unR, ER, SR)
        return jnp.where(SL >= 0, FL, jnp.where(Ss >= 0, FL + SL * (UsL - UL),
                         jnp.where(SR > 0, FR + SR * (UsR - UR), FR)))

    idx_t = jnp.arange(-2, nt + 2) % nt

    def rhs_bloque(U, W, Wg, G):
        WLx, WRx = muscl(Wg[:, :, 2:-2], 1)
        Fx = hllc(WLx, WRx, 1.0, 0.0, 0.0) * G["Sx"]
        WLr, WRr = muscl(Wg[:, 2:-2, :], 2)
        Fr = hllc(WLr, WRr, G["nx"], G["nr"], 0.0) * G["Sr"]
        WLt, WRt = muscl(W[..., idx_t], 3)                         # periódico en θ
        Ft = hllc(WLt, WRt, 0.0, 0.0, 1.0) * (G["A"] * G["sin_nucleo"])
        div = (Fx[:, 1:] - Fx[:, :-1]) + (Fr[:, :, 1:] - Fr[:, :, :-1]) + (Ft[..., 1:] - Ft[..., :-1])
        Adth = G["A"] * dth
        src = (jnp.zeros_like(U).at[2].set((W[4] + W[0] * W[3] ** 2) * Adth)
               .at[3].set(-W[0] * W[2] * W[3] * Adth).at[5].set(-U[5] * G["V"] / tau_c))
        return (src - div) / G["V"], Fx

    def rhs(Us):
        UI, UE = Us
        WI = prim(UI)
        WE = prim(UE) if UE is not None else None
        kI, FxI = rhs_bloque(UI, WI, fantasmas_I(WI, WE), GI)
        if UE is None:
            return (kI, None), (WI, None), FxI
        kE, _ = rhs_bloque(UE, WE, fantasmas_E(WI, WE), GE)
        return (kI, kE), (WI, WE), FxI

    def p_crudo(U):
        """Presión SIN el piso de prim(): para saber si un estado conservativo es físico."""
        rho = U[0]
        Yr = jnp.clip(U[5] / rho, 0.0, 1.0)
        Ya = jnp.clip(U[6] / rho, 0.0, 1.0 - Yr)
        _, _, gam = props(Yr, Ya)
        return (gam - 1) * (U[4] - 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho - U[5] * q)

    def positivo(Uf, Ub, eps_rel=1e-2, n_bis=20):
        """LIMITADOR DE POSITIVIDAD del núcleo (idea de Zhang y Shu, 2010).

        Por qué hace falta: recortar la serie de Fourier en θ equivale a promediar con un núcleo de Dirichlet
        (tipo sin x / x), que tiene lóbulos NEGATIVOS. Si un choque corta el anillo de lado (el chorro
        descentrado por el modo m = 1), aparece el fenómeno de Gibbs: el campo filtrado rebota por debajo
        del mínimo real y la energía interna puede quedar negativa. En la primera corrida 3D (25-12-2026)
        eso llevó la presión al piso de 100 Pa junto al eje (r ≈ 3 mm) y divergió en t ≈ 0.90 ms.

        Arreglo: la media del anillo Ub (el modo m = 0, que el filtro no toca) es una media de estados
        físicos, y el conjunto {ρ > 0, p > 0} es convexo, así que Ub es físico. Se busca el mayor
        θ ∈ [0, 1] tal que U = Ub + θ·(Uf − Ub) sea físico en TODAS las celdas del anillo, y se usa un solo
        θ por anillo: así la media no cambia y la masa (y todo lo conservado) del anillo se conserva exacta.
        Si Uf ya es físico, θ = 1 y no cambia nada.
          · Restricciones lineales en U (ρ, ρY_r, ρY_a, ρY_p ≥ ε): θ = (c̄ − ε)/(c̄ − c_min), cerrado.
          · Presión (no lineal en U): bisección en θ entre 0 (seguro) y el θ lineal.
        Ejes: U (7, Nx, jn, Nθ); Ub (7, Nx, jn, 1)."""
        D = Uf - Ub
        rb = Ub[0]
        lin_b = jnp.stack([Ub[0], Ub[5], Ub[6], Ub[0] - Ub[5] - Ub[6]])
        lin_f = jnp.stack([Uf[0], Uf[5], Uf[6], Uf[0] - Uf[5] - Uf[6]])
        eps = jnp.stack([eps_rel * rb, -1e-9 * rb, -1e-9 * rb, -1e-9 * rb])
        th_c = jnp.where(lin_f < eps, (lin_b - eps) / jnp.maximum(lin_b - lin_f, 1e-300), 1.0)
        th_lin = jnp.clip(th_c.min(axis=(0, 3), keepdims=True)[0], 0.0, 1.0)       # (Nx, jn, 1)
        eps_p = eps_rel * p_crudo(Ub)
        bien = lambda th: (p_crudo(Ub + th[None] * D) >= eps_p).all(axis=-1, keepdims=True)

        def bis(_, c):
            lo, hi = c
            mid = 0.5 * (lo + hi)
            ok = bien(mid)
            return jnp.where(ok, mid, lo), jnp.where(ok, hi, mid)
        lo, _ = jax.lax.fori_loop(0, n_bis, bis, (jnp.zeros_like(th_lin), th_lin))
        th = jnp.where(bien(th_lin), th_lin, lo)
        th = jnp.where(eps_p > 0, th, 0.0)        # si la media misma no fuera física, quedarse con la media
        return Ub + th[None] * D

    def nucleo(U, G):
        if U is None:
            return U
        if G["mascara"] is not None:
            jn = G["jn"]
            Uc = U[:, :, :jn]                     # solo los anillos filtrados (barato: unos 8 anillos)
            Uf = jnp.fft.irfft(jnp.fft.rfft(Uc, axis=3) * G["mascara"][None, :, :jn], n=nt, axis=3)
            Uf = positivo(Uf, Uc.mean(axis=3, keepdims=True))
            Uf = jnp.where(G["nucleo"][None, :, :jn], Uf, Uc)
            return U.at[:, :, :jn].set(Uf)
        if jm == 0:
            return U
        return jnp.where(G["nucleo"], U.mean(axis=3, keepdims=True), U)

    def nucleos(Us):
        return (nucleo(Us[0], GI), nucleo(Us[1], GE) if Us[1] is not None else None)

    def dt_bloque(W, G):
        _, _, gam = props(W[5], W[6])
        c = jnp.sqrt(gam * W[4] / W[0])
        lam = ((jnp.abs(W[1]) + c) / G["hx"] + (jnp.abs(W[2]) + c) / G["hr"]
               + G["sin_nucleo"] * (jnp.abs(W[3]) + c) / G["ht"])
        return cfl / jnp.max(lam)

    def paso(Us):
        dt = dt_bloque(prim(Us[0]), GI)
        if Us[1] is not None:
            dt = jnp.minimum(dt, dt_bloque(prim(Us[1]), GE))
        suma = lambda a, b, s: jax.tree_util.tree_map(lambda x, y: x + s * y, a, b)
        k1, _, _ = rhs(Us)
        U1 = nucleos(suma(Us, k1, dt))
        k2, _, _ = rhs(U1)
        U2 = suma(U1, k2, dt)
        return nucleos(jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), Us, U2)), dt

    @jax.jit
    def avanzar(Us, t, nsteps):
        def cuerpo(_, c):
            Us, t = c
            Us, dt = paso(Us)
            return Us, t + dt
        return jax.lax.fori_loop(0, nsteps, cuerpo, (Us, t))

    @jax.jit
    def diagnostico(Us):
        _, (WI, WE), Fx = rhs(Us)
        mdot_in = fac * Fx[0, 0].sum()
        mdot_out = fac * Fx[0, -1].sum()
        empuje = fac * (Fx[1, -1] - p_amb * GI["Sx"][-1]).sum()
        pc = (WI[4, 0] * GI["V"][0]).sum() / (GI["V"][0] * jnp.ones_like(WI[4, 0])).sum()
        if WE is None:
            return mdot_in, mdot_out, empuje, pc, 0.0, 0.0
        _, _, gam = props(WE[5], WE[6])
        M = jnp.sqrt((WE[1] ** 2 + WE[2] ** 2 + WE[3] ** 2) / (gam * WE[4] / WE[0]))
        lejos = jnp.asarray(geoE["rc"][..., None] > 0.150)
        M_lejos = jnp.max(jnp.where(lejos, M, 0.0))
        # energía de la parte 3D: |w| máximo (con flujo axisimétrico, w = 0)
        return mdot_in, mdot_out, empuje, pc, M_lejos, jnp.max(jnp.abs(WE[3]))

    return dict(prim=prim, cons=cons, rhs=rhs, avanzar=avanzar, diagnostico=diagnostico, props=props,
                paso=jax.jit(paso), GI=GI, GE=GE, nucleo=nucleo, p_crudo=p_crudo)


# ----------------------------------------------------------------- pruebas (PLAN_3D.md §4)
def a_3d(W2, nt):
    """Estado 2D (6 vars) -> 3D (7 vars, w = 0) repetido en θ."""
    W2 = np.asarray(W2, float)
    W3 = np.concatenate([W2[:3], np.zeros_like(W2[:1]), W2[3:]])
    return np.repeat(W3[..., None], nt, axis=-1)


def pruebas(geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, tau_c, W2I, W2E, theta, jm):
    nt = 4
    res = {}
    # 1) equilibrio: p uniforme, en reposo (solo bloque I, sin chorro)
    s = construir(geoI, gas, 1e6, 300.0, 1e5, 1.0, theta, nt, jm)
    sh = geoI["V"].shape + (nt,)
    W = jnp.stack([jnp.full(sh, 2.0)] + [jnp.zeros(sh)] * 3 + [jnp.full(sh, 1e6), jnp.zeros(sh), jnp.zeros(sh)])
    (k, _), _, _ = s["rhs"]((s["cons"](W), None))
    neta = jnp.abs(k[1:4, 1:-1] * s["GI"]["V"][1:-1])
    res["equilibrio"] = float(neta.max() / (1e6 * geoI["A"][1:-1].max() * theta / nt))

    # 2) consistencia con el 2D: el estado 2D extruido da el mismo rhs
    s2 = ax.construir(geoI, gas, p0, gas["T_in"], p_amb, tau_c, geoE, nr_sal, n_lab)
    s3 = construir(geoI, gas, p0, gas["T_in"], p_amb, tau_c, theta, nt, jm, geoE, nr_sal, n_lab)
    U2 = (s2["cons"](jnp.asarray(W2I)), s2["cons"](jnp.asarray(W2E)))
    (k2I, k2E), _, _ = s2["rhs"](U2)
    U3 = (s3["cons"](jnp.asarray(a_3d(W2I, nt))), s3["cons"](jnp.asarray(a_3d(W2E, nt))))
    (k3I, k3E), _, _ = s3["rhs"](U3)
    err = 0.0
    for k2, k3 in ((k2I, k3I), (k2E, k3E)):
        k3_sin_w = jnp.concatenate([k3[:3], k3[4:]])
        for c in range(6):
            escala = float(jnp.abs(k2[c]).max()) + 1e-30
            err = max(err, float(jnp.abs(k3_sin_w[c] - k2[c][..., None]).max()) / escala)
        err = max(err, float(jnp.abs(k3[3]).max()) / (float(jnp.abs(k3[1]).max()) + 1e-30))
    res["consistencia_2d"] = err

    # 3) y 4) periodicidad y simetría θ -> -θ, con un campo perturbado en θ
    rng = np.random.default_rng(0)
    pert = lambda W: W * (1 + 0.02 * rng.standard_normal(W.shape)) + np.concatenate(
        [np.zeros_like(W[:3]), 30 * rng.standard_normal(W[:1].shape), np.zeros_like(W[4:])])
    WI = pert(a_3d(W2I, nt)); WE = pert(a_3d(W2E, nt))
    WI[5:] = np.clip(WI[5:], 0, 1); WE[5:] = np.clip(WE[5:], 0, 1)
    WE[6] = np.minimum(WE[6], 1 - WE[5]); WI[6] = np.minimum(WI[6], 1 - WI[5])
    base = lambda WI, WE: s3["rhs"]((s3["cons"](jnp.asarray(WI)), s3["cons"](jnp.asarray(WE))))[0]
    kI, kE = base(WI, WE)
    kIr, kEr = base(np.roll(WI, 1, -1), np.roll(WE, 1, -1))
    res["periodicidad"] = max(float(jnp.abs(kIr - jnp.roll(kI, 1, -1)).max() / jnp.abs(kI).max()),
                              float(jnp.abs(kEr - jnp.roll(kE, 1, -1)).max() / jnp.abs(kE).max()))
    esp = lambda W: W[..., ::-1] * np.array([1, 1, 1, -1, 1, 1, 1])[:, None, None, None]
    kIm, kEm = base(esp(WI), esp(WE))
    signo = jnp.array([1, 1, 1, -1, 1, 1, 1])[:, None, None, None]
    res["simetria"] = max(float(jnp.abs(kIm - signo * kI[..., ::-1]).max() / jnp.abs(kI).max()),
                          float(jnp.abs(kEm - signo * kE[..., ::-1]).max() / jnp.abs(kE).max()))
    return res


# ----------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theta-deg", type=float, default=E.CUNA["theta_deg"], help="ángulo de la cuña")
    ap.add_argument("--nt", type=int, default=E.CUNA["nt"], help="celdas en θ")
    ap.add_argument("--jm", type=int, default=E.CUNA["jm"], help="anillos del núcleo axisimétrico junto al eje")
    ap.add_argument("--largo-mm", type=float, default=E.CUNA["largo_mm"])
    ap.add_argument("--r-lejos-mm", type=float, default=E.CUNA["r_lejos_mm"])
    ap.add_argument("--of", type=float, default=E.OPERACION["OF"], help="O/F; tiene que ser la de --desde")
    ap.add_argument("--tau-ms", type=float, default=E.OPERACION["tau_combustion_ms"])
    ap.add_argument("--desde", default=os.path.join(RAIZ, "resultados", "cfd_pluma.npz"),
                    help="corrida 2D del chorro desde la que se arranca (último instante)")
    ap.add_argument("--perturbacion", type=float, default=E.CUNA["perturbacion"])
    ap.add_argument("--t-fin-ms", type=float, default=E.CUNA["t_fin_ms"])
    ap.add_argument("--dt-guardar-ms", type=float, default=E.CUNA["dt_guardar_ms"])
    ap.add_argument("--salida", default=os.path.join(RAIZ, "resultados", "cfd_cuna"))
    ap.add_argument("--pruebas", action="store_true", help="solo las pruebas de §4 del plan")
    ap.add_argument("--banco", type=int, default=0, help="solo medir el coste de N pasos")
    ap.add_argument("--continuar", action="store_true", help="sigue desde salida/reinicio.npz")
    ap.add_argument("--sobrescribir", action="store_true", help="borra la corrida que haya en --salida")
    a = ap.parse_args()

    p0 = ax.HALFCAT["Pc_psi"] * PSI
    p_amb = ax.HALFCAT["p_amb_psi"] * PSI
    theta = np.radians(a.theta_deg)
    if not (a.pruebas or a.banco):
        proteger(a.salida, a.continuar, a.sobrescribir)
    gas = ax.modelo_gas(a.of, p0)
    xn, rn, xE, rE, nr_sal, n_lab, ix, jr = mallas(largo_mm=a.largo_mm, r_lejos_mm=a.r_lejos_mm)
    geoI, geoE = ax.geometria(xn, rn), ax.geometria(xE, rE)
    nI, nE = geoI["V"].size, geoE["V"].size
    print(f"Cuña {a.theta_deg:.0f}° con {a.nt} celdas en θ (Δθ = {a.theta_deg / a.nt:.2f}°), núcleo j < {a.jm}")
    print(f"Bloque I {geoI['V'].shape} y E {geoE['V'].shape}: {(nI + nE) * a.nt / 1e3:.0f} k celdas 3D")
    print(f"Gas: O/F {a.of:g}, Tc = {gas['Tc']:.0f} K. Geometría '{E.GEOMETRIA}'")
    if not a.continuar:
        comprobar_origen(a.desde, gas, xn, rn, xE, rE)

    d2 = np.load(a.desde)
    W2I = d2["W_I"][-1].astype(float)
    W2E = d2["W_E"][-1][:, :ix - 1, :jr - 1].astype(float)
    t2d = float(d2["tiempos"][-1])

    if a.pruebas:
        r = pruebas(geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, a.tau_ms * 1e-3, W2I, W2E, theta, a.jm)
        for k, v in r.items():
            print(f"  prueba {k:16s}: {v:.2e}")
        return

    s = construir(geoI, gas, p0, gas["T_in"], p_amb, a.tau_ms * 1e-3, theta, a.nt, a.jm, geoE, nr_sal, n_lab)
    WI, WE = a_3d(W2I, a.nt), a_3d(W2E, a.nt)
    # perturbación: solo en la capa de mezcla del chorro (donde hay a la vez aire y productos)
    rng = np.random.default_rng(1)
    vel = np.sqrt(WE[1] ** 2 + WE[2] ** 2)
    capa = (WE[6] > 0.05) & (WE[6] < 0.95)
    for c in (2, 3):
        WE[c] += np.where(capa, a.perturbacion * vel * rng.standard_normal(WE[c].shape), 0.0)
    Us = (s["cons"](jnp.asarray(WI)), s["cons"](jnp.asarray(WE)))
    t = 0.0
    os.makedirs(a.salida, exist_ok=True)
    if a.continuar:
        comprobar_origen(os.path.join(a.salida, "reinicio.npz"), gas, xn, rn, xE, rE)
        d = np.load(os.path.join(a.salida, "reinicio.npz"))
        Us = (jnp.asarray(d["UI"]), jnp.asarray(d["UE"]))
        t = float(d["t"])
        print(f"Continuando desde t = {t * 1e3:.3f} ms")

    if a.banco:
        Us2, _ = s["avanzar"](Us, 0.0, 2)
        jax.block_until_ready(Us2)
        t0 = time.time()
        Us2, tt = s["avanzar"](Us, 0.0, a.banco)
        jax.block_until_ready(Us2)
        seg = (time.time() - t0) / a.banco
        dt = float(tt) / a.banco
        print(f"  {seg:.3f} s/paso, dt = {dt * 1e9:.1f} ns  ->  {seg / dt * 1e-3 / 3600:.2f} h por ms simulado")
        print("  diag:", [round(float(v), 4) for v in s["diagnostico"](Us2)])
        return

    meta = dict(theta_deg=a.theta_deg, nt=a.nt, jm=a.jm, t_2d_ms=t2d * 1e3, args=vars(a), gas=gas,
                halfcat=ax.HALFCAT, geometria=E.GEOMETRIA)
    np.savez(os.path.join(a.salida, "malla.npz"), x_nodos=xn, r_nodos=rn, z_nodos=-xn, x_nodos_E=xE,
             r_nodos_E=rE, xc=geoI["xc"] * 1e3, rc=geoI["rc"] * 1e3, xc_E=geoE["xc"] * 1e3,
             rc_E=geoE["rc"] * 1e3, nr_sal=nr_sal, n_lab=n_lab, meta=json.dumps(meta, default=float))
    diag_f = os.path.join(a.salida, "diag.txt")
    if not a.continuar:
        for f in glob.glob(os.path.join(a.salida, "inst_*.npz")):
            os.remove(f)
        open(diag_f, "w").write("# t_ms mdot_in mdot_tobera F_N Pc_Pa M_lejos w_max\n")
    n_inst = len(glob.glob(os.path.join(a.salida, "inst_*.npz")))
    proximo = n_inst * a.dt_guardar_ms * 1e-3
    t_ini = time.time()
    bloque = 50
    while True:
        if t >= proximo - 1e-12:
            WIs, WEs = np.asarray(s["prim"](Us[0])), np.asarray(s["prim"](Us[1]))
            np.savez(os.path.join(a.salida, f"inst_{n_inst:04d}.npz"), t=t, W_I=WIs.astype(np.float32),
                     W_E=WEs.astype(np.float32))
            np.savez(os.path.join(a.salida, "reinicio.npz"), t=t, UI=np.asarray(Us[0]), UE=np.asarray(Us[1]))
            d = [float(v) for v in s["diagnostico"](Us)]
            open(diag_f, "a").write(f"{t * 1e3:.4f} " + " ".join(f"{v:.6g}" for v in d) + "\n")
            print(f"  t = {t * 1e3:6.3f} ms  ṁ_in = {d[0]:.4f}  ṁ_tobera = {d[1]:.4f} kg/s  F = {d[2]:7.1f} N  "
                  f"Pc = {d[3] / PSI:6.1f} psi  M_lejos = {d[4]:.2f}  |w|máx = {d[5]:6.1f} m/s  "
                  f"({time.time() - t_ini:6.0f} s)", flush=True)
            n_inst += 1
            proximo += a.dt_guardar_ms * 1e-3
            if t >= a.t_fin_ms * 1e-3 - 1e-12:
                break
        Us, t = s["avanzar"](Us, t, bloque)
        t = float(t)
        if not (np.isfinite(np.asarray(Us[0])).all() and np.isfinite(np.asarray(Us[1])).all()):
            raise SystemExit(f"la solución divergió en t = {t * 1e3:.3f} ms")
    print(f"Terminado: {n_inst} instantes en {a.salida} ({time.time() - t_ini:.0f} s)")


if __name__ == "__main__":
    main()
