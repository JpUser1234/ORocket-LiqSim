"""Flujo reactivo 2D axisimétrico (Euler compresible) en la cámara, la tobera y el chorro de salida del
Mojave Sphinx, en JAX.

SIN transferencia de calor: paredes adiabáticas y deslizantes (Euler, sin viscosidad). El objetivo es
obtener el campo de gas (p, T, velocidad, Mach) que después alimentará al modelo térmico de la pared,
y ver cómo sale el chorro (la "pluma") al aire.

------------------------------------------------------------------------------------------------
ECUACIONES (de dónde salen)
Conservación de masa, cantidad de movimiento, energía y especies en un anillo alrededor del eje.
Por radián, el volumen de una celda de sección A es V = A·r_c (teorema de Pappus) y cada cara de
longitud L a radio medio r_f tiene área L·r_f. El balance integral de una celda es

    V dU/dt = - Σ_caras F(U)·n  L r_f  +  S

    U = [ρ, ρu, ρv, ρE, ρY_r, ρY_a]     (u axial, v radial; Y_r = reactivos sin quemar, Y_a = aire;
                                          los productos de combustión son el resto, 1 - Y_r - Y_a)
    F·n = [ρ u_n, ρu u_n + p n_x, ρv u_n + p n_r, (ρE + p) u_n, ρY_r u_n, ρY_a u_n]

    S = [0, 0, p·A, 0, -ρY_r V/τ_c, 0]

  · p·A en la ecuación radial: la presión empuja también sobre las dos caras planas (a ±dθ/2) del
    anillo, que no están en la suma de caras. Su resultante apunta hacia fuera y vale p·A por radián.
    Sale de ∮ p n_r r ds = p ∫ ∂r/∂r dA = p·A, así que una presión uniforme en reposo queda en
    equilibrio exacto (lo comprueba `prueba_equilibrio`).
  · El calor de combustión va DENTRO de la energía: ρE = ρ c_v T + ρ Y_r q + ½ρ|u|². Al quemarse
    los reactivos (Y_r baja) la energía química q se convierte en energía térmica, sin término fuente.

MODELO DE GAS (tres "especies agrupadas"; reactivos y productos calibrados con `equilibrio.py`)
  reactivos (Y_r): E85 + N2O con O/F = 2, como gas: c_p,r y R_r de la mezcla de vapores a 300 K
  productos      : composición de equilibrio en la cámara congelada (H2, N2, CO, H2O, CO2):
                   R_p = R_u/MW y γ_p congelado, ambos de equilibrio.py
  aire (Y_a)     : c_p = 1005 J/kgK, R = 287.05 J/kgK. Se mezcla con el chorro pero NO reacciona.
  q se elige para que la combustión completa a p constante dé la T de equilibrio:
      h = c_p T + Y_r q   ->   c_p,r T_in + q = c_p,p T_c   ->   q = c_p,p T_c - c_p,r T_in
  Mezcla: c_p = Σ Y_k c_p,k y R = Σ Y_k R_k (promedios por masa), p = ρ R T.

COMBUSTIÓN: tiempo característico τ_c.   dY_r/dt = -Y_r/τ_c   (en el marco que se mueve con el gas)
  Un spray de alcohol y N2O se quema tan rápido como se vaporiza y se mezcla; la química en sí es mucho
  más rápida. Ese proceso se resume en un tiempo τ_c. Es el parámetro más incierto del modelo.

DOMINIO: dos bloques de malla estructurada
  I (interior): cámara + tobera, malla que sigue la pared: r_ij = R(x_i)·j/N_r.
  E (exterior): rectángulo detrás de la salida, desde el plano de salida hasta x_e + L_pluma y
     desde el eje hasta R_lejos. Sus primeras N_r filas coinciden una a una con las del bloque I
     en el plano de salida, así que el flujo de esa cara es el mismo visto desde los dos bloques
     (se conserva la masa exactamente). Después siguen las filas del labio de la tobera
     (r = 25.4 a 31.75 mm, el anillo de la cara de salida, sacado del CAD) y luego la malla crece
     hacia fuera.

MÉTODO NUMÉRICO
  Volúmenes finitos. Flujo numérico HLLC (resuelve el problema de Riemann en cada cara con 3 ondas;
  conserva bien las discontinuidades de contacto, como el frente de llama y el borde del chorro).
  Reconstrucción MUSCL con limitador minmod (2º orden, sin oscilaciones). Tiempo: Runge-Kutta SSP de
  2º orden, explícito, CFL = 0.4.

BORDES
  Entrada (cara del inyector, entradas.MOTOR["z_inyector"]): presión de estancamiento p0 = Pc de HalfCatSim, reactivos
     puros a T_in, flujo axial. La presión se toma del interior y de p0/p sale el Mach.
  Pared de cámara y tobera, y cara del labio: deslizantes y adiabáticas (se refleja la velocidad normal).
  Eje: simetría.
  Bordes abiertos del bloque E (arriba, aguas abajo, y a la izquierda por encima del labio): atmósfera
     a p_amb. El gas que sale conserva su velocidad y sale a p_amb (o se extrapola si es supersónico).
     Donde el flujo entra (el chorro arrastra aire de los lados), entra aire desde una atmósfera en
     reposo: presión y temperatura de ESTANCAMIENTO p_amb y T_amb, y el Mach sale de la presión interior.
  Sin bloque E (--pluma-mm 0): la salida de la tobera se extrapola, como en la versión anterior.

Coordenadas: x = -z [mm] (x crece en el sentido del flujo). Se guarda también z, igual que el
modelo térmico: z = 0 en la unión cámara-tobera, z > 0 hacia el inyector.
------------------------------------------------------------------------------------------------
"""
import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import entradas as E  # noqa: E402
PSI = 6894.757293168
RU = 8.314462618
NV = 6   # ρ, u, v, p, Y_r, Y_a

# ----------------------------------------------------------------- configuración de HalfCatSim
_O = E.OPERACION
HALFCAT = dict(archivo=_O["archivo"], combustible=_O["combustible"], Pc_psi=_O["Pc_psi"],
               p_amb_psi=_O["p_amb_psi"], altitud_ft=_O["altitud_ft"], mdot_kg_s=_O["mdot_kg_s"],
               OF=_O["OF_halfcat"], eta_cstar=_O["eta_cstar"], garganta_in=_O["garganta_in"],
               salida_in=_O["salida_in"], camara_in=_O["camara_in"], L_camara_in=_O["L_camara_in"])
# atmósfera estándar: T = 288.15 K - 6.5 K/km · altitud
T_AMB = 288.15 - 6.5e-3 * HALFCAT["altitud_ft"] * 0.3048
CP_AIRE, R_AIRE = E.AIRE["cp"], E.AIRE["R"]

# ----------------------------------------------------------------- geometría (igual que el modelo térmico)
_M = E.MOTOR
Z_INY, Z_EXIT, Z_THR1, Z_THR0 = _M["z_inyector"], _M["z_salida"], _M["z_garganta_fin"], _M["z_garganta_ini"]
Z_CONV = _M["z_convergente"]
R_T, R_C = _M["r_garganta"], _M["r_camara"]
R_LABIO = _M["r_labio"]  # radio exterior de la cara de salida de la tobera (CAD)


def r_pared(x_mm):
    """Radio interior (mm) en función de x = -z (mm)."""
    z = -np.asarray(x_mm, float)
    r = np.full_like(z, R_C)
    conv = (z < Z_CONV) & (z >= Z_THR0)
    r[conv] = R_T + (R_C - R_T) * (z[conv] - Z_THR0) / (Z_CONV - Z_THR0)
    r[(z < Z_THR0) & (z >= Z_THR1)] = R_T
    div = z < Z_THR1
    r[div] = R_T + (R_C - R_T) * (Z_THR1 - z[div]) / (Z_THR1 - Z_EXIT)
    return r


def malla(h_mm=E.CFD["h_mm"], nr=E.CFD["nr"]):
    """Bloque I: nodos (x, r) en mm. Tramos uniformes con un nodo exactamente en cada esquina."""
    quiebres = [-Z_INY, -Z_CONV, -Z_THR0, -Z_THR1, -Z_EXIT]
    xs = [np.array([quiebres[0]])]
    for a, b in zip(quiebres[:-1], quiebres[1:]):
        n = max(2, int(round((b - a) / h_mm)))
        xs.append(np.linspace(a, b, n + 1)[1:])
    xn = np.concatenate(xs)
    Rn = r_pared(xn)
    rn = Rn[:, None] * (np.arange(nr + 1) / nr)[None, :]
    xn2 = np.broadcast_to(xn[:, None], rn.shape).copy()
    return xn2, rn


def _creciente(x0, h0, largo, crec, hmax):
    """Nodos desde x0 con paso inicial h0 que crece un factor `crec` por celda hasta hmax."""
    xs, h = [x0], h0
    while xs[-1] < x0 + largo - 1e-9:
        xs.append(min(xs[-1] + h, x0 + largo))
        h = min(h * crec, hmax)
    return np.array(xs)


def malla_exterior(xn_I, rn_I, largo_mm=E.CFD["pluma_largo_mm"], r_lejos_mm=E.CFD["pluma_r_mm"], hmax_x=3.0, hmax_r=5.0):
    """Bloque E: rectángulo detrás de la salida. Filas 0..N_r iguales a las del plano de salida."""
    x_e = xn_I[-1, 0]
    h0 = xn_I[-1, 0] - xn_I[-2, 0]
    xe = _creciente(x_e, h0, largo_mm, 1.01, hmax_x)
    r_sal = rn_I[-1]                                    # nodos del plano de salida (0..25.4)
    dr = r_sal[1] - r_sal[0]
    n_lab = max(1, int(round((R_LABIO - R_C) / dr)))
    r_lab = np.linspace(R_C, R_LABIO, n_lab + 1)[1:]   # filas del labio (pared a la izquierda)
    r_fuera = _creciente(R_LABIO, dr, r_lejos_mm - R_LABIO, 1.025, hmax_r)[1:]
    re = np.concatenate([r_sal, r_lab, r_fuera])
    X, R = np.meshgrid(xe, re, indexing="ij")
    return X, R, len(r_sal) - 1, n_lab


def geometria(xn, rn):
    """Áreas, volúmenes por radián y normales de las caras (todo en m)."""
    X, Rr = xn * 1e-3, rn * 1e-3
    # celdas (cuadriláteros con lados verticales): nodos 0=(i,j) 1=(i+1,j) 2=(i+1,j+1) 3=(i,j+1)
    px = [X[:-1, :-1], X[1:, :-1], X[1:, 1:], X[:-1, 1:]]
    pr = [Rr[:-1, :-1], Rr[1:, :-1], Rr[1:, 1:], Rr[:-1, 1:]]
    A2 = sum(px[k] * pr[(k + 1) % 4] - px[(k + 1) % 4] * pr[k] for k in range(4))  # 2·área (con signo)
    A = 0.5 * A2
    rc = sum((pr[k] + pr[(k + 1) % 4]) * (px[k] * pr[(k + 1) % 4] - px[(k + 1) % 4] * pr[k])
             for k in range(4)) / (3 * A2)
    xc = sum((px[k] + px[(k + 1) % 4]) * (px[k] * pr[(k + 1) % 4] - px[(k + 1) % 4] * pr[k])
             for k in range(4)) / (3 * A2)
    V = A * rc
    # caras i (verticales, normal +x)
    Lx = Rr[:, 1:] - Rr[:, :-1]
    Sx = Lx * 0.5 * (Rr[:, 1:] + Rr[:, :-1])
    # caras j (de (i,j) a (i+1,j), normal hacia +j)
    dx = X[1:, :] - X[:-1, :]
    dr = Rr[1:, :] - Rr[:-1, :]
    L = np.hypot(dx, dr)
    nx, nr_ = -dr / L, dx / L
    Sr = L * 0.5 * (Rr[1:, :] + Rr[:-1, :])
    # tamaños para el paso de tiempo
    hx = dx[:, :-1]
    hr = A / hx
    return dict(A=A, V=V, rc=rc, xc=xc, Sx=Sx, Sr=Sr, nx=nx, nr=nr_, hx=hx, hr=hr)


# ----------------------------------------------------------------- modelo de gas a partir del equilibrio
def modelo_gas(of=E.OPERACION["OF"], pc=HALFCAT["Pc_psi"] * PSI, T_in=E.OPERACION["T_inyeccion_K"]):
    import equilibrio as eq
    b0, h0, n_reac = eq.reactivos(of)
    Tc, nc = eq.equilibrio_HP(h0, pc, b0)
    pp = eq.propiedades(Tc, pc, nc)
    pr = eq.propiedades(T_in, pc, jnp.asarray(n_reac))      # vapores de reactivos a T_in
    cp_p, R_p, cp_r, R_r = pp["cp"], pp["R"], pr["cp"], pr["R"]
    q = cp_p * Tc - cp_r * T_in
    x = np.asarray(nc) / float(np.sum(nc))
    comp = {eq.ESPECIES[i]: float(x[i]) for i in np.argsort(-x)[:6]}
    x_todas = {eq.ESPECIES[i]: float(x[i]) for i in range(len(x))}       # composición completa (radiación del térmico)
    return dict(of=of, pc=pc, Tc=Tc, T_in=T_in, cp_p=cp_p, R_p=R_p, cp_r=cp_r, R_r=R_r, q=q, x_productos=x_todas,
                cp_a=CP_AIRE, R_a=R_AIRE, T_amb=T_AMB,
                gamma_p=cp_p / (cp_p - R_p), gamma_r=cp_r / (cp_r - R_r), MW_p=pp["MW"],
                composicion_productos=comp)


# ----------------------------------------------------------------- solver
def construir(geoI, gas, p0, T0_in, p_amb, tau_c, geoE=None, nr_sal=None, n_lab=None, cfl=E.CFD["cfl"]):
    GI = {k: jnp.asarray(v) for k, v in geoI.items()}
    GE = {k: jnp.asarray(v) for k, v in geoE.items()} if geoE is not None else None
    cp_r, cp_p, cp_a = gas["cp_r"], gas["cp_p"], gas["cp_a"]
    R_r, R_p, R_a = gas["R_r"], gas["R_p"], gas["R_a"]
    q = gas["q"]
    g_in = gas["gamma_r"]
    rho_amb = p_amb / (R_a * gas["T_amb"])
    W_amb = jnp.array([rho_amb, 0.0, 0.0, p_amb, 0.0, 1.0])

    def props(Yr, Ya):
        Yp = 1 - Yr - Ya
        cp = Yr * cp_r + Ya * cp_a + Yp * cp_p
        R = Yr * R_r + Ya * R_a + Yp * R_p
        return cp, R, cp / (cp - R)

    def prim(U):
        rho = jnp.maximum(U[0], 1e-6)
        u, v = U[1] / rho, U[2] / rho
        Yr = jnp.clip(U[4] / rho, 0.0, 1.0)
        Ya = jnp.clip(U[5] / rho, 0.0, 1.0 - Yr)
        _, _, gam = props(Yr, Ya)
        p = (gam - 1) * (U[3] - 0.5 * rho * (u * u + v * v) - rho * Yr * q)
        return jnp.stack([rho, u, v, jnp.maximum(p, 1e2), Yr, Ya])

    def cons(W):
        rho, u, v, p, Yr, Ya = W
        _, _, gam = props(Yr, Ya)
        E = p / (gam - 1) + rho * Yr * q + 0.5 * rho * (u * u + v * v)
        return jnp.stack([rho, rho * u, rho * v, E, rho * Yr, rho * Ya])

    def entrada(W0):
        """Estado de la entrada (reactivos) a partir de la presión del interior."""
        p = jnp.minimum(W0[3], p0 * (1 - 1e-6))
        M2 = 2 / (g_in - 1) * ((p0 / p) ** ((g_in - 1) / g_in) - 1)
        T = T0_in / (1 + 0.5 * (g_in - 1) * M2)
        rho = p / (R_r * T)
        u = jnp.sqrt(M2 * g_in * R_r * T)
        return jnp.stack([rho, u, 0 * u, p, 1.0 + 0 * u, 0 * u])

    def reflejar(W, nx, nr):
        un = W[1] * nx + W[2] * nr
        return W.at[1].add(-2 * un * nx).at[2].add(-2 * un * nr)

    def con_eje(Wx):
        """Fantasmas bajo el eje: espejo con v -> -v."""
        return Wx[:, :, 1::-1].at[2].multiply(-1)

    nxw, nrw = GI["nx"][:, -1], GI["nr"][:, -1]      # normal de la pared, por columna
    nxp = jnp.concatenate([nxw[:1], nxw[:1], nxw, nxw[-1:], nxw[-1:]])
    nrp = jnp.concatenate([nrw[:1], nrw[:1], nrw, nrw[-1:], nrw[-1:]])

    def fantasmas_I(WI, WE):
        Win = entrada(WI[:, 0, :])
        if WE is None:
            der = jnp.stack([WI[:, -1], WI[:, -1]], axis=1)
        else:
            der = WE[:, 0:2, :nr_sal]                    # el bloque E continúa la tobera
        W = jnp.concatenate([Win[:, None], Win[:, None], WI, der], axis=1)
        sup = reflejar(W[:, :, :-3:-1], nxp[:, None], nrp[:, None])
        return jnp.concatenate([con_eje(W), W, sup], axis=2)

    g_a = gas["cp_a"] / (gas["cp_a"] - R_a)

    def abierto(Wb, nx, nr):
        """Borde abierto a la atmósfera. La normal (nx, nr) apunta hacia fuera del dominio.
        Si el gas sale: conserva su estado y su velocidad; si es subsónico, la presión es p_amb.
        Si entra: entra aire desde una atmósfera EN REPOSO (estancamiento p0 = p_amb, T0 = T_amb).
        Con la presión p del interior, la expansión isentrópica desde el reposo da
            M² = 2/(γ-1) [ (p_amb/p)^((γ-1)/γ) - 1 ],   T = T_amb / (1 + (γ-1)/2 M²)
        así que el aire nunca entra con más energía de la que tiene la atmósfera."""
        _, _, gam = props(Wb[4], Wb[5])
        c = jnp.sqrt(gam * Wb[3] / Wb[0])
        un = Wb[1] * nx + Wb[2] * nr
        sale = Wb.at[3].set(jnp.where(un < c, p_amb, Wb[3]))
        p = jnp.minimum(Wb[3], p_amb)
        M2 = 2 / (g_a - 1) * ((p_amb / p) ** ((g_a - 1) / g_a) - 1)
        T = gas["T_amb"] / (1 + 0.5 * (g_a - 1) * M2)
        vel = jnp.sqrt(M2 * g_a * R_a * T)
        entra = jnp.stack([p / (R_a * T), -vel * nx, -vel * nr, p, 0 * p, 1 + 0 * p])
        return jnp.where(un >= 0, sale, entra)

    def fantasmas_E(WI, WE):
        # izquierda: tobera (filas < nr_sal), labio = pared (siguientes n_lab), atmósfera por encima
        abierta_izq = abierto(WE[:, 0], -1.0, 0.0)
        izq = jnp.stack([abierta_izq, abierta_izq], axis=1)
        izq = izq.at[:, :, :nr_sal].set(WI[:, -2:, :])
        labio = WE[:, 1::-1, nr_sal:nr_sal + n_lab].at[1].multiply(-1)
        izq = izq.at[:, :, nr_sal:nr_sal + n_lab].set(labio)
        # derecha (aguas abajo): atmósfera; si sale supersónico, extrapolación pura
        ult = abierto(WE[:, -1], 1.0, 0.0)
        der = jnp.stack([ult, ult], axis=1)
        W = jnp.concatenate([izq, WE, der], axis=1)
        sup = abierto(W[:, :, -1], 0.0, 1.0)
        arriba = jnp.stack([sup, sup], axis=2)
        return jnp.concatenate([con_eje(W), W, arriba], axis=2)

    def minmod(a, b):
        return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)

    def muscl(Wg, eje):
        """Estados izquierdo/derecho en las caras interiores a lo largo de `eje` (1 o 2)."""
        n = Wg.shape[eje]
        sl = lambda a, b: jax.lax.slice_in_dim(Wg, a, b, axis=eje)
        dm = sl(1, n - 1) - sl(0, n - 2)
        dp = sl(2, n) - sl(1, n - 1)
        s = minmod(dm, dp)
        c = sl(1, n - 1)
        WL = jax.lax.slice_in_dim(c + 0.5 * s, 0, n - 3, axis=eje)
        WR = jax.lax.slice_in_dim(c - 0.5 * s, 1, n - 2, axis=eje)
        return WL, WR

    def hllc(WL, WR, nx, nr):
        def lado(W):
            rho, u, v, p, Yr, Ya = W
            _, _, gam = props(Yr, Ya)
            c = jnp.sqrt(gam * p / rho)
            un = u * nx + v * nr
            E = p / (gam - 1) + rho * Yr * q + 0.5 * rho * (u * u + v * v)
            U = jnp.stack([rho, rho * u, rho * v, E, rho * Yr, rho * Ya])
            F = jnp.stack([rho * un, rho * u * un + p * nx, rho * v * un + p * nr, (E + p) * un,
                           rho * Yr * un, rho * Ya * un])
            return rho, u, v, p, Yr, Ya, c, un, E, U, F

        rL, uL, vL, pL, YrL, YaL, cL, unL, EL, UL, FL = lado(WL)
        rR, uR, vR, pR, YrR, YaR, cR, unR, ER, UR, FR = lado(WR)
        SL = jnp.minimum(unL - cL, unR - cR)
        SR = jnp.maximum(unL + cL, unR + cR)
        Ss = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / (rL * (SL - unL) - rR * (SR - unR))

        def estrella(r, u, v, p, Yr, Ya, un, E, S):
            f = r * (S - un) / (S - Ss)
            return jnp.stack([f, f * (u + (Ss - un) * nx), f * (v + (Ss - un) * nr),
                              f * (E / r + (Ss - un) * (Ss + p / (r * (S - un)))), f * Yr, f * Ya])

        UsL = estrella(rL, uL, vL, pL, YrL, YaL, unL, EL, SL)
        UsR = estrella(rR, uR, vR, pR, YrR, YaR, unR, ER, SR)
        return jnp.where(SL >= 0, FL, jnp.where(Ss >= 0, FL + SL * (UsL - UL),
                         jnp.where(SR > 0, FR + SR * (UsR - UR), FR)))

    def rhs_bloque(U, W, Wg, G):
        WLx, WRx = muscl(Wg[:, :, 2:-2], 1)                     # caras i: (NV, Nx+1, Nr)
        Fx = hllc(WLx, WRx, 1.0, 0.0) * G["Sx"]
        WLr, WRr = muscl(Wg[:, 2:-2, :], 2)                     # caras j: (NV, Nx, Nr+1)
        Fr = hllc(WLr, WRr, G["nx"], G["nr"]) * G["Sr"]
        div = (Fx[:, 1:] - Fx[:, :-1]) + (Fr[:, :, 1:] - Fr[:, :, :-1])
        src = jnp.zeros_like(U).at[2].set(W[3] * G["A"]).at[4].set(-U[4] * G["V"] / tau_c)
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

    def dt_bloque(W, G):
        _, _, gam = props(W[4], W[5])
        c = jnp.sqrt(gam * W[3] / W[0])
        return cfl / jnp.max((jnp.abs(W[1]) + c) / G["hx"] + (jnp.abs(W[2]) + c) / G["hr"])

    def paso(Us):
        UI, UE = Us
        dt = dt_bloque(prim(UI), GI)
        if UE is not None:
            dt = jnp.minimum(dt, dt_bloque(prim(UE), GE))
        suma = lambda a, b, s: jax.tree_util.tree_map(lambda x, y: x + s * y, a, b)
        k1, _, _ = rhs(Us)
        U1 = suma(Us, k1, dt)
        k2, _, _ = rhs(U1)
        U2 = suma(U1, k2, dt)
        return jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), Us, U2), dt

    @jax.jit
    def avanzar(Us, t, nsteps):
        def cuerpo(_, c):
            Us, t = c
            Us, dt = paso(Us)
            return Us, t + dt
        return jax.lax.fori_loop(0, nsteps, cuerpo, (Us, t))

    @jax.jit
    def diagnostico(Us):
        _, (WI, _), Fx = rhs(Us)
        mdot_in = 2 * jnp.pi * Fx[0, 0].sum()
        mdot_out = 2 * jnp.pi * Fx[0, -1].sum()                  # plano de salida de la tobera
        empuje = 2 * jnp.pi * (Fx[1, -1] - p_amb * GI["Sx"][-1]).sum()
        pc = (WI[3, 0] * GI["V"][0]).sum() / GI["V"][0].sum()   # presión media en la cara del inyector
        return mdot_in, mdot_out, empuje, pc

    return dict(prim=prim, cons=cons, avanzar=avanzar, diagnostico=diagnostico, rhs=rhs, props=props,
                W_amb=W_amb)


def estado_inicial(geo, gas, solver, p0):
    """Productos con la solución 1D isentrópica de tobera (subsónica antes de la garganta,
    supersónica después). Así el arranque no empieza con una onda de choque violenta."""
    g, R, T0 = gas["gamma_p"], gas["R_p"], gas["Tc"]
    x = geo["xc"]
    Rw = r_pared(x * 1e3) * 1e-3
    ar = (Rw / (R_T * 1e-3)) ** 2

    def a_ratio(M):
        return (1 / M) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * M * M)) ** ((g + 1) / (2 * (g - 1)))

    sup = x > -Z_THR0 * 1e-3
    M = np.where(sup, 2.0, 0.2)
    for _ in range(60):  # Newton sobre A/A* = f(M)
        f = a_ratio(M) - ar
        dM = 1e-6
        df = (a_ratio(M + dM) - a_ratio(M)) / dM
        M = np.clip(M - f / df, 1e-3, 5)
    M = np.where(x * 1e3 < -Z_THR0 + 1e-9, np.minimum(M, 1.0), M)
    T = T0 / (1 + 0.5 * (g - 1) * M * M)
    p = p0 * (T / T0) ** (g / (g - 1))
    rho = p / (R * T)
    u = M * np.sqrt(g * R * T)
    W = np.stack([rho, u, 0 * u, p, 0 * u, 0 * u])
    return solver["cons"](jnp.asarray(W))


def prueba_equilibrio(geo, gas):
    """Gas en reposo a presión uniforme: la fuerza neta en cada celda debe ser ~0."""
    s = construir(geo, gas, p0=1e6, T0_in=300.0, p_amb=1e5, tau_c=1.0)
    sh = geo["V"].shape
    W = jnp.stack([jnp.full(sh, 2.0), jnp.zeros(sh), jnp.zeros(sh), jnp.full(sh, 1e6), jnp.zeros(sh),
                   jnp.zeros(sh)])
    (k, _), _, _ = s["rhs"]((s["cons"](W), None))
    # fuerza neta por celda / fuerza de presión p·A (excluye entrada y salida, que no son paredes)
    neta = jnp.abs(k[1:3, 1:-1] * jnp.asarray(geo["V"])[1:-1])
    return float(neta.max() / (1e6 * geo["A"][1:-1].max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--of", type=float, default=E.OPERACION["OF"])
    ap.add_argument("--pc-psi", type=float, default=HALFCAT["Pc_psi"])
    ap.add_argument("--tau-ms", type=float, default=E.OPERACION["tau_combustion_ms"], help="tiempo característico de combustión")
    ap.add_argument("--h", type=float, default=E.CFD["h_mm"], help="tamaño de celda axial [mm]")
    ap.add_argument("--nr", type=int, default=E.CFD["nr"], help="celdas en radio (bloque interior)")
    ap.add_argument("--pluma-mm", type=float, default=0.0,
                    help="largo del dominio exterior detrás de la tobera (0 = sin chorro)")
    ap.add_argument("--r-lejos-mm", type=float, default=E.CFD["pluma_r_mm"], help="radio del dominio exterior")
    ap.add_argument("--reiniciar", default="",
                    help="npz de una corrida anterior con la misma malla interior: arranca desde su último instante")
    ap.add_argument("--continuar", default="",
                    help="npz de una corrida con la misma malla (ambos bloques): sigue desde su último "
                         "instante y guarda la serie completa (anterior + nueva)")
    ap.add_argument("--t-fin-ms", type=float, default=E.CFD["t_fin_2d_ms"])
    ap.add_argument("--dt-guardar-ms", type=float, default=E.CFD["dt_guardar_2d_ms"])
    ap.add_argument("--salida", default="")
    a = ap.parse_args()
    if not a.salida:
        nombre = "cfd_pluma.npz" if a.pluma_mm > 0 else "cfd_combustion.npz"
        a.salida = os.path.join(RAIZ, "results", nombre)

    p0 = a.pc_psi * PSI
    p_amb = HALFCAT["p_amb_psi"] * PSI
    t0 = time.time()
    gas = modelo_gas(a.of, p0)
    print(f"Gas (equilibrio JAX, {time.time() - t0:.0f} s): Tc = {gas['Tc']:.0f} K, γ_p = {gas['gamma_p']:.4f}, "
          f"MW_p = {gas['MW_p'] * 1e3:.2f} g/mol, γ_r = {gas['gamma_r']:.4f}, q = {gas['q'] / 1e6:.3f} MJ/kg")

    xn, rn = malla(a.h, a.nr)
    geoI = geometria(xn, rn)
    print(f"Geometría '{E.GEOMETRIA}': inyector en z = {Z_INY:.3f} mm, garganta de {Z_THR0:.3f} a {Z_THR1:.3f}, "
          f"salida en {Z_EXIT:.3f}")
    print(f"Bloque I (cámara + tobera): {geoI['V'].shape[0]} x {geoI['V'].shape[1]} = {geoI['V'].size} celdas")
    print(f"Prueba de equilibrio (p uniforme en reposo): residuo relativo {prueba_equilibrio(geoI, gas):.1e}")
    geoE = xE = rE = None
    nr_sal = n_lab = None
    if a.pluma_mm > 0:
        xE, rE, nr_sal, n_lab = malla_exterior(xn, rn, a.pluma_mm, a.r_lejos_mm)
        geoE = geometria(xE, rE)
        print(f"Bloque E (chorro): {geoE['V'].shape[0]} x {geoE['V'].shape[1]} = {geoE['V'].size} celdas, "
              f"{a.pluma_mm:.0f} mm aguas abajo, r hasta {rE[0, -1]:.0f} mm; aire a "
              f"{HALFCAT['p_amb_psi']:.2f} psi y {T_AMB:.1f} K")

    s = construir(geoI, gas, p0, gas["T_in"], p_amb, a.tau_ms * 1e-3, geoE, nr_sal, n_lab)
    UI = estado_inicial(geoI, gas, s, p0)
    if a.reiniciar:
        d = np.load(a.reiniciar)
        Wr = d["W_I"][-1] if "W_I" in d else d["W"][-1]
        if Wr.shape[0] == 5:                      # formato anterior: sin aire
            Wr = np.concatenate([Wr, np.zeros_like(Wr[:1])])
        if Wr.shape[1:] != geoI["V"].shape:
            raise SystemExit(f"--reiniciar: la malla de {a.reiniciar} es {Wr.shape[1:]}, no {geoI['V'].shape}")
        UI = s["cons"](jnp.asarray(Wr.astype(float)))
        print(f"Bloque I reiniciado desde {a.reiniciar} (t = {float(d['tiempos'][-1]) * 1e3:.2f} ms)")
    UE = None
    if geoE is not None:
        UE = s["cons"](jnp.broadcast_to(s["W_amb"][:, None, None], (NV,) + geoE["V"].shape))
    Us = (UI, UE)

    t = 0.0
    tiempos, campos_I, campos_E, diag = [], [], [], []
    bloque = 100
    proximo = 0.0
    if a.continuar:
        d = np.load(a.continuar)
        if d["W_I"].shape[2:] != geoI["V"].shape or (geoE is not None and (
                "W_E" not in d or d["W_E"].shape[2:] != geoE["V"].shape)):
            raise SystemExit(f"--continuar: la malla de {a.continuar} no coincide con la pedida")
        tiempos, diag = list(d["tiempos"][:-1]), [list(v) for v in d["diag"][:-1]]
        campos_I = list(d["W_I"][:-1])
        campos_E = list(d["W_E"][:-1]) if geoE is not None else []
        UI = s["cons"](jnp.asarray(d["W_I"][-1].astype(float)))
        UE = s["cons"](jnp.asarray(d["W_E"][-1].astype(float))) if geoE is not None else None
        Us = (UI, UE)
        t = proximo = float(d["tiempos"][-1])
        print(f"Continuando {a.continuar} desde t = {t * 1e3:.3f} ms")
    t_ini = time.time()

    def guardar(Us, t):
        tiempos.append(t)
        campos_I.append(np.asarray(s["prim"](Us[0])).astype(np.float32))
        if Us[1] is not None:
            campos_E.append(np.asarray(s["prim"](Us[1])).astype(np.float32))
        d = [float(v) for v in s["diagnostico"](Us)]
        diag.append([t] + d)
        return d

    while t < a.t_fin_ms * 1e-3 - 1e-12:
        if t >= proximo - 1e-12:
            d = guardar(Us, t)
            print(f"  t = {t * 1e3:6.3f} ms  ṁ_in = {d[0]:.4f}  ṁ_tobera = {d[1]:.4f} kg/s  "
                  f"F = {d[2]:7.1f} N  Pc = {d[3] / PSI:6.1f} psi   ({time.time() - t_ini:5.0f} s)", flush=True)
            proximo += a.dt_guardar_ms * 1e-3
        Us, t = s["avanzar"](Us, t, bloque)
        t = float(t)
        if not np.isfinite(np.asarray(Us[0])).all() or (Us[1] is not None and not np.isfinite(np.asarray(Us[1])).all()):
            raise SystemExit(f"la solución divergió en t = {t * 1e3:.3f} ms")
    guardar(Us, t)

    os.makedirs(os.path.dirname(a.salida), exist_ok=True)
    extra = {}
    if geoE is not None:
        extra = dict(W_E=np.array(campos_E), x_nodos_E=xE, r_nodos_E=rE, z_nodos_E=-xE,
                     xc_E=geoE["xc"] * 1e3, rc_E=geoE["rc"] * 1e3)
    np.savez_compressed(
        a.salida, x_nodos=xn, r_nodos=rn, z_nodos=-xn, xc=geoI["xc"] * 1e3, rc=geoI["rc"] * 1e3,
        tiempos=np.array(tiempos), W_I=np.array(campos_I), diag=np.array(diag),
        nombres_W=np.array(["rho", "u", "v", "p", "Y_reactivos", "Y_aire"]),
        gas=json.dumps({k: v for k, v in gas.items()}), args=json.dumps(vars(a)),
        halfcat=json.dumps(HALFCAT), geometria=E.GEOMETRIA, **extra)
    print(f"Guardado {a.salida}  ({time.time() - t_ini:.0f} s de cálculo)")


if __name__ == "__main__":
    main()
