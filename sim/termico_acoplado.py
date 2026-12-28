"""Caso C: calentamiento de la pared de acero con el gas de la SIMULACIÓN de flujo (no 2200 K fijos).

Mismo modelo de elementos finitos, malla y material que `camara_tobera_2d.py` (casos A y B). Lo único que
cambia es el borde del lado gas:  q = h(z, T_pared)·(T_aw(z) − T_pared).

------------------------------------------------------------------------------------------------
POR QUÉ SE PUEDE ACOPLAR "EN UN SENTIDO Y CASI ESTACIONARIO"
  El gas llega a régimen en ~2 ms, y la pared tarda segundos: su escala es δ²/α con δ ~ mm, α ≈ 4.6e-6 m²/s.
  Durante el encendido, la pared ve entonces siempre el gas en régimen. Y la simulación de flujo es sin
  viscosidad, así que el gas no "siente" la temperatura de la pared. Basta con sacar del flujo, una vez,
  las condiciones junto a la pared.

DE DÓNDE SALE h: BARTZ CON PROPIEDADES LOCALES
  La correlación de Bartz que usa el caso B es
      h = 0.026/D_t^0.2 · (μ^0.2 c_p/Pr^0.6)_0 · (p_c/c*)^0.8 · (D_t/r_curv)^0.1 · (A_t/A)^0.9 · σ
  Por definición de c* (c* = p_c A_t/ṁ), (p_c/c*)(A_t/A) = ṁ/A = G, el flujo másico por unidad de área.
  Y como A ∝ D², (A_t/A)^0.1 = (D_t/D)^0.2, que convierte 0.026/D_t^0.2 en 0.026/D^0.2. Así que
      h = 0.026/D^0.2 · (μ^0.2 c_p/Pr^0.6)_0 · G^0.8 · σ
  es la misma fórmula escrita con magnitudes LOCALES. Aquí G = ρ|V| y la composición salen de la celda de
  gas junto a la pared, y D = 2R(z). Así la zona sin quemar junto al inyector y la esquina de la garganta
  salen de la simulación, no de una ley de áreas.

  Propiedades de transporte (no hay datos; aproximaciones con origen claro):
    μ  : fórmula de Bartz para gases de combustión, μ = 46.6e-10·MW^0.5·T^0.6 [lb/(in·s), T en °R]
         (teoría cinética: μ ∝ √(m·T)/σ_col², con la sección eficaz bajando algo con T, de ahí 0.6 y no 0.5)
    Pr : Eucken. La conductividad de un gas poliatómico es k = μ(c_p + 5/4·R) (el término 5/4·R es la
         traslación, que se transporta mejor que la energía interna). Entonces
         Pr = c_p μ/k = c_p/(c_p + 1.25 R) = 4γ/(9γ − 5)
    σ  : corrección de Bartz por la variación de propiedades a través de la capa límite (el gas junto a la
         pared fría es más denso y menos viscoso). Con μ ∝ T^0.6:
         σ = [½ (T_w/T_0)(1 + (γ−1)/2·M²) + ½]^-0.68 · [1 + (γ−1)/2·M²]^-0.12
         Depende de la T de la pared, así que se recalcula en cada paso de tiempo.

TEMPERATURA QUE CALIENTA: temperatura de pared adiabática
  T_aw = T + r·V²/(2 c_p), con r = Pr^(1/3) (factor de recuperación de capa límite turbulenta).
  Sale de que, al frenarse el gas en la capa límite, no toda su energía cinética vuelve como calor:
  parte se va por conducción. Por eso T_aw queda entre la estática T y la de estancamiento T_0.

RADIACIÓN DEL GAS (entradas.RADIACION, modelo en radiacion_gas.py)
  "ninguna": solo convección (así se corrieron los casos hasta el 2026-12-25).
  "gris":    q = ε·σ·(T_g⁴ − T_w⁴) con un ε efectivo fijo (cota simple).
  "leckner": bandas de H2O y CO2. Por tramo de la pared se toma la sección transversal del CFD:
             p_H2O y p_CO2 de cada celda = p · X_productos · x_especie (composición de equilibrio de los
             productos), promediadas en el área; T del gas = media de T⁴ pesada con (p_H2O + p_CO2), que es
             lo que emite; L_m = 0.9·D local. ε_g no depende de la pared; α_g sí y se recalcula cada paso.
------------------------------------------------------------------------------------------------
"""
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis, ElementTriP1, FacetBasis, asm

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from rutas import RES, res  # noqa: E402
import entradas as E  # noqa: E402
_TE = E.TERMICO
import camara_tobera_2d as m2d  # noqa: E402
import radiacion_gas as rg  # noqa: E402
from pared_camara_1d import RHO, k_304, cp_304  # noqa: E402
_RAD = E.RADIACION

RU = 8.314462618
LBINS_A_PAS = 17.857967       # 1 lb/(in·s) en Pa·s


def gas_de(meta):
    g = json.loads(meta) if isinstance(meta, str) else meta
    return {k: float(g[k]) for k in ("cp_r", "cp_p", "cp_a", "R_r", "R_p", "R_a")}


def x_productos(gas_json):
    """Fracciones molares de equilibrio de los productos (H2O, CO2) del caso CFD."""
    if "x_productos" in gas_json:
        x = gas_json["x_productos"]
    else:                       # casos viejos: solo guardaban las 6 especies mayores -> recalcular
        sys.path.insert(0, os.path.join(os.path.dirname(AQUI), "combustion"))
        import equilibrio as eq
        b0, h0, _ = eq.reactivos(float(gas_json["of"]))
        _, nc = eq.equilibrio_HP(h0, float(gas_json["pc"]), b0)
        n = np.asarray(nc)
        x = {sp: float(v) for sp, v in zip(eq.ESPECIES, n / n.sum())}
    return x.get("H2O", 0.0), x.get("CO2", 0.0)


def _ruta_cfd(fuente):
    for c in (fuente, os.path.join(RES, fuente), os.path.join(RES, fuente + ".npz")):
        if os.path.isfile(c):
            return c
    raise SystemExit(f"no encuentro el caso CFD '{fuente}'")


def datos_pared(fuente="3d", t_prom_ms=_TE["t_promedio_pared_ms"]):
    """Estado del gas en la fila de celdas junto a la pared (bloque I), promediado en el tiempo
    (últimos t_prom_ms) y, en 3D, también en θ. Devuelve z [mm] y magnitudes en SI.
    fuente: "3d" (cuña), "2d" (cfd_pluma.npz) o la ruta de cualquier salida de cfd_axi.py.
    También devuelve, por tramo, el gas de toda la sección (para la radiación)."""
    if fuente == "3d":
        carp = os.path.join(RES, "cfd_cuna")
        mal = np.load(os.path.join(carp, "malla.npz"))
        gj = json.loads(str(mal["meta"]))["gas"]
        archivos = sorted(glob.glob(os.path.join(carp, "inst_*.npz")))
        ts = np.array([float(np.load(f)["t"]) for f in archivos])
        usar = [f for f, t in zip(archivos, ts) if t >= ts[-1] - t_prom_ms * 1e-3 - 1e-12]
        Wf = np.mean([np.load(f)["W_I"].astype(float) for f in usar], axis=0)        # (7, Nx, Nr, Nt)
        rho, u, v, w, p, Yr, Ya = Wf
        Vel = np.sqrt(u ** 2 + v ** 2 + w ** 2)
        # promedio en θ de magnitudes (w es ~0 en la media)
        rho, Vel, p, Yr, Ya = (np.mean(a, axis=-1) for a in (rho, Vel, p, Yr, Ya))
        rn = mal["r_nodos"]
        z = -mal["xc"][:, -1]
        info = f"3D cuña, promedio en θ y en {len(usar)} instantes (t = {ts[-1] * 1e3 - t_prom_ms:.2f}–{ts[-1] * 1e3:.2f} ms)"
    else:
        ruta = os.path.join(RES, "cfd_pluma.npz") if fuente == "2d" else _ruta_cfd(fuente)
        d = np.load(ruta)
        gj = json.loads(str(d["gas"]))
        ts = d["tiempos"]
        sel = ts >= ts[-1] - t_prom_ms * 1e-3 - 1e-12
        Wf = d["W_I"][sel].astype(float).mean(axis=0)                                 # (6, Nx, Nr)
        rho, u, v, p, Yr, Ya = Wf
        Vel = np.hypot(u, v)
        rn = d["r_nodos"]
        z = -d["xc"][:, -1]
        info = f"2D axisimétrico ({os.path.basename(ruta)}, O/F {gj['of']:.2f}, Tc {gj['Tc']:.0f} K), promedio de {sel.sum()} instantes"
    # El CFD y el acero tienen que ser del mismo motor: si la pared del gas no está donde la del acero, el flujo de la
    # garganta caería sobre otro punto del metal.
    zn, r_malla = -(mal if fuente == "3d" else d)["x_nodos"][:, -1], rn[:, -1]
    if np.abs(m2d.r_gas(zn) - r_malla).max() > 0.05:
        raise SystemExit(f"El CFD '{fuente}' se corrió con otra geometría (pared hasta "
                         f"{np.abs(m2d.r_gas(zn) - r_malla).max():.2f} mm distinta de la '{E.GEOMETRIA}'). "
                         "Cámbiala en entradas.GEOMETRIA o con la variable MOTOR_GEOMETRIA.")
    gas = gas_de(gj)
    # ---- sección completa (radiación): presiones parciales y T que emite
    Ypf = np.clip(1 - Yr - Ya, 0.0, 1.0)
    Rf = Yr * gas["R_r"] + Ya * gas["R_a"] + Ypf * gas["R_p"]
    Tf = p / (rho * Rf)
    Xp = Ypf * gas["R_p"] / Rf                       # fracción molar de productos (R_k/R = (Y_k/MW_k)/(1/MW))
    xh, xc_ = x_productos(gj)
    ph, pc = p * Xp * xh, p * Xp * xc_
    rr = 0.5 * (rn[1:, :] + rn[:-1, :])              # radios de las caras radiales, por columna
    wA = 0.5 * (rr[:, 1:] ** 2 - rr[:, :-1] ** 2)    # área de cada anillo (por radián)
    sA = wA.sum(axis=1)
    ph_s, pc_s, P_s = ((a * wA).sum(1) / sA for a in (ph, pc, p))
    we = (ph + pc) * wA
    Trad = ((we * Tf ** 4).sum(1) / np.maximum(we.sum(1), 1e-30)) ** 0.25
    Trad = np.where(we.sum(1) > 0, Trad, (Tf * wA).sum(1) / sA)
    # ---- fila junto a la pared (convección)
    rho, Vel, p, Yr, Ya = (a[:, -1] for a in (rho, Vel, p, Yr, Ya))
    Yp = 1 - Yr - Ya
    cp = Yr * gas["cp_r"] + Ya * gas["cp_a"] + Yp * gas["cp_p"]
    R = Yr * gas["R_r"] + Ya * gas["R_a"] + Yp * gas["R_p"]
    gam = cp / (cp - R)
    T = p / (rho * R)
    M = Vel / np.sqrt(gam * R * T)
    T0 = T + Vel ** 2 / (2 * cp)
    Pr = 4 * gam / (9 * gam - 5)
    Taw = T + Pr ** (1 / 3) * Vel ** 2 / (2 * cp)
    MW = RU / R * 1e3                                                  # g/mol
    mu0 = 46.6e-10 * LBINS_A_PAS * np.sqrt(MW) * (1.8 * T0) ** 0.6
    D = 2 * m2d.r_gas(z) * 1e-3
    G = rho * Vel
    h0 = 0.026 / D ** 0.2 * mu0 ** 0.2 * cp / Pr ** 0.6 * G ** 0.8      # h con σ = 1
    orden = np.argsort(z)
    L_cm = _RAD["C_Lm"] * D * 100
    eg, eh, ec, de = rg.eps_gas(Trad, ph_s / 1e5, pc_s / 1e5, P_s / 1e5, L_cm)
    out = dict(z=z, T=T, T0=T0, Taw=Taw, M=M, gam=gam, cp=cp, Pr=Pr, mu0=mu0, G=G, h0=h0, p=p, Yr=Yr, D=D,
               Trad=Trad, pH2O=ph_s, pCO2=pc_s, Psec=P_s, Lm_cm=L_cm, eps_g=eg, eps_h2o=eh, eps_co2=ec)
    return {k: v[orden] for k, v in out.items()}, info


def sigma_bartz(Tw, T0, M, gam):
    f = 1 + 0.5 * (gam - 1) * M * M
    return (0.5 * Tw / T0 * f + 0.5) ** -0.68 * f ** -0.12


def entalpia_304(T):
    """∫_300^T c_p dT del acero [J/kg] (para el balance de energía)."""
    Tg = np.linspace(250, 2000, 3501)
    H = np.concatenate([[0], np.cumsum(0.5 * (cp_304(Tg[1:]) + cp_304(Tg[:-1])) * np.diff(Tg))])
    return np.interp(T, Tg, H) - np.interp(300.0, Tg, H)


def simular_C(mesh, pared, t_fin=_TE["t_encendido_s"], dt=_TE["dt_2d_s"], T0=_TE["T_inicial"], h_ext=_TE["h_ext"],
              eps=_TE["eps_ext"], T_amb=_TE["T_amb"], guardar_cada=_TE["guardar_cada_s"],
              f_h=1.0, f_T=1.0, eps_g=0.0, T_parar=None, radiacion=None, eps_w=_RAD["eps_pared"]):
    """Opciones de sensibilidad (por defecto, el caso C nominal):
      f_h    multiplica h de Bartz (incertidumbre de la correlación, ±30 %)
      f_T    multiplica T_aw, T_0 y la T del gas (gas más caliente: otra O/F junto a la pared)
      eps_g  emisividad efectiva gas-pared: q_rad = eps_g·σ·(T_g⁴ − T_w⁴), con T_g la T estática del gas
      T_parar  termina cuando el máximo del lado gas llega a esa T (para buscar duraciones límite)
      radiacion  None -> usa eps_g (gris; 0 = sin radiación). "leckner" -> bandas de H2O y CO2 con el gas
                 de la sección (pared["eps_g"], pared["Trad"]...); eps_w = emisividad de la pared interior
    """
    basis = Basis(mesh, ElementTriP1())
    fb_gas = FacetBasis(mesh, ElementTriP1(), facets=mesh.boundaries["gas"])
    fb_ext = FacetBasis(mesh, ElementTriP1(), facets=mesh.boundaries["ext"])
    z_q = fb_gas.global_coordinates().value[0] / m2d.MM                # z de los puntos de cuadratura
    zp = pared["z"]
    ip = lambda a: np.interp(z_q, zp, a)
    h0_q, Taw_q, T0_q, M_q, g_q, Tg_q = (ip(pared[k]) for k in ("h0", "Taw", "T0", "M", "gam", "T"))
    h0_q, Taw_q, T0_q, Tg_q = f_h * h0_q, f_T * Taw_q, f_T * T0_q, f_T * Tg_q
    bandas = radiacion == "leckner"
    if bandas:      # gas que radia: el de la sección, no la celda junto a la pared
        Tr_q, ph_q, pc_q, Ps_q, L_q, eg_q = (ip(pared[k]) for k in ("Trad", "pH2O", "pCO2", "Psec", "Lm_cm", "eps_g"))
        Tr_q = f_T * Tr_q
        ph_q, pc_q, Ps_q = ph_q / 1e5, pc_q / 1e5, Ps_q / 1e5
    usa_rad = bandas or eps_g > 0
    gas_nodes = np.unique(mesh.facets[:, mesh.boundaries["gas"]])
    # funcionales para el balance: ∫ f r ds y ∫ f r dA (por radián)
    from skfem import LinearForm

    @LinearForm
    def uno(v, w):
        return v * w.x[1]

    w_gas = asm(uno, fb_gas)          # vector: Σ_nodos (·) w_gas = ∫ (·) r ds en el borde gas
    w_vol = asm(uno, basis)

    T = np.full(basis.N, T0)
    n = int(round(t_fin / dt))
    cada = int(round(guardar_cada / dt))
    tiempos, campos, hist = [0.0], [T.copy()], []
    Tmax_hist = [[0.0, T0]]
    Q_gas = Q_ext = Q_conv = Q_rad = 0.0
    h_r = Tref_r = np.zeros_like(h0_q)
    for paso in range(1, n + 1):
        Tq = basis.interpolate(T)
        M = asm(m2d.masa, basis, cp=cp_304(Tq.value))
        K = asm(m2d.rigidez, basis, k=k_304(Tq.value))
        Te = fb_ext.interpolate(T).value
        h_tot = h_ext + eps * m2d.SIGMA * (Te ** 2 + T_amb ** 2) * (Te + T_amb)
        Tw_q = fb_gas.interpolate(T).value
        h_q = h0_q * sigma_bartz(Tw_q, T0_q, M_q, g_q)
        if bandas:
            # q = ε_w'σ(ε_g T_g⁴ − α_g T_w⁴) = h_r (T* − T_w); α_g depende de la T de la pared
            al_q = rg.alfa_gas(Tr_q, Tw_q, ph_q, pc_q, Ps_q, L_q)
            h_r, Tref_r = rg.robin(Tr_q, eg_q, Tw_q, al_q, eps_w)
        else:
            # gris, linealizada igual que la exterior: σ(Tg⁴−Tw⁴) = σ(Tg²+Tw²)(Tg+Tw)·(Tg−Tw)
            h_r = eps_g * m2d.SIGMA * (Tg_q ** 2 + Tw_q ** 2) * (Tg_q + Tw_q)
            Tref_r = Tg_q
        A = M / dt + K + asm(m2d.robin, fb_ext, h=h_tot) + asm(m2d.robin, fb_gas, h=h_q)
        b = M @ T / dt + asm(m2d.robin_rhs, fb_ext, h=h_tot, Tref=T_amb) + asm(m2d.robin_rhs, fb_gas, h=h_q, Tref=Taw_q)
        if usa_rad:
            A = A + asm(m2d.robin, fb_gas, h=h_r)
            b = b + asm(m2d.robin_rhs, fb_gas, h=h_r, Tref=Tref_r)
        T = splu(A.tocsc()).solve(b)
        # balance de energía (por radián): flujos con la T nueva (Euler implícito)
        Tw_n = fb_gas.interpolate(T).value
        Te_n = fb_ext.interpolate(T).value
        dQc = dt * asm(LinearForm(lambda v, w: w.h * (w.Ta - w.Tw) * v * w.x[1]), fb_gas,
                       h=h_q, Ta=Taw_q, Tw=Tw_n).sum()
        Q_gas += dQc
        Q_conv += dQc
        if usa_rad:
            dQr = dt * asm(LinearForm(lambda v, w: w.h * (w.Ta - w.Tw) * v * w.x[1]), fb_gas,
                           h=h_r, Ta=Tref_r, Tw=Tw_n).sum()
            Q_gas += dQr
            Q_rad += dQr
        Tmax_hist.append([paso * dt, float(T[gas_nodes].max())])
        Q_ext += dt * asm(LinearForm(lambda v, w: w.h * (w.Tw - w.Ta) * v * w.x[1]), fb_ext,
                          h=h_tot, Ta=T_amb, Tw=Te_n).sum()
        if paso % cada == 0:
            tiempos.append(paso * dt)
            campos.append(T.copy())
            hist.append([paso * dt, float(h_q.max()), float(h_q.min())])
        if T_parar is not None and T[gas_nodes].max() >= T_parar:
            break
    # energía almacenada en el acero (por radián): ∫ ρ H(T) r dA, con la integral exacta de la malla
    E_alm = RHO * asm(LinearForm(lambda v, w: w.H * v * w.x[1]), basis,
                      H=entalpia_304(basis.interpolate(T).value)).sum()
    Tw_q = fb_gas.interpolate(T).value
    q_conv = h_q * (Taw_q - Tw_q)
    q_rad = h_r * (Tref_r - Tw_q) if usa_rad else np.zeros_like(q_conv)
    bal = dict(Q_gas=Q_gas, Q_ext=Q_ext, E_alm=E_alm, Q_conv=Q_conv, Q_rad=Q_rad, Tmax_hist=np.array(Tmax_hist),
               q_conv=q_conv, q_rad=q_rad, Tw_q=Tw_q)
    return np.array(tiempos), np.array(campos), bal, (z_q, h_q, Taw_q)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Caso térmico C: pared de acero con el gas del CFD")
    ap.add_argument("fuente", nargs="?", default="3d", help='"3d" (cuña), "2d" (cfd_pluma) o ruta de una salida de cfd_axi.py')
    ap.add_argument("--radiacion", default=_RAD["modelo"], choices=["ninguna", "gris", "leckner"])
    ap.add_argument("--t-fin-s", type=float, default=_TE["t_encendido_s"])
    ap.add_argument("--nombre", default="", help="sufijo del archivo de salida")
    a = ap.parse_args()
    fuente = a.fuente
    pared, info = datos_pared(fuente)
    print(f"Datos de pared: {info}")
    print(f"Radiación del gas: {a.radiacion}"
          + (f" (ε = {_RAD['eps_gris']})" if a.radiacion == "gris" else "")
          + (f" (Leckner, ε pared = {_RAD['eps_pared']}, L_m = {_RAD['C_Lm']}·D)" if a.radiacion == "leckner" else ""))
    for nombre, zz in (("cámara, junto al inyector", 105.0), ("cámara media", 55.0), ("convergente", -6.0),
                       ("garganta", -16.0), ("divergente medio", -36.0), ("salida", -53.0)):
        i = np.argmin(np.abs(pared["z"] - zz))
        print(f"  z = {pared['z'][i]:7.1f} mm ({nombre:25s}): T_aw = {pared['Taw'][i]:6.0f} K, "
              f"M = {pared['M'][i]:4.2f}, G = {pared['G'][i]:6.0f} kg/m²s, h(σ=1) = {pared['h0'][i]:6.0f} W/m²K, "
              f"Y_r = {pared['Yr'][i]:.2f} | sección: T_rad = {pared['Trad'][i]:5.0f} K, "
              f"p_H2O = {pared['pH2O'][i] / 1e5:5.2f} bar, p_CO2 = {pared['pCO2'][i] / 1e5:4.2f} bar, ε_g = {pared['eps_g'][i]:.3f}")
    mesh = m2d.malla_acero()
    t0 = time.time()
    kw = dict(radiacion="leckner") if a.radiacion == "leckner" else dict(eps_g=_RAD["eps_gris"] if a.radiacion == "gris" else 0.0)
    tiempos, campos, bal, (z_q, h_q, Taw_q) = simular_C(mesh, pared, t_fin=a.t_fin_s, **kw)
    err = (bal["Q_gas"] - bal["Q_ext"] - bal["E_alm"]) / bal["Q_gas"]
    print(f"\nCaso C ({time.time() - t0:.0f} s). Balance de energía en {a.t_fin_s:g} s (motor entero = ×2π):")
    print(f"  entra por el lado gas {2 * np.pi * bal['Q_gas'] / 1e3:8.1f} kJ (convección {2 * np.pi * bal['Q_conv'] / 1e3:.1f}, "
          f"radiación {2 * np.pi * bal['Q_rad'] / 1e3:.1f}), sale al exterior "
          f"{2 * np.pi * bal['Q_ext'] / 1e3:6.2f} kJ, almacenado {2 * np.pi * bal['E_alm'] / 1e3:8.1f} kJ"
          f"  ->  error {100 * err:+.2f} %")
    ext_nodes = np.unique(mesh.facets[:, mesh.boundaries["ext"]])
    gas_nodes = np.unique(mesh.facets[:, mesh.boundaries["gas"]])
    Tf = campos[-1]
    ig = gas_nodes[np.argmax(Tf[gas_nodes])]
    print(f"  T máx lado gas a {a.t_fin_s:g} s: {Tf[ig]:.0f} K en z = {mesh.p[0, ig] / m2d.MM:.1f} mm")
    resumen = {}
    for nombre, zz in (("camara_media_z55", 55.0), ("brida_z-12", -12.0), ("ranura_z-31", -31.0),
                       ("salida_z-50", -50.0)):
        cand = ext_nodes[np.abs(mesh.p[0, ext_nodes] / m2d.MM - zz) < 1.0]
        resumen[nombre] = float(Tf[cand].max())
        print(f"  T pared externa, {nombre:18s}: {Tf[cand].max():6.0f} K")
    resumen["gas_max"] = float(Tf[ig]); resumen["z_gas_max_mm"] = float(mesh.p[0, ig] / m2d.MM)
    resumen["radiacion"] = a.radiacion
    if a.nombre:
        sufijo = a.nombre
    else:
        sufijo = "C" if fuente == "3d" else "C2d" if fuente == "2d" else "C_" + os.path.splitext(os.path.basename(fuente))[0]
        sufijo += "" if a.radiacion == "ninguna" else "_" + a.radiacion
    Tmh = bal.pop("Tmax_hist")
    np.savez_compressed(os.path.join(RES, f"camara_tobera_2d_caso{sufijo}.npz"), points=mesh.p,
                        triangles=mesh.t, tiempos=tiempos, T=campos.astype(np.float32),
                        pared_z=pared["z"], pared_Taw=pared["Taw"], pared_h0=pared["h0"], pared_M=pared["M"],
                        pared_Yr=pared["Yr"], pared_G=pared["G"], pared_Trad=pared["Trad"], pared_eps_g=pared["eps_g"],
                        pared_pH2O=pared["pH2O"], pared_pCO2=pared["pCO2"], pared_Lm_cm=pared["Lm_cm"],
                        hq_z=z_q.ravel(), hq_final=h_q.ravel(),
                        qconv_final=bal.pop("q_conv").ravel(), qrad_final=bal.pop("q_rad").ravel(),
                        Tw_final_q=bal.pop("Tw_q").ravel(), Tmax_hist=Tmh,
                        balance=json.dumps(bal), resumen=json.dumps(resumen), info=info)
    print(f"Guardado resultados/camara_tobera_2d_caso{sufijo}.npz")


if __name__ == "__main__":
    main()
