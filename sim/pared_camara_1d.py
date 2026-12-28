"""
Calentamiento transitorio de la pared de la cámara (Mojave Sphinx, CMBR-200DI-250B-525L)
durante un encendido de 7.5 s con gases a 2200 K.

GEOMETRÍA (medida del STEP): r_i = 25.4 mm, r_o = 38.1 mm  -> pared de 12.7 mm.
MATERIAL: acero inoxidable AISI 304, propiedades función de T (Incropera, Tabla A.1).

------------------------------------------------------------------------------------------
DE DÓNDE SALE LA ECUACIÓN
Tomamos un anillo de pared entre r y r+dr, de longitud L. Balance de energía en dt:
    (calor que entra por r) - (calor que sale por r+dr) = energía acumulada
    [Q(r) - Q(r+dr)] dt = rho c_p (2 pi r dr L) dT
Ley de Fourier (el calor fluye de caliente a frío, proporcional al gradiente):
    Q(r) = -k (dT/dr) (2 pi r L)          <- el área atravesada crece con r
Dividiendo entre 2 pi L dr dt:
    rho c_p r dT/dt = d/dr( k r dT/dr )
La 'r' dentro de la derivada es lo único que distingue un cilindro de una placa plana:
el mismo calor se reparte en un área cada vez mayor hacia afuera.

Por qué 1D (solo radial): la cámara mide 111 mm de largo y la pared 12.7 mm; lejos de los
extremos el gradiente axial es pequeño frente al radial. Los extremos (inyector, tobera)
se tratan aparte.

CONDICIONES DE CONTORNO
 Caso A  pared interna fija a 2200 K (cota superior, NO física: el 304 funde a ~1670-1720 K).
 Caso B  gas a T_g = 2200 K que calienta la pared por convección:
             q = h_g (T_g - T_pared)     (ley de enfriamiento de Newton)
 Exterior (ambos): convección natural + radiación al ambiente a 300 K:
             q = h_ext (T - T_amb) + eps sigma (T^4 - T_amb^4)
         La radiación se linealiza como h_rad = eps sigma (T^2 + T_amb^2)(T + T_amb),
         que sale de factorizar T^4 - T_amb^4 = (T^2+T_amb^2)(T+T_amb)(T-T_amb).

MÉTODO NUMÉRICO: volúmenes finitos, Euler implícito (estable para cualquier dt), con
iteración de Picard para k(T) y c_p(T) en cada paso.
------------------------------------------------------------------------------------------
"""
import os
import sys

import numpy as np
from scipy.linalg import solve_banded

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rutas  # noqa: E402
from rutas import res  # noqa: E402
import entradas as E  # noqa: E402

SIGMA = 5.670374419e-8  # W/m2K4, Stefan-Boltzmann

# --- AISI 304 (Incropera, Fundamentals of Heat and Mass Transfer, Tabla A.1) ---
_T  = np.array(E.MATERIAL["T_tabla"], float)
_k  = np.array(E.MATERIAL["k_tabla"], float)                 # W/mK
_cp = np.array(E.MATERIAL["cp_tabla"], float)                # J/kgK
RHO = E.MATERIAL["rho"]                                      # kg/m3
T_FUSION = E.MATERIAL["T_solidus"]                           # K, solidus aprox. del 304
_TE = E.TERMICO
T_GAS = _TE["T_gas_supuesta"]                                 # K, casos A y B
R_I, R_O = E.MOTOR["r_camara"] * 1e-3, E.MOTOR["r_exterior_camara"] * 1e-3   # m


def k_304(T):
    return np.interp(T, _T, _k)   # fuera de la tabla se mantiene el último valor


def cp_304(T):
    return np.interp(T, _T, _cp)


def simular(caso, h_gas=None, r_i=E.MOTOR["r_camara"] * 1e-3, r_o=E.MOTOR["r_exterior_camara"] * 1e-3,
            t_fin=_TE["t_encendido_s"], T0=_TE["T_inicial"], T_gas=_TE["T_gas_supuesta"],
            h_ext=_TE["h_ext"], eps=_TE["eps_ext"], T_amb=_TE["T_amb"], N=_TE["N_1d"], dt=_TE["dt_1d_s"],
            guardar_cada=_TE["guardar_cada_s"]):
    """Devuelve (tiempos, T_int, T_ext, perfiles, r_centros)."""
    rf = np.linspace(r_i, r_o, N + 1)            # caras
    rc = 0.5 * (rf[:-1] + rf[1:])                # centros
    dr = rf[1] - rf[0]
    vol = 0.5 * (rf[1:] ** 2 - rf[:-1] ** 2)     # volumen por radián y por metro: int r dr
    T = np.full(N, T0)

    tiempos, Tin, Tout, perfiles = [0.0], [T0], [T0], [(0.0, T.copy())]
    n_pasos = int(round(t_fin / dt))
    cada = int(round(guardar_cada / dt))

    for n in range(1, n_pasos + 1):
        T_old = T.copy()
        for _ in range(4):                       # Picard: propiedades con la T más reciente
            k = k_304(T)
            C = RHO * cp_304(T) * vol / dt
            kf = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])      # media armónica en caras internas
            G = kf * rf[1:-1] / dr                            # conductancia entre celdas

            # Pared interna: conductancia del gas (o la pared fija) hasta el centro de la celda 0
            r_half = 0.5 * dr / k[0]                          # resistencia de media celda
            if caso == "A":
                G_in = rf[0] / r_half
                T_in_ref = T_gas
            else:
                G_in = rf[0] / (1.0 / h_gas + r_half)        # resistencias en serie
                T_in_ref = T_gas
            # Pared externa: convección + radiación linealizada
            Ts_ext = T[-1]
            h_rad = eps * SIGMA * (Ts_ext ** 2 + T_amb ** 2) * (Ts_ext + T_amb)
            G_out = rf[-1] / (1.0 / (h_ext + h_rad) + 0.5 * dr / k[-1])

            diag = C.copy()
            diag[:-1] += G
            diag[1:] += G
            diag[0] += G_in
            diag[-1] += G_out
            rhs = C * T_old
            rhs[0] += G_in * T_in_ref
            rhs[-1] += G_out * T_amb
            ab = np.zeros((3, N))
            ab[0, 1:] = -G
            ab[1] = diag
            ab[2, :-1] = -G
            T_new = solve_banded((1, 1), ab, rhs)
            if np.max(np.abs(T_new - T)) < 1e-6:
                T = T_new
                break
            T = T_new

        if n % cada == 0 or n == n_pasos:
            t = n * dt
            # temperatura de las superficies: extrapolando con el flujo de la media celda
            if caso == "A":
                T_s_in = T_gas
            else:
                q = (T_gas - T[0]) / (1 / h_gas + 0.5 * dr / k[0])
                T_s_in = T_gas - q / h_gas
            q_o = (T[-1] - T_amb) / (1 / (h_ext + h_rad) + 0.5 * dr / k[-1])
            T_s_out = T[-1] - q_o * 0.5 * dr / k[-1]
            tiempos.append(t); Tin.append(T_s_in); Tout.append(T_s_out); perfiles.append((t, T.copy()))
    return np.array(tiempos), np.array(Tin), np.array(Tout), perfiles, rc


def h_bartz(pc, cstar=1500.0, Dt=2e-3 * E.MOTOR["r_garganta"],
            area_ratio=(E.MOTOR["r_garganta"] / E.MOTOR["r_camara"]) ** 2, mu=8e-5, cp=2000.0, Pr=0.7, rc_curv=None):
    """Correlación de Bartz simplificada (factor de corrección de capa límite sigma = 1).
    h = 0.026/Dt^0.2 * (mu^0.2 cp / Pr^0.6) * (pc/c*)^0.8 * (Dt/rc)^0.1 * (At/A)^0.9
    Sale de la correlación de tubo turbulento Nu = 0.026 Re^0.8 Pr^0.4, reescribiendo el
    flujo másico por área como pc/c* (definición de velocidad característica:
    c* = pc At / m_dot) y escalando con (At/A)^0.9 porque G = m_dot/A."""
    rc_curv = rc_curv or Dt
    return (0.026 / Dt ** 0.2) * (mu ** 0.2 * cp / Pr ** 0.6) * (pc / cstar) ** 0.8 \
        * (Dt / rc_curv) ** 0.1 * area_ratio ** 0.9


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=== Verificación del método ===")
    # 1) estado estacionario con propiedades constantes vs solución analítica logarítmica
    #    d/dr(r dT/dr)=0 -> T = a + b ln r; con T(r_i) = T del gas y T(r_o) = T ambiente fijas (h_ext enorme)
    k_bak, cp_bak = k_304, cp_304
    k_304 = lambda T: np.full_like(T, 20.0)
    cp_304 = lambda T: np.full_like(T, 500.0)
    t, Ti, To, perf, rc = simular("A", t_fin=400.0, dt=0.5, h_ext=1e9, eps=0.0, guardar_cada=400.0)
    T_amb = _TE["T_amb"]
    T_exacta = T_GAS + (T_amb - T_GAS) * np.log(rc / R_I) / np.log(R_O / R_I)
    print(f"  estacionario vs. solución logarítmica exacta: error máx = {np.max(np.abs(perf[-1][1]-T_exacta)):.2e} K")
    k_304, cp_304 = k_bak, cp_bak

    # 2) convergencia de malla y paso de tiempo (caso A)
    _, _, To1, _, _ = simular("A", N=100, dt=2e-3)
    _, _, To2, _, _ = simular("A", N=200, dt=1e-3)
    _, _, To3, _, _ = simular("A", N=400, dt=5e-4)
    print(f"  T exterior a 7.5 s (caso A) con N=100/200/400: {To1[-1]:.2f} / {To2[-1]:.2f} / {To3[-1]:.2f} K")

    print(f"\n=== Resultados (pared de {(R_O - R_I) * 1e3:g} mm, 304, {_TE['t_encendido_s']:g} s, T inicial {_TE['T_inicial']:g} K) ===")
    resultados = {}
    t, Ti, To, perfA, rc = simular("A")
    resultados[f"A: pared interna fija {T_GAS:.0f} K"] = (t, Ti, To, perfA)
    for pc_psi in _TE["Pc_barrido_1d_psi"]:
        pc = pc_psi * 6894.76
        h = h_bartz(pc)
        t, Ti, To, perf, rc = simular("B", h_gas=h)
        resultados[f"B: gas {T_GAS:.0f} K, Pc={pc_psi} psi (h≈{h:.0f} W/m²K)"] = (t, Ti, To, perf)

    print(f"{'caso':55s} {'T int máx':>10s} {'T ext 7.5s':>11s}")
    for nombre, (t, Ti, To, perf) in resultados.items():
        aviso = "  <-- supera fusión del 304" if Ti.max() > T_FUSION else ""
        print(f"{nombre:55s} {Ti.max():8.0f} K {To[-1]:9.1f} K{aviso}")

    # --- guardar datos para análisis/render posterior ---
    import json
    datos = {}
    for i, (nombre, (t, Ti, To, perf)) in enumerate(resultados.items()):
        datos[f"caso{i}_t"] = t
        datos[f"caso{i}_T_int"] = Ti
        datos[f"caso{i}_T_ext"] = To
        datos[f"caso{i}_perfil_t"] = np.array([p[0] for p in perf])
        datos[f"caso{i}_perfil_T"] = np.array([p[1] for p in perf])
    datos["r_centros_m"] = rc
    np.savez_compressed(res("camara_1d.npz"), **datos)
    with open(res("camara_1d.json"), "w") as f:
        json.dump({"casos": list(resultados.keys()), "material": E.MATERIAL["nombre"],
                   "r_i_mm": E.MOTOR["r_camara"], "r_o_mm": E.MOTOR["r_exterior_camara"],
                   "t_fin_s": _TE["t_encendido_s"], "T_gas_K": T_GAS,
                   "unidades": "T en K, t en s, r en m"}, f, ensure_ascii=False, indent=1)
    print("Datos: resultados/camara_1d.npz (+ .json con la descripción)")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for nombre, (t, Ti, To, perf) in resultados.items():
        l, = ax[0].plot(t, To, label=nombre)
        ax[0].plot(t, Ti, "--", color=l.get_color(), alpha=0.6)
    ax[0].axhline(T_FUSION, color="k", lw=0.8, ls=":")
    ax[0].text(0.1, T_FUSION + 20, f"fusión 304 (~{T_FUSION:.0f} K)", fontsize=8)
    ax[0].set(xlabel="t [s]", ylabel="T [K]", title="Superficie externa (—) e interna (--)")
    ax[0].legend(fontsize=7)
    for t_, T_ in perfA[::30]:
        ax[1].plot((rc - R_I) * 1e3, T_, label=f"t={t_:.1f} s")
    ax[1].set(xlabel="profundidad desde la pared interna [mm]", ylabel="T [K]",
              title="Caso A: perfil en la pared")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rutas.fig("pared_camara_1d.png"), dpi=130)
    print("\nGráfica:", rutas.fig("pared_camara_1d.png"))
