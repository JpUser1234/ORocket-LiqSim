"""Gráficas, verificación y video de las simulaciones de flujo reactivo.

Uso:  python graficar_cfd.py [archivo.npz] [--video]
  archivo por defecto: results/cfd_pluma.npz si existe; si no, results/cfd_combustion.npz

Sin chorro (cfd_combustion.npz):
  docs/images/study/cfd_combustion.png, results/cfd_pared.csv, renders/2D/video_cfd_combustion.mp4 (con --video)
Con chorro (cfd_pluma.npz):
  docs/images/study/cfd_pluma.png, results/cfd_pared.csv, renders/2D/video_cfd_pluma.mp4 (con --video)
Con otro archivo, las salidas llevan su nombre (cfd_tc2200.npz -> cfd_tc2200.png), para no pisar las anteriores.

results/cfd_pared.csv trae los valores del gas junto a la pared en régimen, en las coordenadas z
del modelo térmico (lo que necesita el acoplamiento térmico: p, T, ρu).
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SRC)
sys.path[:0] = [SRC, os.path.join(SRC, "sim")]
import entradas as E  # noqa: E402
import rutas  # noqa: E402
PSI = 6894.757293168
G0 = 9.80665
VISTA = dict(z=(130.0, -650.0), r=180.0)   # encuadre de figura y video cuando hay chorro [mm]


# ------------------------------------------------------------------ lectura
def cargar(archivo):
    d = np.load(archivo)
    WI = d["W_I"] if "W_I" in d else d["W"]
    WI = WI.astype(float)
    if WI.shape[1] == 5:   # formato anterior, sin aire
        WI = np.concatenate([WI, np.zeros_like(WI[:, :1])], axis=1)
    bloques = [dict(zn=d["z_nodos"], rn=d["r_nodos"], zc=-d["xc"], rc=d["rc"], W=WI)]
    if "W_E" in d:
        bloques.append(dict(zn=d["z_nodos_E"], rn=d["r_nodos_E"], zc=-d["xc_E"], rc=d["rc_E"],
                            W=d["W_E"].astype(float)))
    gas = json.loads(str(d["gas"]))
    gas.setdefault("cp_a", E.AIRE["cp"]); gas.setdefault("R_a", E.AIRE["R"])
    # La garganta sale de la malla de la propia corrida, no de entradas.py: así vale para cualquier geometría.
    zp, rp = d["z_nodos"][:, -1], d["r_nodos"][:, -1]
    R_t = float(rp.min())
    return dict(bloques=bloques, gas=gas, halfcat=json.loads(str(d["halfcat"])), t=d["tiempos"], diag=d["diag"],
                R_t=R_t, A_t=np.pi * (R_t * 1e-3) ** 2, z_garganta=float(zp[rp < R_t + 1e-6].max()),
                geometria=str(d["geometria"]) if "geometria" in d.files else "base")


def derivados(Wk, gas):
    rho, u, v, p, Yr, Ya = Wk
    Yp = 1 - Yr - Ya
    cp = Yr * gas["cp_r"] + Ya * gas["cp_a"] + Yp * gas["cp_p"]
    R = Yr * gas["R_r"] + Ya * gas["R_a"] + Yp * gas["R_p"]
    g = cp / (cp - R)
    T = p / (rho * R)
    M = np.hypot(u, v) / np.sqrt(g * p / rho)
    return T, M


# ------------------------------------------------------------------ verificación del interior
def verificar_interior(D):
    gas, halfcat, diag, t = D["gas"], D["halfcat"], D["diag"], D["t"]
    B = D["bloques"][0]
    Wf = B["W"][-1]
    Tf, Mf = derivados(Wf, gas)
    zc, rn = B["zc"][:, 0], B["rn"]
    g, Rp, Tc = gas["gamma_p"], gas["R_p"], gas["Tc"]
    mdot_in, mdot_out, F, pc = diag[-1, 1:]
    k_ult = diag[:, 0] > diag[-1, 0] - 0.5e-3
    mdot_in_m = diag[k_ult, 1].mean()
    # presión total de los productos al final de la cámara (z = 5 mm): p0 = p (1 + (γ-1)/2 M²)^(γ/(γ-1))
    i5 = np.argmin(np.abs(zc - 5.0))
    p0_col = Wf[3, i5] * (1 + 0.5 * (g - 1) * Mf[i5] ** 2) ** (g / (g - 1))
    p0p = float(np.sum(p0_col * (rn[i5, 1:] ** 2 - rn[i5, :-1] ** 2)) / rn[i5, -1] ** 2)
    # c* de gas ideal con γ constante: de ṁ = p0 A_t / c*, con el flujo crítico en la garganta (M = 1)
    cstar_ideal = np.sqrt(g * Rp * Tc) / (g * np.sqrt((2 / (g + 1)) ** ((g + 1) / (g - 1))))
    mdot_ideal = p0p * D["A_t"] / cstar_ideal
    a = rn[-1, 1:] ** 2 - rn[-1, :-1] ** 2
    m = Wf[0, -1] * Wf[1, -1] * a
    Y_salida = float((Wf[4, -1] * m).sum() / m.sum())
    pe = float((Wf[3, -1] * a).sum() / a.sum())
    var_pc = (diag[k_ult, 4].max() - diag[k_ult, 4].min()) / diag[-1, 4]
    lineas = [
        f"Interior (cámara + tobera) a t = {t[-1] * 1e3:.2f} ms",
        f"  ṁ entrada (prom. 0.5 ms) = {mdot_in_m:.4f} kg/s, ṁ tobera = {mdot_out:.4f} kg/s "
        f"(diferencia {abs(mdot_in_m - mdot_out) / mdot_out * 100:.2f} %)",
        f"  Pc (cara del inyector) = {pc / PSI:.1f} psi; variación en los últimos 0.5 ms: {var_pc * 100:.2f} %",
        f"  presión total de productos antes de la tobera = {p0p / PSI:.1f} psi "
        f"(pérdida por combustión a baja velocidad: {(1 - p0p / pc) * 100:.1f} %)",
        f"  ṁ ideal 1D (p0 A_t / c*, c* = {cstar_ideal:.0f} m/s) = {mdot_ideal:.4f} kg/s  -> Cd 2D = {mdot_out / mdot_ideal:.4f}",
        f"  empuje = {F:.1f} N, Isp (2000 ft) = {F / (mdot_out * G0):.1f} s, p media en la salida = {pe / PSI:.2f} psi",
        f"  reactivos sin quemar en la salida: {Y_salida * 100:.2f} % de la masa",
        f"  T máx = {Tf.max():.0f} K (equilibrio: {Tc:.0f} K), Mach en la salida (eje) = {Mf[-1, 0]:.2f}",
        "HalfCatSim, mismo motor (con η_c* = 0.6):",
        f"  Pc = {halfcat['Pc_psi']:.1f} psi con ṁ = {halfcat['mdot_kg_s']:.3f} kg/s, O/F = {halfcat['OF']:.2f}",
    ]
    return lineas, dict(p0p=p0p, Cd=mdot_out / mdot_ideal, mdot=mdot_out, F=F, pc=pc)


def guardar_pared(D):
    B, gas = D["bloques"][0], D["gas"]
    Wf = B["W"][-1]
    Tf, Mf = derivados(Wf, gas)
    vel = np.hypot(Wf[1, :, -1], Wf[2, :, -1])
    pared = dict(z_mm=B["zc"][:, -1], r_mm=B["rc"][:, -1], p_Pa=Wf[3, :, -1], T_K=Tf[:, -1],
                 rho_kg_m3=Wf[0, :, -1], vel_m_s=vel, Mach=Mf[:, -1], G_kg_m2s=Wf[0, :, -1] * vel,
                 Y_reactivos=Wf[4, :, -1])
    csv = os.path.join(RAIZ, "results", "cfd_pared.csv")
    np.savetxt(csv, np.column_stack(list(pared.values())), delimiter=",", fmt="%.6g",
               header=",".join(pared.keys()), comments="")
    return csv


# ------------------------------------------------------------------ chorro: diamantes de choque
def analizar_chorro(D, res):
    """Separación de los diamantes de choque frente a la teoría lineal de Prandtl-Pack.

    De dónde sale: lejos de la tobera el chorro es casi uniforme a M_j, con pequeñas perturbaciones.
    Linealizando las ecuaciones de Euler para un flujo supersónico axisimétrico, el potencial de
    perturbación cumple la ecuación de ondas  (M_j² - 1) φ_xx = φ_rr + φ_r / r.
    En el borde del chorro (r_j) la presión es la del ambiente, así que la perturbación de presión es
    cero ahí. Separando variables, φ ∝ J0(k r) cos(λ x), con λ = k / sqrt(M_j² - 1), y la condición en
    el borde exige J0(k r_j) = 0  ->  k r_j = 2.405 (primer cero de la función de Bessel J0).
    El periodo en x es la longitud de una celda de choque:
        L = 2π/λ = 2π r_j sqrt(M_j² - 1) / 2.405 = 1.306 D_j sqrt(M_j² - 1)
    M_j es el Mach del chorro "totalmente expandido" (isentrópico de p0 hasta p_amb):
        M_j² = 2/(γ-1) [ (p0/p_amb)^((γ-1)/γ) - 1 ]
    y D_j sale de conservar la masa: el área sónica efectiva es Cd·A_t, así que A_j = Cd·A_t·(A/A*)(M_j).
    """
    gas = D["gas"]
    g = gas["gamma_p"]
    p_amb = D["halfcat"]["p_amb_psi"] * PSI
    p0 = res["p0p"]
    Mj = np.sqrt(2 / (g - 1) * ((p0 / p_amb) ** ((g - 1) / g) - 1))
    ar = (1 / Mj) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * Mj**2)) ** ((g + 1) / (2 * (g - 1)))
    Dj = 2 * np.sqrt(res["Cd"] * D["A_t"] * ar / np.pi)
    L_teo = 1.306 * Dj * np.sqrt(Mj**2 - 1) * 1e3
    # en la simulación: discos de Mach = saltos bruscos de supersónico a subsónico sobre el eje
    ext = D["bloques"][1]
    z = ext["zc"][:, 0]

    def discos(k):
        _, M = derivados(ext["W"][k], gas)
        m = M[:, 0]
        cand = [z[i] for i in range(1, len(m) - 3) if m[i] > 1.5 and m[i + 3] < 1.0 and m[i - 1] <= m[i]]
        unicos = []
        for zz in cand:                      # un mismo disco puede marcar 2 celdas vecinas
            if not unicos or abs(zz - unicos[-1]) > 5.0:
                unicos.append(zz)
        return np.array(unicos)

    dt_g = D["t"][1] - D["t"][0]
    paso = int(round(0.5e-3 / dt_g))
    hist = [(D["t"][k], discos(k)) for k in (-1 - 2 * paso, -1 - paso, -1) if -k <= len(D["t"])]
    zp = hist[-1][1]
    W = ext["W"][-1]
    _, M_e = derivados(W, gas)
    z_sal = D["bloques"][0]["zn"][-1, 0]
    lineas = [
        "Chorro (Prandtl-Pack, teoría lineal):",
        f"  M_j totalmente expandido = {Mj:.2f}, D_j = {Dj * 1e3:.1f} mm -> celda de choque L = {L_teo:.0f} mm",
        "  discos de Mach en el eje (z, mm) en los últimos instantes:",
    ] + [f"    t = {tk * 1e3:.2f} ms: {', '.join(f'{v:.0f}' for v in zk) or '—'}" for tk, zk in hist] + [
        f"  salida -> 1er disco = {z_sal - zp[0]:.0f} mm; entre discos = "
        f"{', '.join(f'{v:.0f}' for v in -np.diff(zp)) or '—'} mm" if len(zp) else "  sin discos de Mach",
        f"  Mach máximo en el eje (fuera) = {M_e[:, 0].max():.2f}",
    ]
    return lineas, dict(Mj=Mj, Dj=Dj, L_teo=L_teo, zp=zp)


# ------------------------------------------------------------------ dibujo
def silueta(ax, D):
    """Sección de acero del motor (contorno del modelo térmico), arriba y abajo del eje."""
    pts = np.array([(z, r) for z, r, _ in E.MOTORES[D["geometria"]]["contorno_acero"]])
    for s in (1, -1):
        ax.add_patch(Polygon(np.column_stack([pts[:, 0], s * pts[:, 1]]), closed=True,
                             fc="#8a8f96", ec="k", lw=0.6, zorder=5))


def mapas(ax, D, k, fig, cm_a="turbo", cm_b="inferno", lim_a=(0, 3.2), lim_b=None, barras=True):
    """Mach arriba y T abajo en todos los bloques, en el instante k. Devuelve las mallas para animar."""
    gas = D["gas"]
    lim_b = lim_b or (250, gas["Tc"])
    mallas = []
    for B in D["bloques"]:
        T, M = derivados(B["W"][k], gas)
        pa = ax.pcolormesh(B["zn"], B["rn"], M, cmap=cm_a, vmin=lim_a[0], vmax=lim_a[1], shading="flat")
        pb = ax.pcolormesh(B["zn"], -B["rn"], T, cmap=cm_b, vmin=lim_b[0], vmax=lim_b[1], shading="flat")
        mallas.append((pa, pb))
    ax.axhline(0, color="w", lw=0.4, ls="--", zorder=4)
    ax.set_aspect("equal")
    zmin = min(B["zn"].min() for B in D["bloques"]); zmax = max(B["zn"].max() for B in D["bloques"])
    rmax = max(B["rn"].max() for B in D["bloques"])
    if len(D["bloques"]) > 1:
        ax.set_xlim(VISTA["z"][0], max(VISTA["z"][1], zmin))
        ax.set_ylim(-min(VISTA["r"], rmax), min(VISTA["r"], rmax))
    else:
        ax.set_xlim(zmax + 1, zmin)
        ax.set_ylim(-rmax, rmax)
    ax.set_facecolor("#20232a")
    ax.set(xlabel="z [mm]   (inyector →  ← salida)", ylabel="r [mm]")
    if barras:
        fig.colorbar(mallas[0][0], ax=ax, label="Mach (arriba)", shrink=0.85, pad=0.01)
        fig.colorbar(mallas[0][1], ax=ax, label="T [K] (abajo)", shrink=0.85, pad=0.01)
    return mallas


def actualizar(mallas, D, k):
    for (pa, pb), B in zip(mallas, D["bloques"]):
        T, M = derivados(B["W"][k], D["gas"])
        pa.set_array(M.ravel()); pb.set_array(T.ravel())


def contorno_sonico(ax, D, k):
    """Línea M = 1 (solo mitad superior)."""
    arts = []
    for B in D["bloques"]:
        _, M = derivados(B["W"][k], D["gas"])
        cs = ax.contour(B["zc"], B["rc"], M, levels=[1.0], colors="w", linewidths=0.8, zorder=3)
        arts.append(cs)
    return arts


def figura_interior(D, lineas, res):
    gas, diag, t = D["gas"], D["diag"], D["t"]
    B = D["bloques"][0]
    Wf = B["W"][-1]; Tf, Mf = derivados(Wf, gas)
    zc = B["zc"][:, 0]
    g = gas["gamma_p"]
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.9])
    ax1 = fig.add_subplot(gs[0, :]); ax2 = fig.add_subplot(gs[1, :])
    ax3 = fig.add_subplot(gs[2, 0]); ax4 = fig.add_subplot(gs[2, 1])
    fig.suptitle(f"Flujo reactivo E85/N₂O, O/F = {gas['of']:.1f}, p0 = {gas['pc'] / PSI:.1f} psi (HalfCatSim) — "
                 f"t = {t[-1] * 1e3:.1f} ms (régimen), sin transferencia de calor", fontsize=13)
    mapas(ax1, D, -1, fig, cm_a="viridis", lim_a=(0, Mf.max()))
    contorno_sonico(ax1, D, -1)
    ax1.set_title("Mach (arriba, línea blanca: M = 1) y temperatura (abajo)")
    pa = ax2.pcolormesh(B["zn"], B["rn"], Wf[3] / PSI, cmap="plasma", vmin=0, vmax=diag[-1, 4] / PSI * 1.02)
    pb = ax2.pcolormesh(B["zn"], -B["rn"], Wf[4], cmap="Greens", vmin=0, vmax=1)
    ax2.set_aspect("equal"); ax2.set_xlim(B["zn"].max() + 1, B["zn"].min() - 1)
    ax2.set(xlabel="z [mm]   (inyector →  ← salida)", ylabel="r [mm]")
    fig.colorbar(pa, ax=ax2, label="p [psi] (arriba)", shrink=0.8, pad=0.01)
    fig.colorbar(pb, ax=ax2, label="reactivos sin quemar Y (abajo)", shrink=0.8, pad=0.01)
    ax2.set_title("Presión (arriba) y zona de combustión (abajo)")
    # pared y eje frente a la tobera ideal 1D: A/A* = (1/M) [(2/(γ+1))(1+(γ-1)/2 M²)]^((γ+1)/(2(γ-1)))
    r_w = 0.5 * (B["rn"][1:, -1] + B["rn"][:-1, -1])       # radio de la pared en el centro de cada columna
    Ar = (r_w / D["R_t"]) ** 2
    Ms = np.linspace(0.02, 3.5, 4000)
    f = (1 / Ms) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * Ms**2)) ** ((g + 1) / (2 * (g - 1)))
    sub, sup = Ms <= 1, Ms >= 1
    M1 = np.where(zc > D["z_garganta"], np.interp(Ar, f[sub][::-1], Ms[sub][::-1]), np.interp(Ar, f[sup], Ms[sup]))
    p1 = res["p0p"] * (1 + 0.5 * (g - 1) * M1**2) ** (-g / (g - 1))
    ax3.plot(zc, Wf[3, :, -1] / PSI, label="pared (CFD)")
    ax3.plot(zc, Wf[3, :, 0] / PSI, label="eje (CFD)")
    ax3.plot(zc, p1 / PSI, "k--", lw=1, label="tobera ideal 1D")
    ax3b = ax3.twinx()
    ax3b.plot(zc, Mf[:, -1], "C0:", lw=1); ax3b.plot(zc, Mf[:, 0], "C1:", lw=1); ax3b.plot(zc, M1, "k:", lw=1)
    ax3b.set_ylabel("Mach (punteado)")
    ax3.set(xlabel="z [mm]", ylabel="p [psi] (continuo)", title="Presión y Mach a lo largo del motor")
    ax3.set_xlim(zc.max(), zc.min()); ax3.legend(fontsize=8, loc="center left")
    historia(ax4, diag)
    fig.text(0.01, 0.005, "  |  ".join(l.strip() for l in lineas[1:4] + lineas[5:6]), fontsize=8, family="monospace")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    return fig


def historia(ax4, diag):
    ax4.plot(diag[:, 0] * 1e3, diag[:, 1], label="ṁ entrada")
    ax4.plot(diag[:, 0] * 1e3, diag[:, 2], label="ṁ tobera")
    ax4.set(xlabel="t [ms]", ylabel="ṁ [kg/s]", title="Caudal, Pc y empuje", ylim=(0, 1.5))
    ax4b = ax4.twinx()
    ax4b.plot(diag[:, 0] * 1e3, diag[:, 4] / PSI, "C3", label="Pc [psi]")
    ax4b.plot(diag[:, 0] * 1e3, diag[:, 3] / 4.4482216, "C2", label="empuje [lbf]")
    ax4b.set_ylabel("Pc [psi], empuje [lbf]")
    h1, l1 = ax4.get_legend_handles_labels(); h2, l2 = ax4b.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")


def figura_chorro(D, lineas, ch):
    gas, t = D["gas"], D["t"]
    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.25, 0.8])
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))
    fig.suptitle(f"Motor + chorro, E85/N₂O O/F = {gas['of']:.1f}, Pc = {gas['pc'] / PSI:.1f} psi, aire a "
                 f"{D['halfcat']['p_amb_psi']:.2f} psi — t = {t[-1] * 1e3:.2f} ms después de abrir la salida",
                 fontsize=13)
    mapas(ax1, D, -1, fig)
    contorno_sonico(ax1, D, -1)
    silueta(ax1, D)
    ax1.set_title("Mach (arriba, línea blanca: M = 1) y temperatura (abajo)")
    # presión (arriba) y fracción de aire (abajo)
    for B in D["bloques"]:
        W = B["W"][-1]
        pa = ax2.pcolormesh(B["zn"], B["rn"], W[3] / PSI, cmap="plasma", vmin=0, vmax=40, shading="flat")
        pb = ax2.pcolormesh(B["zn"], -B["rn"], W[5], cmap="Blues", vmin=0, vmax=1, shading="flat")
    silueta(ax2, D)
    ax2.set_aspect("equal"); ax2.set_xlim(*ax1.get_xlim()); ax2.set_ylim(*ax1.get_ylim())
    ax2.set(xlabel="z [mm]", ylabel="r [mm]", title="Presión (arriba, escala cortada en 40 psi) y fracción de aire (abajo)")
    fig.colorbar(pa, ax=ax2, label="p [psi] (arriba)", shrink=0.85, pad=0.01)
    fig.colorbar(pb, ax=ax2, label="fracción de aire (abajo)", shrink=0.85, pad=0.01)
    # eje: Mach y presión desde el inyector hasta el final
    zz = np.concatenate([B["zc"][:, 0] for B in D["bloques"]])
    MM = np.concatenate([derivados(B["W"][-1], gas)[1][:, 0] for B in D["bloques"]])
    pp = np.concatenate([B["W"][-1][3, :, 0] for B in D["bloques"]])
    ax3.plot(zz, MM, "C0", label="Mach en el eje")
    ax3.axhline(ch["Mj"], color="C0", ls=":", lw=1, label=f"M_j totalmente expandido = {ch['Mj']:.2f}")
    ax3b = ax3.twinx()
    ax3b.plot(zz, pp / PSI, "C3", lw=1, label="p en el eje [psi]")
    ax3b.axhline(D["halfcat"]["p_amb_psi"], color="C3", ls=":", lw=1, label="p ambiente")
    ax3b.set_ylim(0, 60); ax3b.set_ylabel("p [psi]")
    for z0 in ch["zp"]:
        ax3.axvline(z0, color="gray", lw=0.5)
    ax3.set(xlabel="z [mm]", ylabel="Mach", xlim=ax1.get_xlim(),
            title=f"Sobre el eje: celdas de choque (líneas grises: discos de Mach). "
                  f"Prandtl-Pack: L = {ch['L_teo']:.0f} mm")
    h1, l1 = ax3.get_legend_handles_labels(); h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def video(D, mp4, chorro):
    gas, t, diag = D["gas"], D["t"], D["diag"]
    fig, ax = plt.subplots(figsize=(16, 6.8) if chorro else (15, 6.4))
    mallas = mapas(ax, D, 0, fig, lim_a=(0, 3.2))
    if chorro:
        silueta(ax, D)
    fig.suptitle(f"E85/N₂O, O/F = {gas['of']:g} — arriba: Mach (línea blanca: M = 1) · abajo: temperatura [K]", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    sonicas = []
    esc = FFMpegWriter(fps=20, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    with esc.saving(fig, mp4, dpi=120):
        for k in range(len(t)):
            actualizar(mallas, D, k)
            for cs in sonicas:
                cs.remove()
            sonicas = contorno_sonico(ax, D, k)
            ax.set_title(f"t = {t[k] * 1e3:5.2f} ms    Pc = {diag[k, 4] / PSI:5.1f} psi    "
                         f"ṁ = {diag[k, 2]:.3f} kg/s    empuje = {diag[k, 3]:6.0f} N",
                         family="monospace", fontsize=12)
            esc.grab_frame()
        for _ in range(40):
            esc.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    por_defecto = os.path.join(RAIZ, "results", "cfd_pluma.npz")
    if not os.path.exists(por_defecto):
        por_defecto = os.path.join(RAIZ, "results", "cfd_combustion.npz")
    D = cargar(args[0] if args else por_defecto)
    chorro = len(D["bloques"]) > 1
    lineas, res = verificar_interior(D)
    if chorro:
        lch, ch = analizar_chorro(D, res)
        lineas += lch
    print("\n".join(lineas))
    print(guardar_pared(D))
    nombre = os.path.splitext(os.path.basename(args[0]))[0] if args else "cfd_pluma" if chorro else "cfd_combustion"
    fig = figura_chorro(D, lineas, ch) if chorro else figura_interior(D, lineas, res)
    png = rutas.fig(nombre + ".png")
    fig.savefig(png, dpi=110)
    print(png)
    if "--video" in sys.argv:
        mp4 = rutas.video2d("video_" + nombre + ".mp4")
        video(D, mp4, chorro)
        print(mp4)
