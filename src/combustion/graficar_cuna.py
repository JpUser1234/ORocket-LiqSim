"""Verificación y figura de la corrida 3D en cuña (cfd_cuna.py) frente al 2D axisimétrico (cfd_pluma.npz),
y figura del calentamiento de la pared (caso C frente al caso B).

Salidas: docs/images/study/cfd_cuna.png y docs/images/study/termico_casoC.png. También imprime las métricas.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SRC)
RES = os.path.join(RAIZ, "results")
sys.path[:0] = [SRC, os.path.join(SRC, "sim")]
import entradas as E  # noqa: E402
import rutas  # noqa: E402
CUNA = os.path.join(RES, "cfd_cuna")
PSI = 6894.757293168


def mach(W, gas, nv):
    if nv == 7:
        rho, u, v, w, p, Yr, Ya = W
        V2 = u * u + v * v + w * w
    else:
        rho, u, v, p, Yr, Ya = W
        V2 = u * u + v * v
    Yp = 1 - Yr - Ya
    cp = Yr * gas["cp_r"] + Ya * gas["cp_a"] + Yp * gas["cp_p"]
    R = Yr * gas["R_r"] + Ya * gas["R_a"] + Yp * gas["R_p"]
    g = cp / (cp - R)
    return np.sqrt(V2 / (g * p / rho)), p / (rho * R)


def discos(x, M):
    """Discos de Mach en el eje: M > 1.5 seguido de M < 1 en 3 celdas; agrupados a menos de 5 mm."""
    pos = [x[i] for i in range(len(M) - 3) if M[i] > 1.5 and (M[i + 1:i + 4] < 1).any()]
    out = []
    for p in pos:
        if not out or p - out[-1] > 5:
            out.append(p)
    return np.array(out)


def main():
    mal = np.load(os.path.join(CUNA, "malla.npz"))
    meta = json.loads(str(mal["meta"]))
    gas = meta["gas"]
    inst = sorted(glob.glob(os.path.join(CUNA, "inst_*.npz")))
    ult = np.load(inst[-1])
    t3 = float(ult["t"]) * 1e3
    d2 = np.load(os.path.join(RES, "cfd_pluma.npz"))
    xcE, rcE = mal["xc_E"], mal["rc_E"]
    nx, nr = xcE.shape
    xe = xcE[0, 0] - 0.5 * (xcE[1, 0] - xcE[0, 0])         # plano de salida
    M3, T3 = mach(ult["W_E"].astype(float), gas, 7)          # (nx, nr, nt)
    M2, T2 = mach(d2["W_E"][-1][:, :nx, :nr].astype(float), gas, 6)
    diag = np.loadtxt(os.path.join(CUNA, "diag.txt"))

    # --- métricas
    print(f"Corrida 3D: {len(inst)} instantes, t = 0–{t3:.3f} ms (desde el 2D a {meta['t_2d_ms']:.2f} ms)")
    fin = diag[diag[:, 0] >= diag[-1, 0] - 0.3]
    print(f"Interior (últimos 0.3 ms): ṁ = {fin[:, 2].mean():.4f} kg/s (±{fin[:, 2].std():.1e}), "
          f"F = {fin[:, 3].mean():.1f} N, Pc = {fin[:, 4].mean() / PSI:.1f} psi; ṁ_in medio = {fin[:, 1].mean():.4f}")
    print(f"Campo lejano (r > 150 mm): Mach máx en toda la corrida = {diag[:, 5].max():.2f}")
    print(f"|w| máx: inicio {diag[0, 6]:.1f}, mínimo {diag[:, 6].min():.1f}, final {diag[-1, 6]:.1f} m/s")
    # Mach en el eje promediado en los últimos 0.5 ms (el chorro oscila: un solo instante engaña)
    t_i = np.array([float(np.load(f)["t"]) for f in inst]) * 1e3
    sel3 = [f for f, t in zip(inst, t_i) if t >= t3 - 0.5 - 1e-9]
    eje3 = np.mean([mach(np.load(f)["W_E"][:, :, 0, :].astype(float), gas, 7)[0].mean(axis=1) for f in sel3], axis=0)
    sel2 = d2["tiempos"] >= d2["tiempos"][-1] - 0.5e-3 - 1e-12
    eje2 = np.mean([mach(W[:, :nx, 0].astype(float), gas, 6)[0] for W in d2["W_E"][sel2]], axis=0)
    d3i = [discos(xcE[:, 0] - xe, mach(np.load(f)["W_E"][:, :, 0, :].astype(float), gas, 7)[0].mean(axis=1))
           for f in sel3]
    d2i = [discos(xcE[:, 0] - xe, mach(W[:, :nx, 0].astype(float), gas, 6)[0]) for W in d2["W_E"][sel2]]
    for nom, dd in (("3D", d3i), ("2D", d2i)):
        primeros = [d[0] for d in dd if len(d)]
        segundos = [d[1] for d in dd if len(d) > 1]
        print(f"  {nom}: 1er disco de Mach {min(primeros):.0f}–{max(primeros):.0f} mm tras la salida, "
              f"2º {min(segundos):.0f}–{max(segundos):.0f} mm  ({len(dd)} instantes)")
    xx = xcE[:, 0] - xe
    print(f"Discos de Mach (mm tras la salida): 3D {np.round(discos(xx, eje3)).astype(int).tolist()}, "
          f"2D {np.round(discos(xx, eje2)).astype(int).tolist()}")
    # 3D-idad: fluctuación azimutal del Mach (desviación típica en θ)
    sig = M3.std(axis=2)
    print(f"Fluctuación azimutal de Mach: máx {sig.max():.2f}; media en la capa de mezcla "
          f"{sig[(M3.mean(2) > 0.3) & (M3.mean(2) < 2.5)].mean():.3f}")

    # --- figura del flujo
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 0.55, 1], hspace=0.42, wspace=0.18)
    ax1 = fig.add_subplot(gs[0, :])
    lim = 60.0
    m = rcE[0] <= lim
    X, R = xx[:, None] * np.ones((1, m.sum())), rcE[:, m]
    c = ax1.pcolormesh(X, R, M3[:, m, 0], cmap="turbo", vmin=0, vmax=4, shading="auto")
    ax1.pcolormesh(X, -R, M2[:, m], cmap="turbo", vmin=0, vmax=4, shading="auto")
    ax1.axhline(0, color="w", lw=0.6)
    ax1.text(5, 50, f"3D (cuña, plano θ = 0), t = {t3:.2f} ms", color="w", fontsize=11)
    ax1.text(5, -55, f"2D axisimétrico (cfd_pluma, {d2['tiempos'][-1] * 1e3:.3g} ms)", color="w", fontsize=11)
    ax1.set_aspect("equal"); ax1.set_xlabel("distancia tras la salida de la tobera [mm]"); ax1.set_ylabel("r [mm]")
    fig.colorbar(c, ax=ax1, label="Mach", pad=0.01)
    ax1.set_title("Mach del chorro: 3D arriba, 2D abajo")

    ax2 = fig.add_subplot(gs[1, :])
    c2 = ax2.pcolormesh(X, R, sig[:, m], cmap="magma", vmin=0, vmax=max(0.05, np.percentile(sig, 99.5)),
                        shading="auto")
    ax2.set_aspect("equal"); ax2.set_xlabel("distancia tras la salida [mm]"); ax2.set_ylabel("r [mm]")
    fig.colorbar(c2, ax=ax2, label="desv. típica de Mach en θ", pad=0.01)
    ax2.set_title("Cuánto se aparta el chorro de la simetría axial (0 = axisimétrico)")

    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(xx, eje2, "k-", lw=1.2, label="2D, media de los últimos 0.5 ms")
    ax3.plot(xx, eje3, "r-", lw=1.2, label="3D, media en θ y en los últimos 0.5 ms")
    ax3.set_xlabel("distancia tras la salida [mm]"); ax3.set_ylabel("Mach en el eje"); ax3.legend()
    ax3.grid(alpha=0.3); ax3.set_title("Mach en el eje (promedio temporal)")

    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(diag[:, 0], diag[:, 6], "r-", label="|w| máx [m/s] (velocidad azimutal)")
    ax4.set_yscale("log"); ax4.set_xlabel("t desde el arranque 3D [ms]"); ax4.grid(alpha=0.3)
    ax4b = ax4.twinx()
    ax4b.plot(diag[:, 0], diag[:, 2], "b-", label="ṁ tobera [kg/s]")
    ax4b.set_ylim(0.6, 0.66)
    ax4.legend(loc="upper left"); ax4b.legend(loc="lower right")
    ax4.set_title("Crecimiento de la parte 3D y caudal del motor")
    fig.savefig(rutas.fig("cfd_cuna.png"), dpi=110, bbox_inches="tight")
    print("figura:", rutas.fig("cfd_cuna.png"))

    # --- figura térmica
    B = np.load(os.path.join(RES, "camara_tobera_2d_casoB.npz"))
    fC = os.path.join(RES, "camara_tobera_2d_casoC.npz")
    C = np.load(fC if os.path.exists(fC) else os.path.join(RES, "camara_tobera_2d_casoC2d.npz"))
    C2 = np.load(os.path.join(RES, "camara_tobera_2d_casoC2d.npz"))
    from pared_camara_1d import h_bartz
    import camara_tobera_2d as m2d
    fig, axs = plt.subplots(2, 2, figsize=(15, 9.5))
    TE, T_SOL, MO = E.TERMICO, E.MATERIAL["T_solidus"], E.MOTOR
    z = np.linspace(MO["z_salida"], MO["z_inyector"], 602)[1:-1]
    hB = h_bartz(TE["Pc_casoB_psi"] * 6894.76, area_ratio=1.0) * ((m2d.R_T / m2d.r_gas(z)) ** 2) ** 0.9
    a = axs[0, 0]
    a.plot(z, hB, "k--", label=f"caso B: Bartz global (Pc = {TE['Pc_casoB_psi']:.0f} psi supuesta)")
    a.plot(C["pared_z"], C["pared_h0"], "r-", label="caso C: Bartz local con el gas simulado (σ = 1)")
    o = np.argsort(C["hq_z"])
    a.plot(C["hq_z"][o], C["hq_final"][o], "r:", lw=1, label="caso C con σ al final (pared caliente)")
    a.set_xlabel("z [mm] (0 = unión cámara-tobera; salida a la izquierda)"); a.set_ylabel("h [W/m²K]")
    a.invert_xaxis(); a.grid(alpha=0.3); a.legend(fontsize=9); a.set_title("Coeficiente convectivo del lado gas")
    a = axs[0, 1]
    a.axhline(TE["T_gas_supuesta"], color="k", ls="--", label=f"caso B: gas a {TE['T_gas_supuesta']:.0f} K")
    a.plot(C["pared_z"], C["pared_Taw"], "r-", label="caso C: T de pared adiabática (3D)")
    a.plot(C2["pared_z"], C2["pared_Taw"], "b:", label="caso C con datos 2D")
    a.set_xlabel("z [mm]"); a.set_ylabel("T [K]"); a.invert_xaxis(); a.grid(alpha=0.3); a.legend(fontsize=9)
    a.set_title("Temperatura del gas que calienta la pared")
    a = axs[1, 0]
    pts = B["points"] / 1e-3
    PP = E.PUNTOS_PARED
    esquina = (MO["z_garganta_ini"], MO["r_garganta"])       # entrada de la garganta: el punto más caliente
    for (nom, (zz, rr)), col in zip((("garganta, lado gas", esquina), ("cámara media, exterior", PP["cámara, exterior (z=55)"]),
                                     ("falda, ranura", PP["falda, fondo ranura"]), ("salida, exterior", PP["salida, exterior"])),
                                    ("C0", "C1", "C2", "C3")):
        i = np.argmin((pts[0] - zz) ** 2 + (pts[1] - rr) ** 2)
        a.plot(B["tiempos"], B["T"][:, i], "--", color=col)
        a.plot(C["tiempos"], C["T"][:, i], "-", color=col, label=nom)
    a.axhline(T_SOL, color="gray", lw=0.8); a.text(B["tiempos"][-1] - 0.1, T_SOL - 30, f"solidus del 304 ({T_SOL:.0f} K)", color="gray", fontsize=9, ha="right", va="top")
    a.set_xlabel("t [s]"); a.set_ylabel("T [K]"); a.grid(alpha=0.3)
    a.legend(fontsize=9, title="línea continua: C; discontinua: B", loc="center right"); a.set_title("Temperatura en puntos clave")
    a = axs[1, 1]
    tri = C["triangles"].T
    c = a.tripcolor(pts[0], pts[1], tri, C["T"][-1], cmap="inferno", vmin=300, vmax=1700, shading="gouraud")
    a.tripcolor(pts[0], -pts[1], tri, B["T"][-1], cmap="inferno", vmin=300, vmax=1700, shading="gouraud")
    a.set_aspect("equal"); a.invert_xaxis(); a.set_xlabel("z [mm]"); a.set_ylabel("r [mm]")
    a.text(-48, 35, "caso C", color="k", ha="right", va="center"); a.text(-48, -35, "caso B", color="k", ha="right", va="center")
    fig.colorbar(c, ax=a, label=f"T a {C['tiempos'][-1]:g} s [K]")
    a.set_title(f"Acero a {C['tiempos'][-1]:g} s: C arriba, B abajo")
    fig.tight_layout()
    fig.savefig(rutas.fig("termico_casoC.png"), dpi=110)
    print("figura:", rutas.fig("termico_casoC.png"))
    for nom, d in (("C", C), ("C2d", C2)):
        print(nom, json.loads(str(d["resumen"])), str(d["info"]))


if __name__ == "__main__":
    main()
