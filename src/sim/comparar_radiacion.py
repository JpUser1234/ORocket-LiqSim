"""Figura: cuánto cambia la radiación del gas (Leckner) el calentamiento de la pared.

Compara dos corridas del caso C sobre el mismo CFD (por defecto el de Tc = 2200 K):
  camara_tobera_2d_caso<base>_ninguna.npz   y   camara_tobera_2d_caso<base>_leckner.npz
y, como referencia, el caso C2d (O/F 2, Tc 1677 K, sin radiación) si existe.

Uso:  python src/sim/comparar_radiacion.py [_tc2200]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from rutas import fig as ruta_fig, res  # noqa: E402
import entradas as E  # noqa: E402
import camara_tobera_2d as m2d  # noqa: E402

AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"     # paleta categórica validada (slots 1–3)
TXT, TXT2, GRIS = "#191919", "#666666", "#bdbdbd"


def tmax_gas(d, gas_nodes):
    return d["tiempos"], d["T"][:, gas_nodes].max(axis=1)


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "_tc2200"
    d0 = np.load(res(f"camara_tobera_2d_caso{base}_ninguna.npz"))
    d1 = np.load(res(f"camara_tobera_2d_caso{base}_leckner.npz"))
    mesh = m2d.malla_acero()
    gas_nodes = np.unique(mesh.facets[:, mesh.boundaries["gas"]])
    zg = mesh.p[0, gas_nodes] / m2d.MM
    orden = np.argsort(zg)

    z = d1["hq_z"]
    o = np.argsort(z)
    z, qc, qr = z[o], d1["qconv_final"][o] / 1e6, d1["qrad_final"][o] / 1e6
    b0, b1 = json.loads(str(d0["balance"])), json.loads(str(d1["balance"]))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.2), constrained_layout=True)
    info = str(d1["info"])
    fig.suptitle("Radiación del gas a la pared · caso C con " + info[info.find("(") + 1:info.find(")")].replace("cfd_", "CFD ")
                 + " · acero AISI 304", fontsize=12, color=TXT, x=0.01, ha="left")

    def zonas(a):
        for x0, x1, nom in ((E.MOTOR["z_garganta_fin"], E.MOTOR["z_garganta_ini"], "garganta"),):
            a.axvspan(x0, x1, color="#efefef", zorder=0)
            a.text(0.5 * (x0 + x1), a.get_ylim()[1] * 0.97, nom, ha="center", va="top", fontsize=8, color=TXT2)
        a.set_xlabel("z [mm]   (← salida · inyector →)")
        a.grid(axis="y", color="#eeeeee", lw=0.8)

    # (a) flujos al final del encendido
    a = ax[0, 0]
    a.plot(z, qc, color=AZUL, lw=2)
    a.plot(z, qr, color=NARANJA, lw=2)
    a.set_ylim(0, qc.max() * 1.12)
    zonas(a)
    i = np.argmin(np.abs(z - 70))
    a.annotate("convección (Bartz)", (z[i], qc[i]), xytext=(4, 8), textcoords="offset points", color=TXT, fontsize=9)
    a.annotate("radiación H₂O + CO₂ (Leckner)", (z[i], qr[i]), xytext=(4, 8), textcoords="offset points", color=TXT, fontsize=9)
    a.set_ylabel("flujo de calor a la pared [MW/m²]")
    a.set_title(f"(a) Flujos a t = {d1['tiempos'][-1]:.1f} s", loc="left", fontsize=10, color=TXT)

    # (b) fracción radiativa
    a = ax[0, 1]
    fr = 100 * qr / np.maximum(qc + qr, 1e-9)
    a.plot(z, fr, color=NARANJA, lw=2)
    a.set_ylim(0, max(fr.max() * 1.15, 1))
    zonas(a)
    tot = 100 * b1["Q_rad"] / b1["Q_gas"]
    a.set_ylabel("q_rad / (q_conv + q_rad) [%]")
    a.set_title(f"(b) Peso de la radiación · en todo el encendido: {tot:.1f} % del calor que entra", loc="left",
                fontsize=10, color=TXT)

    # (c) T máxima del lado gas
    a = ax[1, 0]
    t0, T0 = tmax_gas(d0, gas_nodes)
    t1, T1 = tmax_gas(d1, gas_nodes)
    series = [(t0, T0, AZUL, "sin radiación"), (t1, T1, NARANJA, "con radiación (Leckner)")]
    if os.path.exists(res("camara_tobera_2d_casoC2d.npz")):
        dr = np.load(res("camara_tobera_2d_casoC2d.npz"))
        tr, Tr = tmax_gas(dr, gas_nodes)
        series.append((tr, Tr, AQUA, "O/F 2 · Tc 1677 K, sin radiación"))
    for t, T, c, nom in series:
        a.plot(t, T, color=c, lw=2, label=nom)
    for Tl, nom in ((E.MATERIAL["T_resistencia"], "1273 K: el 304 conserva poca resistencia"),
                    (E.MATERIAL["T_solidus"], f"{E.MATERIAL['T_solidus']:.0f} K: solidus")):
        a.axhline(Tl, color=GRIS, lw=1, ls="--", zorder=0)
        a.text(0.1, Tl + 12, nom, fontsize=8, color=TXT2)
    a.set_ylim(250, 1780)
    a.set_xlabel("tiempo de encendido [s]")
    a.set_ylabel("T máxima del lado gas [K]")
    a.legend(frameon=False, loc="lower right", fontsize=9)
    a.grid(axis="y", color="#eeeeee", lw=0.8)
    a.set_title("(c) Punto más caliente (borde de la garganta)", loc="left", fontsize=10, color=TXT)

    # (d) cuánto calienta de más la radiación, a lo largo de la pared
    a = ax[1, 1]
    dT = d1["T"][-1][gas_nodes] - d0["T"][-1][gas_nodes]
    a.plot(zg[orden], dT[orden], color=NARANJA, lw=2)
    a.set_ylim(0, max(dT.max() * 1.15, 1))
    zonas(a)
    a.set_ylabel("T con radiación − T sin radiación [K]")
    a.set_title(f"(d) Diferencia de T en la cara interior a t = {d1['tiempos'][-1]:.1f} s", loc="left",
                fontsize=10, color=TXT)

    out = ruta_fig(f"termico{base}_radiacion.png")
    fig.savefig(out, dpi=130, facecolor="white")
    print("Guardado", out)
    k0 = np.argmax(T0 >= 1273) if (T0 >= 1273).any() else -1
    k1 = np.argmax(T1 >= 1273) if (T1 >= 1273).any() else -1
    print(f"  calor total: sin rad {2 * np.pi * b0['Q_gas'] / 1e3:.1f} kJ, con rad {2 * np.pi * b1['Q_gas'] / 1e3:.1f} kJ "
          f"(radiación {2 * np.pi * b1['Q_rad'] / 1e3:.1f} kJ = {tot:.1f} %)")
    print(f"  T máx final: {T0[-1]:.0f} → {T1[-1]:.0f} K; llega a 1273 K en {t0[k0]:.2f} s → {t1[k1]:.2f} s")
    print(f"  ΔT máx en la cara interior: {dT.max():.1f} K en z = {zg[np.argmax(dT)]:.1f} mm; "
          f"q_rad máx {qr.max():.3f} MW/m² en z = {z[np.argmax(qr)]:.1f} mm; fracción máx {fr.max():.1f} %")


if __name__ == "__main__":
    main()
