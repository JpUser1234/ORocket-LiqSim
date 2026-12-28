"""Gráficas de los resultados 2D guardados en resultados/camara_tobera_2d_caso{A,B}.npz.
Genera: mapa de temperatura a t = 7.5 s (sección espejada respecto al eje, como un corte
del motor) e historia temporal de puntos clave de la pared externa y del lado gas."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rutas import fig as ruta_fig, res  # noqa: E402
import entradas as E  # noqa: E402

MM = 1e-3
T_FUSION = E.MATERIAL["T_solidus"]
T_GAS, PC_B = E.TERMICO["T_gas_supuesta"], E.TERMICO["Pc_casoB_psi"]
PUNTOS = E.PUNTOS_PARED      # nombre -> (z, r) mm


def cargar(caso):
    d = np.load(res(f"camara_tobera_2d_caso{caso}.npz"))
    return d["points"] / MM, d["triangles"], d["tiempos"], d["T"]


fig, axs = plt.subplots(2, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1.5, 1]})
for fila, (caso, titulo) in enumerate((("A", f"Caso A: pared interna fija a {T_GAS:.0f} K (cota superior)"),
                                        ("B", f"Caso B: gas {T_GAS:.0f} K + Bartz, Pc = {PC_B:.0f} psi"))):
    p, tri, t, T = cargar(caso)
    # espejo respecto al eje para ver la sección completa
    P = np.hstack([p, p * [[1], [-1]]])
    TR = np.hstack([tri, tri + p.shape[1]])
    TT = np.concatenate([T[-1], T[-1]])
    ax = axs[fila, 0]
    tc = ax.tripcolor(mtri.Triangulation(P[0], P[1], TR.T), TT, shading="gouraud",
                      cmap="inferno", vmin=300, vmax=T_GAS)
    cs = ax.tricontour(mtri.Triangulation(P[0], P[1], TR.T), TT, levels=[T_FUSION], colors="cyan",
                       linewidths=1.0)
    ax.axhline(0, color="w", lw=0.5, ls="--")
    ax.set_aspect("equal")
    ax.set(xlabel="z [mm]  (← salida · inyector →)", ylabel="r [mm]", title=f"{titulo}, t = {t[-1]:.1f} s")
    fig.colorbar(tc, ax=ax, label="T [K]", shrink=0.8)

    ax = axs[fila, 1]
    for nombre, (zz, rr) in PUNTOS.items():
        i = np.argmin((p[0] - zz) ** 2 + (p[1] - rr) ** 2)
        ax.plot(t, T[:, i], label=f"{nombre} ({p[0, i]:.0f}, {p[1, i]:.1f})")
    ax.axhline(T_FUSION, color="k", ls=":", lw=0.8)
    ax.text(0.1, T_FUSION + 25, f"fusión 304 ~{T_FUSION:.0f} K", fontsize=8)
    ax.set(xlabel="t [s]", ylabel="T [K]", title="Historia temporal (z, r en mm)", ylim=(250, 2300))
    ax.legend(fontsize=7)

fig.tight_layout()
fig.savefig(ruta_fig("camara_tobera_2d.png"), dpi=130)
print(ruta_fig("camara_tobera_2d.png"))
