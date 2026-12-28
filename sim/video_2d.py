"""Video de la evolución de la temperatura en la pared de la cámara y la tobera (modelo 2D axisimétrico).

Lee resultados/camara_tobera_2d_caso{A,B}.npz (generados por camara_tobera_2d.py) y escribe
renders/2D/video_camara_tobera_caso{A,B}.mp4 con ffmpeg.

Cada cuadro muestra:
  - arriba: mapa de T en la sección del motor, espejada respecto al eje (como un corte),
    con la isoterma de fusión del 304 (~1670 K) en cian;
  - abajo: historia temporal de puntos clave, con un cursor en el instante actual.

Los datos están cada 0.05 s, así que a 20 fps el video dura lo mismo que el encendido (7.5 s),
más una pausa al final.

Uso:  python video_2d.py [A|B ...]     (por defecto: B, el caso realista)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rutas import res, video2d  # noqa: E402
import entradas as E  # noqa: E402

MM = 1e-3
T_FUSION = E.MATERIAL["T_solidus"]
T_GAS, PC_B = E.TERMICO["T_gas_supuesta"], E.TERMICO["Pc_casoB_psi"]
FPS = 20            # 1 / 0.05 s -> tiempo real
PAUSA_FINAL = 2.0   # s de video congelado en t = 7.5 s
PUNTOS = E.PUNTOS_PARED      # nombre -> (z, r) mm
TITULOS = {
    "A": f"Caso A: pared interna fija a {T_GAS:.0f} K (cota superior, no física)",
    "B": f"Caso B: gas a {T_GAS:.0f} K + convección (Bartz), Pc = {PC_B:.0f} psi",
    "_tc2200_leckner": "Caso C: gas del CFD 2D a Tc = 2200 K (O/F 2.6), Bartz + radiación H₂O/CO₂ (Leckner)",
    "_tc2200_ninguna": "Caso C: gas del CFD 2D a Tc = 2200 K (O/F 2.6), solo convección (Bartz)",
}


def hacer_video(caso):
    d = np.load(res(f"camara_tobera_2d_caso{caso}.npz"))
    p, tri, t, T = d["points"] / MM, d["triangles"], d["tiempos"], d["T"]

    # espejo respecto al eje r = 0 para ver la sección completa
    P = np.hstack([p, p * [[1], [-1]]])
    malla = mtri.Triangulation(P[0], P[1], np.hstack([tri, tri + p.shape[1]]).T)
    idx = {n: np.argmin((p[0] - z) ** 2 + (p[1] - r) ** 2) for n, (z, r) in PUNTOS.items()}

    fig, (ax_m, ax_c) = plt.subplots(2, 1, figsize=(13, 12), gridspec_kw={"height_ratios": [1.15, 1]})
    fig.suptitle(f"Mojave Sphinx, AISI 304 — {TITULOS.get(caso, caso)}", fontsize=13)

    # mapa: se dibuja una vez y en cada cuadro solo se cambian los valores
    TT0 = np.concatenate([T[0], T[0]])
    tc = ax_m.tripcolor(malla, TT0, shading="gouraud", cmap="inferno", vmin=300, vmax=T_GAS)
    ax_m.axhline(0, color="w", lw=0.5, ls="--")
    ax_m.set_aspect("equal")
    ax_m.set(xlabel="z [mm]   (← salida · inyector →)", ylabel="r [mm]")
    cb = fig.colorbar(tc, ax=ax_m, label="T [K]", shrink=0.9, pad=0.02)
    cb.ax.axhline(T_FUSION, color="cyan", lw=1.5)
    for nombre, i in idx.items():  # marcar los puntos monitoreados
        ax_m.plot(p[0, i], p[1, i], "o", ms=5, mfc="none", mew=1.2)
    contorno = []

    # curvas: completas en gris claro de fondo, la parte ya recorrida en color
    lineas = {}
    for k, (nombre, i) in enumerate(idx.items()):
        color = f"C{k}"
        ax_c.plot(t, T[:, i], color=color, alpha=0.15)
        (lineas[nombre],) = ax_c.plot([], [], color=color, lw=2,
                                      label=f"{nombre} ({p[0, i]:.0f}, {p[1, i]:.1f})")
    ax_c.axhline(T_FUSION, color="k", ls=":", lw=0.8)
    ax_c.text(0.1, T_FUSION + 25, f"fusión 304 ~{T_FUSION:.0f} K", fontsize=8)
    cursor = ax_c.axvline(0, color="k", lw=0.8)
    ax_c.set(xlabel="t [s]", ylabel="T [K]", title="Historia temporal (z, r en mm)",
             xlim=(0, t[-1]), ylim=(250, 2300))
    ax_c.legend(fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()

    def cuadro(n):
        TT = np.concatenate([T[n], T[n]])
        tc.set_array(TT)
        for c in contorno:
            c.remove()
        contorno.clear()
        if TT.max() >= T_FUSION:
            contorno.append(ax_m.tricontour(malla, TT, levels=[T_FUSION], colors="cyan", linewidths=1.2))
        aviso = "   ⚠ ≥ fusión del 304 (isoterma cian)" if T[n].max() >= T_FUSION else ""
        ax_m.set_title(f"t = {t[n]:4.2f} s      T máx = {T[n].max():4.0f} K{aviso}",
                       fontsize=13, family="monospace", loc="left")
        for nombre, i in idx.items():
            lineas[nombre].set_data(t[: n + 1], T[: n + 1, i])
        cursor.set_xdata([t[n], t[n]])

    salida = video2d(f"video_camara_tobera_caso{caso}.mp4")
    escritor = FFMpegWriter(fps=FPS, codec="libx264", bitrate=4000,
                            extra_args=["-pix_fmt", "yuv420p"])
    with escritor.saving(fig, salida, dpi=120):
        for n in range(len(t)):
            cuadro(n)
            escritor.grab_frame()
        for _ in range(int(PAUSA_FINAL * FPS)):
            escritor.grab_frame()
    plt.close(fig)
    print(salida)


if __name__ == "__main__":
    for caso in (sys.argv[1:] or ["B"]):
        hacer_video(caso if caso.startswith("_") else caso.upper())
