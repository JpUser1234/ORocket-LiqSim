"""Post-procesado de los videos de la vuelta completa: a los cuadros limpios de render_3d_vuelta.py les añade
la barra de color (qué significa cada color) y el reloj del 3D (t desde el arranque desde la cuña).

Uso:   python postpro_videos.py [mach T p]     -> renders/3D/vuelta3d_<campo>_anotado.mp4

La barra se dibuja con matplotlib usando el MISMO mapa de color y la misma escala que ParaView
(Turbo / Inferno / Viridis y los rangos de render_3d_vuelta.py), así que el color de la barra y el del
modelo coinciden. Los cuadros no se guardan: se pasan directo a ffmpeg por una tubería.
"""
import io
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(1, os.path.dirname(AQUI))
from rutas import RES, video3d  # noqa: E402
from programa.idioma import T as tr  # noqa: E402
import entradas as E  # noqa: E402

FPS = E.RENDER["fps"]
ESC = E.RENDER["escalas_vuelta"]
FUENTE = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
FUENTE_B = FUENTE.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")

BARRAS = {   # campo: (título, mapa, norma, marcas)
    "mach": (tr("Número de Mach del gas"), "turbo", Normalize(*ESC["mach"]), [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]),
    "T": (tr("Temperatura del gas [K]"), "inferno", Normalize(*ESC["T"]), [300, 600, 900, 1200, 1500, 1800, 2000]),
    "p": (tr("Presión [bar] (escala logarítmica)"), "viridis", LogNorm(*ESC["p"]), [1e4, 3e4, 1e5, 3e5, 1e6, 2e6]),
}


def barra(campo, ancho_px=900):
    titulo, cmap, norma, marcas = BARRAS[campo]
    fig = plt.figure(figsize=(ancho_px / 100, 1.15), dpi=100)
    ax = fig.add_axes([0.04, 0.52, 0.92, 0.22])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norma, cmap=cmap), cax=ax, orientation="horizontal")
    marcas = [m for m in marcas if norma.vmin <= m <= norma.vmax]
    cb.set_ticks(marcas)
    if campo == "p":
        cb.set_ticklabels([f"{m / 1e5:g}" for m in marcas])
        cb.minorticks_off()
    if campo == "mach":
        cb.ax.text(0.0, 1.25, tr("aire quieto: transparente"), transform=ax.transAxes, color="#bbbbbb", fontsize=10)
    if campo == "T":
        cb.ax.text(0.0, 1.25, tr("aire ambiente: transparente"), transform=ax.transAxes, color="#bbbbbb", fontsize=10)
    if campo == "p":
        cb.ax.text(0.0, 1.25, tr("aire en calma (0.85–1.17 bar): transparente"), transform=ax.transAxes,
                   color="#bbbbbb", fontsize=10)
    cb.set_label(titulo, color="white", fontsize=13)
    cb.ax.tick_params(colors="white", labelsize=11)
    cb.outline.set_edgecolor("white")
    b = io.BytesIO()
    fig.savefig(b, format="png", transparent=True)
    plt.close(fig)
    return Image.open(b).convert("RGBA")


def t_cuna(carpeta):
    """Tiempo de la cuña desde el que arrancó el 3D [ms]: lo dice origen.json; los cuadros hechos antes de que
    existiera ese archivo salieron del estado final de la cuña."""
    origen = os.path.join(carpeta, "origen.json")
    t = json.load(open(origen)).get("t_cuna_ms") if os.path.exists(origen) else None
    return t if t is not None else float(np.load(os.path.join(RES, "cfd_cuna", "reinicio.npz"))["t"]) * 1e3


def anotar(campo):
    carpeta = os.path.join(RES, "render3d_vuelta", campo)
    tiempos = np.loadtxt(os.path.join(carpeta, "tiempos.txt"))
    cuadros = sorted(f for f in os.listdir(carpeta) if f.startswith("c_"))
    assert len(cuadros) == len(tiempos), "cuadros y tiempos no coinciden: volver a correr render_3d_vuelta.py"
    W, H = Image.open(os.path.join(carpeta, cuadros[0])).size
    b = barra(campo)
    f_reloj = ImageFont.truetype(FUENTE_B, 34)
    f_sub = ImageFont.truetype(FUENTE, 20)
    salida = video3d(f"vuelta3d_{campo}_anotado.mp4")
    sub = tr("3D completo desde el arranque (cuña a {0} ms)", f"{t_cuna(carpeta):.3g}")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "20", salida], stdin=subprocess.PIPE)
    for nombre, t in zip(cuadros, tiempos):
        im = Image.open(os.path.join(carpeta, nombre)).convert("RGBA")
        im.alpha_composite(b, ((W - b.width) // 2, H - b.height - 20))
        d = ImageDraw.Draw(im)
        reloj = f"t = {t:5.3f} ms"
        d.text((W - 40, 34), reloj, font=f_reloj, fill=(255, 230, 160), anchor="ra")
        d.text((W - 40, 80), sub, font=f_sub, fill=(220, 220, 220), anchor="ra")
        ff.stdin.write(im.convert("RGB").tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg falló")
    print("video:", salida)


if __name__ == "__main__":
    for c in sys.argv[1:] or ["mach", "T", "p"]:
        anotar(c)
