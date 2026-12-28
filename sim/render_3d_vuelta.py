"""Render 3D (ParaView, sin pantalla) de la VUELTA COMPLETA (cfd_3d.py): solo el modelo, sin textos ni barras.

Uso:   pvbatch render_3d_vuelta.py --campo mach|T|p [--datos DIR] [--prueba]
       -> cuadros en resultados/render3d_vuelta/<campo>/ , video renders/3D/vuelta3d_<campo>_limpio.mp4
          y tiempos.txt (t de cada cuadro) y origen.json (de qué corrida salen), que usa postpro_videos.py para añadir barra de color y reloj.

ESCENA
  · Acero: la sección del motor revolucionada 270° (gris neutro: en 2 ms el acero no se calienta).
  · Gas en los dos planos de corte (θ = 0° y θ = 270°), coloreado por el campo elegido. Ahora son datos
    3D de verdad (48 celdas en θ): cada plano es el promedio de las dos celdas que lo tocan.
  · Borde del chorro: superficie Y_aire = 0.5 en los 270° visibles, coloreada por el mismo campo.
  · Solo la parte 3D: t = 0 es el arranque desde la cuña (t_cuña = 5 ms); la cuña no aparece.

CAMPOS Y ESCALAS (los mismos mapas de color que usa postpro_videos.py para dibujar la barra)
  mach : Mach 0–4, Turbo. El aire casi quieto (M < 0.25) es transparente.
  T    : temperatura del gas 300–2000 K, Inferno. El aire ambiente (T < 350 K) es transparente.
  p    : (el aire en calma, 0.85–1.17 bar, es transparente) presión en escala log10, 10⁴–2·10⁶ Pa (de 0.1 a 20 bar), Viridis. La escala es logarítmica porque
         la cámara está a ~17.6 bar y el chorro a ~0.1–3 bar: en escala lineal el chorro se vería de un color.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
from paraview.simple import (ColorBy, Contour, CellDatatoPointData, CreateView, GetColorTransferFunction,
                             GetOpacityTransferFunction, RotationalExtrusion, SaveScreenshot, Show,
                             TrivialProducer)
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStructuredGrid

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from rutas import RES, video3d  # noqa: E402
import entradas as E  # noqa: E402
_R = E.RENDER

ap = argparse.ArgumentParser()
ap.add_argument("--campo", choices=["mach", "T", "p"], required=True)
ap.add_argument("--datos", default=os.path.join(RES, "cfd_3d_modal"))
ap.add_argument("--cuadros-por-instante", type=int, default=4)
ap.add_argument("--prueba", action="store_true")
a = ap.parse_args()

V0, V1 = _R["escalas_vuelta"][a.campo]
if a.campo == "p":
    V0, V1 = np.log10(V0), np.log10(V1)
PRESET = {"mach": "Turbo", "T": "Inferno", "p": "Viridis"}[a.campo]
NOMBRE = {"mach": "Mach", "T": "T_gas", "p": "log10_p"}[a.campo]
R_VISTA = _R["r_vista_mm"]
ANG_VISIBLE = 360.0 - _R["angulo_corte_deg"]          # 270°
FPS, RES_XY = _R["fps"], list(_R["resolucion"])
CUADROS = os.path.join(RES, "render3d_vuelta", a.campo)

# ------------------------------------------------------------------ datos
mal = np.load(os.path.join(a.datos, "malla.npz"))
meta = json.loads(str(mal["meta"]))
gas = meta["gas"]
inst = sorted(glob.glob(os.path.join(a.datos, "inst_*.npz")))
nt = np.load(inst[0])["W_E"].shape[-1]
dth = 2 * np.pi / nt
k_vis = int(round(ANG_VISIBLE / 360 * nt))            # celdas 0..k_vis-1 cubren los 270° visibles
termico = np.load(os.path.join(RES, "camara_tobera_2d_casoC.npz"))
p_term = termico["points"] * 1e3
tri = termico["triangles"]
xI, rI = mal["x_nodos"], mal["r_nodos"]
xE, rE = mal["x_nodos_E"], mal["r_nodos_E"]
jc = int((rE[0] <= R_VISTA + 1e-9).sum())
xE, rE = xE[:, :jc], rE[:, :jc]


def campo(W):
    """Campo a dibujar y fracción de aire, en las celdas."""
    rho, u, v, w, p, Yr, Ya = W.astype(float)
    Yp = 1 - Yr - Ya
    cp = Yr * gas["cp_r"] + Ya * gas["cp_a"] + Yp * gas["cp_p"]
    R = Yr * gas["R_r"] + Ya * gas["R_a"] + Yp * gas["R_p"]
    if a.campo == "mach":
        f = np.sqrt((u * u + v * v + w * w) / (cp / (cp - R) * p / rho))
    elif a.campo == "T":
        f = p / (rho * R)
    else:
        f = np.log10(p)
    return f, Ya


def a_nodos(c):
    p = np.pad(c, 1, mode="edge")
    return 0.25 * (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:])


def rejilla(x, r, th, campos_nodo=None, campos_celda=None):
    nx, nr = x.shape
    X = r[:, :, None] * np.cos(th)[None, None, :]
    Y = r[:, :, None] * np.sin(th)[None, None, :]
    Z = np.broadcast_to(-x[:, :, None], X.shape)
    g = vtkStructuredGrid()
    g.SetDimensions(nx, nr, len(th))
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(np.stack([X.ravel("F"), Y.ravel("F"), Z.ravel("F")], 1)), deep=1))
    g.SetPoints(vp)
    for datos, dic in ((g.GetPointData(), campos_nodo or {}), (g.GetCellData(), campos_celda or {})):
        for nombre, arr in dic.items():
            v = numpy_to_vtk(np.ascontiguousarray(arr.ravel("F")), deep=1)
            v.SetName(nombre)
            datos.AddArray(v)
    return g


def planos(x, r, W):
    f, _ = campo(W)
    salida = []
    for k1, k2, ang in ((nt - 1, 0, 0.0), (k_vis - 1, k_vis, np.radians(ANG_VISIBLE))):
        fn = a_nodos(0.5 * (f[:, :, k1] + f[:, :, k2]))[:, :, None]
        salida.append(rejilla(x, r, np.array([ang]), {NOMBRE: fn}))
    return salida


def sector(W):
    f, Ya = campo(W[:, :, :jc - 1, :k_vis])
    return rejilla(xE, rE, np.arange(k_vis + 1) * dth, campos_celda={NOMBRE: f, "Y_aire": Ya})


def acero():
    pd = vtkPolyData()
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(np.stack([p_term[1], 0 * p_term[1], p_term[0]], 1)), deep=1))
    pd.SetPoints(vp)
    ca = vtkCellArray()
    for t in tri.T:
        ca.InsertNextCell(3, [int(t[0]), int(t[1]), int(t[2])])
    pd.SetPolys(ca)
    return pd


# ------------------------------------------------------------------ escena
vista = CreateView("RenderView")
vista.ViewSize = RES_XY
vista.OrientationAxesVisibility = 0
vista.UseColorPaletteForBackground = 0
vista.BackgroundColorMode = "Gradient"
vista.Background = [0.02, 0.02, 0.04]
vista.Background2 = [0.16, 0.17, 0.22]
vista.UseFXAA = 1


def productor(obj):
    p = TrivialProducer()
    p.GetClientSideObject().SetOutput(obj)
    p.UpdatePipeline()
    return p


def actualizar(p, obj):
    p.GetClientSideObject().SetOutput(obj)
    p.MarkModified(p)
    p.UpdatePipeline()


revol = RotationalExtrusion(Input=productor(acero()))
revol.Resolution = 90
revol.Angle = ANG_VISIBLE
revol.Capping = 1
d_acero = Show(revol, vista)
d_acero.DiffuseColor = [0.55, 0.57, 0.60]
d_acero.Ambient, d_acero.Diffuse, d_acero.Specular, d_acero.SpecularPower = 0.25, 0.8, 0.45, 50
d_acero.Interpolation = "Gouraud"

lut = GetColorTransferFunction(NOMBRE)
lut.ApplyPreset(PRESET, True)
lut.AutomaticRescaleRangeMode = "Never"
lut.RescaleTransferFunction(V0, V1)

W0 = np.load(inst[0])
src_planos = []
for g in planos(xI, rI, W0["W_I"]) + planos(xE, rE, W0["W_E"][:, :, :jc - 1]):
    p = productor(g)
    d = Show(p, vista)
    ColorBy(d, ("POINTS", NOMBRE))
    d.SetScalarBarVisibility(vista, False)
    d.Ambient, d.Diffuse = 0.35, 0.7
    src_planos.append(p)

src_sector = productor(sector(W0["W_E"]))
borde = Contour(Input=CellDatatoPointData(Input=src_sector))
borde.ContourBy = ["POINTS", "Y_aire"]
borde.Isosurfaces = [0.5]
borde.ComputeScalars = 0
borde.ComputeNormals = 1
d_borde = Show(borde, vista)
ColorBy(d_borde, ("POINTS", NOMBRE))
d_borde.SetScalarBarVisibility(vista, False)
d_borde.Opacity = 0.45
d_borde.Specular = 0.3
lut.RescaleTransferFunction(V0, V1)


def opacidad():
    """Tabla de opacidad. Se aplica DESPUÉS de ColorBy, que la reescala al rango de los datos."""
    pwf = GetOpacityTransferFunction(NOMBRE)
    if a.campo == "mach":       # aire quieto transparente
        pwf.Points = [0.0, 0.0, 0.5, 0.0, 0.25, 1.0, 0.5, 0.0, V1, 1.0, 0.5, 0.0]
        lut.EnableOpacityMapping = 1
    elif a.campo == "T":        # aire ambiente transparente
        pwf.Points = [V0, 0.0, 0.5, 0.0, 350.0, 0.0, 0.5, 0.0, 450.0, 1.0, 0.5, 0.0, V1, 1.0, 0.5, 0.0]
        lut.EnableOpacityMapping = 1
    elif a.campo == "p":        # aire en calma (0.85–1.17 bar) transparente: quedan los choques y expansiones
        lo, hi = np.log10(0.85e5), np.log10(1.17e5)
        pwf.Points = [V0, 1.0, 0.5, 0.0, lo - 0.08, 1.0, 0.5, 0.0, lo, 0.0, 0.5, 0.0,
                      hi, 0.0, 0.5, 0.0, hi + 0.08, 1.0, 0.5, 0.0, V1, 1.0, 0.5, 0.0]
        lut.EnableOpacityMapping = 1
    pwf.RescaleTransferFunction(V0, V1)


opacidad()


def camara(phi_deg, dist, zf, axial=0.45):
    f = np.radians(phi_deg)
    ex, ey = np.cos(f), np.sin(f)
    vista.CameraFocalPoint = [0.0, 0.0, zf]
    vista.CameraPosition = [dist * ex, dist * ey, zf + dist * axial]
    vista.CameraViewUp = [-ey, ex, 0.0]
    vista.CameraViewAngle = 30


# ------------------------------------------------------------------ cuadros
os.makedirs(CUADROS, exist_ok=True)
for f in glob.glob(os.path.join(CUADROS, "c_*.png")):
    os.remove(f)
rep = a.cuadros_por_instante
lista = list(range(len(inst) * rep))
if a.prueba:
    lista = [lista[0], lista[len(lista) // 2], lista[-1]]
t0 = float(W0["t"])
tiempos = []
for n, i in enumerate(lista):
    Wf = np.load(inst[i // rep])
    for p, g in zip(src_planos, planos(xI, rI, Wf["W_I"]) + planos(xE, rE, Wf["W_E"][:, :, :jc - 1])):
        actualizar(p, g)
    actualizar(src_sector, sector(Wf["W_E"]))
    s = i / max(len(inst) * rep - 1, 1)                    # órbita lenta, como el acto 1 del video anterior
    camara(305 + 15 * s, 820 - 100 * s, -190 + 15 * s)
    SaveScreenshot(os.path.join(CUADROS, f"c_{n:04d}.png"), vista, ImageResolution=RES_XY)
    tiempos.append((float(Wf["t"]) - t0) * 1e3)
    if n % 40 == 0:
        print(f"{a.campo}: cuadro {n + 1}/{len(lista)}", flush=True)
np.savetxt(os.path.join(CUADROS, "tiempos.txt"), tiempos, fmt="%.5f", header="t desde el arranque 3D [ms]")
with open(os.path.join(CUADROS, "origen.json"), "w") as f:
    json.dump(dict(datos=os.path.abspath(a.datos), t_cuna_ms=meta.get("t_cuna_ms")), f)

if not a.prueba:
    salida = video3d(f"vuelta3d_{a.campo}_limpio.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(CUADROS, "c_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    salida], check=True)
    print("video:", salida)
