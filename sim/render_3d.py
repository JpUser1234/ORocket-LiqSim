"""Render 3D (ParaView, sin pantalla) del motor en corte: acero coloreado por temperatura y gas por Mach.

Uso:   pvbatch render_3d.py            -> cuadros en resultados/render3d/ y renders/3D/video_3d_motor.mp4
       pvbatch render_3d.py --prueba   -> solo 3 cuadros de prueba

ESCENA
  · Acero: la sección del modelo térmico (FEM, caso C) revolucionada 270° alrededor del eje. El cuarto que
    falta deja ver el CORTE: las dos tapas planas son el perfil interno del motor, con la temperatura del
    acero dentro de la pared.
  · Gas, en los dos planos de corte: número de Mach (cámara, tobera y chorro). El aire en reposo es
    transparente.
  · Chorro: superficie donde la fracción de aire vale 0.5 (el borde del chorro), con la cuña de 30° replicada
    9 veces (270°). Por la periodicidad de la cuña, la réplica es un campo 3D válido.

VIDEO EN DOS ACTOS (escalas de tiempo muy distintas, rotuladas en pantalla)
  1. Flujo 3D: todo lo simulado en la cuña. El acero sigue frío; en milisegundos no le da tiempo a calentarse.
  2. Encendido de 7.5 s: el acero se calienta (modelo térmico, caso C). El gas, ya en régimen, se muestra
     repitiendo los últimos instantes simulados.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
from paraview.simple import (ColorBy, Contour, CellDatatoPointData, CreateView, GetColorTransferFunction,
                             GetOpacityTransferFunction, GetScalarBar, RotationalExtrusion, SaveScreenshot,
                             Show, Text, TrivialProducer)
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStructuredGrid

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from rutas import RES, video3d  # noqa: E402
import entradas as E  # noqa: E402
_R = E.RENDER
CUNA = os.path.join(RES, "cfd_cuna")
CUADROS = os.path.join(RES, "render3d")
PRUEBA = "--prueba" in sys.argv
R_VISTA = _R["r_vista_mm"]                     # mm: radio del chorro que se dibuja
ANG_VISIBLE = 360.0 - _R["angulo_corte_deg"]    # 270° con el corte de 90°
N_COPIAS = int(round(ANG_VISIBLE / E.CUNA["theta_deg"]))   # 9 × 30° = 270°
FPS = _R["fps"]
RES_XY = list(_R["resolucion"])
T_ESC, M_ESC = _R["T_acero_escala"], _R["mach_escala"]

# ------------------------------------------------------------------ datos
mal = np.load(os.path.join(CUNA, "malla.npz"))
meta = json.loads(str(mal["meta"]))
gas = meta["gas"]
nt = int(meta["nt"])
dth = np.radians(meta["theta_deg"]) / nt
inst = sorted(glob.glob(os.path.join(CUNA, "inst_*.npz")))
termico = np.load(os.path.join(RES, "camara_tobera_2d_casoC.npz" if os.path.exists(
    os.path.join(RES, "camara_tobera_2d_casoC.npz")) else "camara_tobera_2d_casoC2d.npz"))
t_term, T_term = termico["tiempos"], termico["T"]
p_term = termico["points"] * 1e3                         # (z, r) mm
tri = termico["triangles"]

xI, rI = mal["x_nodos"], mal["r_nodos"]
xE, rE = mal["x_nodos_E"], mal["r_nodos_E"]
jc = int((rE[0] <= R_VISTA + 1e-9).sum())
xE, rE = xE[:, :jc], rE[:, :jc]


def mach_y_aire(W):
    rho, u, v, w, p, Yr, Ya = W.astype(float)
    Yp = 1 - Yr - Ya
    cp = Yr * gas["cp_r"] + Ya * gas["cp_a"] + Yp * gas["cp_p"]
    R = Yr * gas["R_r"] + Ya * gas["R_a"] + Yp * gas["R_p"]
    g = cp / (cp - R)
    return np.sqrt((u * u + v * v + w * w) / (g * p / rho)), Ya


def a_nodos(c):
    """Campo de celdas (nx-1, nr-1) -> nodos (nx, nr): promedio de las celdas vecinas."""
    p = np.pad(c, 1, mode="edge")
    return 0.25 * (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:])


def rejilla(x, r, th, campos_nodo=None, campos_celda=None):
    """vtkStructuredGrid con nodos (x, r) × θ. x = -z (mm)."""
    nx, nr = x.shape
    ntt = len(th)
    X = r[:, :, None] * np.cos(th)[None, None, :]
    Y = r[:, :, None] * np.sin(th)[None, None, :]
    Z = np.broadcast_to(-x[:, :, None], X.shape)
    pts = np.stack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")], axis=1)
    g = vtkStructuredGrid()
    g.SetDimensions(nx, nr, ntt)
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(pts), deep=1))
    g.SetPoints(vp)
    for nombre, a in (campos_nodo or {}).items():
        arr = numpy_to_vtk(np.ascontiguousarray(a.ravel(order="F")), deep=1); arr.SetName(nombre)
        g.GetPointData().AddArray(arr)
    for nombre, a in (campos_celda or {}).items():
        arr = numpy_to_vtk(np.ascontiguousarray(a.ravel(order="F")), deep=1); arr.SetName(nombre)
        g.GetCellData().AddArray(arr)
    return g


def planos(x, r, W):
    """Los dos planos de corte (θ = 0 y θ = 270°), con Mach en los nodos."""
    M, _ = mach_y_aire(W)
    salida = []
    for k, ang in ((0, 0.0), (nt - 1, 1.5 * np.pi)):
        Mn = a_nodos(M[:, :, k])[:, :, None]
        salida.append(rejilla(x, r, np.array([ang]), {"Mach": Mn}))
    return salida


def sector_chorro(W):
    M, Ya = mach_y_aire(W[:, :, :jc - 1])
    k = np.arange(N_COPIAS * nt) % nt
    th = np.arange(N_COPIAS * nt + 1) * dth
    return rejilla(xE, rE, th, campos_celda={"Mach": M[:, :, k], "Y_aire": Ya[:, :, k]})


def acero(T):
    pd = vtkPolyData()
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(np.stack([p_term[1], 0 * p_term[1], p_term[0]], 1)), deep=1))
    pd.SetPoints(vp)
    ca = vtkCellArray()
    for t in tri.T:
        ca.InsertNextCell(3, [int(t[0]), int(t[1]), int(t[2])])
    pd.SetPolys(ca)
    arr = numpy_to_vtk(np.ascontiguousarray(T.astype(float)), deep=1); arr.SetName("T")
    pd.GetPointData().AddArray(arr)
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


W0 = np.load(inst[0])
src_acero = productor(acero(T_term[0]))
revol = RotationalExtrusion(Input=src_acero)
revol.Resolution = 90
revol.Angle = ANG_VISIBLE
revol.Capping = 1
d_acero = Show(revol, vista)
ColorBy(d_acero, ("POINTS", "T"))
lut_T = GetColorTransferFunction("T")
lut_T.RGBPoints = [300, .40, .42, .45, 500, .42, .20, .16, 750, .70, .12, .04, 1000, .95, .42, .05,
                   1250, 1.0, .80, .25, 1500, 1.0, 1.0, .85]
lut_T.AutomaticRescaleRangeMode = "Never"
lut_T.RescaleTransferFunction(*T_ESC)
d_acero.Ambient = 0.25
d_acero.Diffuse = 0.85
d_acero.Specular = 0.35
d_acero.SpecularPower = 40
d_acero.Interpolation = "Gouraud"

lut_M = GetColorTransferFunction("Mach")
lut_M.ApplyPreset("Turbo", True)
lut_M.AutomaticRescaleRangeMode = "Never"
lut_M.RescaleTransferFunction(*M_ESC)
pwf_M = GetOpacityTransferFunction("Mach")
pwf_M.Points = [0.0, 0.0, 0.5, 0.0, 0.25, 1.0, 0.5, 0.0, 4.0, 1.0, 0.5, 0.0]
lut_M.EnableOpacityMapping = 1

src_planos = []
for g in planos(xI, rI, W0["W_I"]) + planos(xE, rE, W0["W_E"][:, :, :jc - 1]):
    p = productor(g)
    d = Show(p, vista)
    ColorBy(d, ("POINTS", "Mach"))
    d.Ambient = 0.35; d.Diffuse = 0.7
    src_planos.append(p)

src_sector = productor(sector_chorro(W0["W_E"]))
nodos = CellDatatoPointData(Input=src_sector)
borde = Contour(Input=nodos)
borde.ContourBy = ["POINTS", "Y_aire"]
borde.Isosurfaces = [0.5]
borde.ComputeScalars = 0
borde.ComputeNormals = 1
d_borde = Show(borde, vista)
ColorBy(d_borde, ("POINTS", "Mach"))
d_borde.Opacity = 0.45
d_borde.Specular = 0.3

for lut, titulo, pos in ((lut_T, "Temperatura del acero [K]", [0.06, 0.05]),
                         (lut_M, "Mach del gas", [0.56, 0.05])):
    sb = GetScalarBar(lut, vista)
    sb.Title = titulo
    sb.ComponentTitle = ""
    sb.Orientation = "Horizontal"
    sb.WindowLocation = "Any Location"
    sb.Position = pos
    sb.ScalarBarLength = 0.36
    sb.TitleFontSize = 18
    sb.LabelFontSize = 15
    sb.RangeLabelFormat = "%-#.0f"
    sb.Visibility = 1
d_acero.SetScalarBarVisibility(vista, True)

for lut, pwf in ((lut_M, pwf_M), (lut_T, None)):
    rango = M_ESC if lut is lut_M else T_ESC
    lut.AutomaticRescaleRangeMode = "Never"
    lut.RescaleTransferFunction(*rango)
pwf_M.RescaleTransferFunction(*M_ESC)

titulo = Text(Text="")
d_tit = Show(titulo, vista)
d_tit.WindowLocation = "Upper Left Corner"; d_tit.FontSize = 20; d_tit.Color = [1, 1, 1]; d_tit.Justification = "Left"
reloj = Text(Text="")
d_rel = Show(reloj, vista)
d_rel.WindowLocation = "Upper Right Corner"; d_rel.FontSize = 22; d_rel.Color = [1, .9, .6]
TITULO = (f"Motor {E.MOTOR['nombre']}: {E.OPERACION['combustible']}/{E.OPERACION['oxidante']}, "
          f"O/F = {gas['of']:g}. Corte de {_R['angulo_corte_deg']:g}° (cuña periódica de "
          f"{E.CUNA['theta_deg']:g}° replicada {N_COPIAS} veces)")

cam = vista.GetActiveCamera()


def camara(phi_deg, dist, zf, axial=0.45):
    """Cámara a una distancia `dist` del punto (0, 0, zf) del eje, en el azimut phi (el corte abierto está
    entre 270° y 360°) y desplazada hacia el inyector (`axial`) para ver el motor en perspectiva."""
    f = np.radians(phi_deg)
    ex, ey = np.cos(f), np.sin(f)
    vista.CameraFocalPoint = [0.0, 0.0, zf]
    vista.CameraPosition = [dist * ex, dist * ey, zf + dist * axial]
    vista.CameraViewUp = [-ey, ex, 0.0]
    vista.CameraViewAngle = 30


def cuadro(n, Wf, Tf, texto_reloj, texto_acto, cam_args):
    planos_n = planos(xI, rI, Wf["W_I"]) + planos(xE, rE, Wf["W_E"][:, :, :jc - 1])
    for p, g in zip(src_planos, planos_n):
        actualizar(p, g)
    actualizar(src_sector, sector_chorro(Wf["W_E"]))
    actualizar(src_acero, acero(Tf))
    reloj.Text = texto_reloj
    titulo.Text = TITULO + "\n" + texto_acto
    camara(*cam_args)
    SaveScreenshot(os.path.join(CUADROS, f"c_{n:04d}.png"), vista, ImageResolution=RES_XY)


os.makedirs(CUADROS, exist_ok=True)
for f in glob.glob(os.path.join(CUADROS, "c_*.png")):
    os.remove(f)

REP1 = _R["cuadros_por_instante_acto1"]      # cuadros por instante en el acto 1
n_inst = len(inst)
n1 = n_inst * REP1
n2 = len(t_term)
ciclo = min(25, n_inst)
lista = []
for i in range(n1):
    a = i / max(n1 - 1, 1)
    lista.append(("1", i // REP1, 0, (305 + 15 * a, 1150 - 150 * a, -170 + 20 * a)))
for j in range(n2):
    a = j / max(n2 - 1, 1)
    lista.append(("2", n_inst - ciclo + (j % ciclo), j, (320 + 20 * a, 1000 - 520 * a, -150 + 110 * a)))
if PRUEBA:
    lista = [lista[0], lista[n1 - 1], lista[-1]]
t2d = meta["t_2d_ms"]
for n, (act, i_g, j_t, cargs) in enumerate(lista):
    Wf = np.load(inst[i_g])
    tg = float(Wf["t"]) * 1e3
    if act == "1":
        rel = f"flujo: t = {tg:5.3f} ms"
        txt = ("Acto 1: desarrollo del chorro en 3D (milisegundos). "
               "El acero sigue frío: no le da tiempo a calentarse.")
    else:
        rel = f"encendido: t = {t_term[j_t]:4.2f} s de {E.TERMICO['t_encendido_s']:g} s"
        txt = ("Acto 2: calentamiento del acero durante el encendido (segundos). "
               "Gas en régimen: se repiten los últimos 0.5 ms simulados.")
    cuadro(n, Wf, T_term[j_t] if act == "2" else T_term[0], rel, txt, cargs)
    if n % 20 == 0:
        print(f"cuadro {n + 1}/{len(lista)}", flush=True)

if not PRUEBA:
    salida = video3d("video_3d_motor.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(CUADROS, "c_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    salida], check=True)
    print("video:", salida)
