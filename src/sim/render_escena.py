"""Escena de ParaView de los videos del programa. No se llama a mano: la lanza render_general.py con

    pvpython --force-offscreen-rendering render_escena.py CARPETA

CARPETA/escena.npz trae el metal (triángulos), la sección cortada y los datos de la vista; CARPETA/d_XXXX.npz, los colores de
cada cuadro. Sale CARPETA/c_XXXX.png, sin textos. Todo viene en el sistema local: X a lo largo del motor (la salida a la
derecha), y los dos semiplanos del corte son (Y > 0, Z = 0) y (Z > 0, Y = 0). El cuarto de motor con Y > 0 y Z > 0 se quita.
Con una cuña, el segundo semiplano puede estar a otro ángulo (escena.npz: giro, en grados desde Y hacia Z).
Si escena.npz trae plano = True (2D de corte plano), los semiplanos son Y > 0 e Y < 0 de Z = 0, y se quita la mitad con Z > 0.
"""
import os
import sys

import numpy as np
from paraview.simple import ColorBy, CreateView, GetColorTransferFunction, SaveScreenshot, Show, TrivialProducer
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStructuredGrid

CARP = sys.argv[1]
E = np.load(os.path.join(CARP, "escena.npz"))
W, H = (int(x) for x in E["tam"])
MEDIO = "plano" in E.files and bool(E["plano"])
GIRO = float(E["giro"]) if "giro" in E.files else 90.0


def poli(P, idx, dato=None):
    pd, vp, ca = vtkPolyData(), vtkPoints(), vtkCellArray()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(P, np.float32), deep=1))
    pd.SetPoints(vp)
    n = len(idx)
    ca.SetCells(n, numpy_to_vtkIdTypeArray(np.hstack([np.full((n, 1), 3), idx]).astype(np.int64).ravel(), deep=1))
    pd.SetPolys(ca)
    if dato is not None:
        v = numpy_to_vtk(np.ascontiguousarray(dato, np.float32), deep=1)
        v.SetName("campo")
        pd.GetPointData().AddArray(v)
    return pd


def lamina(caja, plano, forma, dato):
    """Rejilla de celdas (nx, nr) en un semiplano. plano 0: Y > 0, Z = 0; 1: Z > 0, Y = 0. NaN = transparente."""
    x0, x1, r0, r1 = caja
    nx, nr = forma
    X, R = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(r0, r1, nr + 1), indexing="ij")
    O = np.zeros_like(X)
    P = np.stack([X, R, O] if plano == 0 else [X, -R, O] if MEDIO else [X, O, R] if GIRO == 90 else [X, R * np.cos(np.radians(GIRO)), R * np.sin(np.radians(GIRO))], -1)
    g = vtkStructuredGrid()
    g.SetDimensions(nx + 1, nr + 1, 1)
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(P.transpose(1, 0, 2).reshape(-1, 3), np.float32), deep=1))
    g.SetPoints(vp)
    v = numpy_to_vtk(np.ascontiguousarray(dato.T.ravel(), np.float32), deep=1)
    v.SetName("campo")
    g.GetCellData().AddArray(v)
    return g


def productor(obj):
    p = TrivialProducer()
    p.GetClientSideObject().SetOutput(obj)
    p.UpdatePipeline()
    return p


def cambiar(p, obj):
    p.GetClientSideObject().SetOutput(obj)
    p.MarkModified(p)
    p.UpdatePipeline()


vista = CreateView("RenderView")
vista.ViewSize = [W, H]
vista.OrientationAxesVisibility = 0
vista.UseColorPaletteForBackground = 0
vista.BackgroundColorMode = "Gradient"
vista.Background, vista.Background2 = [0.012, 0.022, 0.035], [0.075, 0.105, 0.145]
vista.UseFXAA = 1

lut = GetColorTransferFunction("campo")
lut.AutomaticRescaleRangeMode = "Never"
lo, hi = (float(x) for x in E["rango"])
C = E["colores"]
lut.ColorSpace = "RGB"
PUNTOS = [q for i, c in enumerate(C) for q in (lo + (hi - lo) * i / (len(C) - 1), *(float(x) for x in c))]
lut.RGBPoints = PUNTOS
lut.NanColor, lut.NanOpacity = [0, 0, 0], 0.0
lut.EnableOpacityMapping = 0

termico = bool(E["termico"])
D0 = np.load(os.path.join(CARP, "d_0000.npz"))


def mostrar(obj, por, plano):
    p = productor(obj)
    d = Show(p, vista)
    if por:
        ColorBy(d, (por, "campo"))
        d.SetScalarBarVisibility(vista, False)
        d.LookupTable = lut
    # el corte se ve con su color exacto, sin sombras, para poder compararlo con la barra
    d.Ambient, d.Diffuse, d.Specular = (1.0, 0.0, 0.0) if plano else (0.28, 0.78, 0.25)
    d.Interpolation = "Flat" if plano else "Gouraud"
    return p, d


metal, dm = mostrar(poli(E["metal_P"], E["metal_i"], D0["Ts"] if termico else None), "POINTS" if termico else None, False)
if not termico:
    dm.DiffuseColor = dm.AmbientColor = [0.50, 0.54, 0.59]
    dm.SpecularPower = 45
secc = [mostrar(lamina(E["secc_caja"], k, E[f"secc{k}"].shape, D0[f"m{k}"] if termico else np.where(E[f"secc{k}"], 0.0, np.nan)), "CELLS" if termico else None, True) for k in (0, 1)]
if not termico:
    # el metal cortado, de un gris liso: la lámina entera sería opaca, así que solo se dejan sus celdas
    from paraview.simple import Hide, Threshold
    for p, d in secc:
        Hide(p, vista)
        t = Threshold(Input=p)
        t.Scalars = ["CELLS", "campo"]
        t.LowerThreshold, t.UpperThreshold = -0.5, 0.5
        d = Show(t, vista)
        ColorBy(d, ("POINTS", None))
        d.Ambient, d.Diffuse, d.Specular = 1.0, 0.0, 0.0
        d.DiffuseColor = d.AmbientColor = [0.36, 0.40, 0.45]
gas = [mostrar(lamina(E["gas_caja"], k, D0[f"g{k}"].shape, D0[f"g{k}"]), "CELLS", True)[0] for k in (0, 1)] if "g0" in D0.files else []

lut.RGBPoints = PUNTOS                                       # ColorBy la reajusta a los datos del primer cuadro
cx, L, R = (float(x) for x in E["encuadre"])                 # centro, largo y radio de lo que se ve
tan = np.tan(np.radians(15))
dist = 1.12 * max(L / 2 / (tan * W / H), 1.15 * R / tan) + 0.5 * R
n = 0
while os.path.exists(os.path.join(CARP, f"d_{n:04d}.npz")):
    n += 1
for i in range(n):
    D = np.load(os.path.join(CARP, f"d_{i:04d}.npz"))
    if termico:
        cambiar(metal, poli(E["metal_P"], E["metal_i"], D["Ts"]))
        for k in (0, 1):
            cambiar(secc[k][0], lamina(E["secc_caja"], k, E[f"secc{k}"].shape, D[f"m{k}"]))
    for k, g in enumerate(gas):
        cambiar(g, lamina(E["gas_caja"], k, D[f"g{k}"].shape, D[f"g{k}"]))
    s = i / max(n - 1, 1) if bool(E["orbita"]) else 0.5
    f, ax = np.radians((72 if MEDIO else GIRO / 2 - 7) + 14 * s), np.radians(-24 + 12 * s)       # giro alrededor del motor y hacia la entrada o la salida
    v = np.array([np.sin(ax), np.cos(ax) * np.cos(f), np.cos(ax) * np.sin(f)])
    vista.CameraFocalPoint = [cx, 0.0, 0.0]
    vista.CameraPosition = [cx + dist * v[0], dist * v[1], dist * v[2]]
    # arriba en pantalla: entre los dos semiplanos, girado para que el corte quede de frente
    vista.CameraViewUp = [0.0, np.sin(f), -np.cos(f)]
    vista.CameraViewAngle = 30
    vista.CameraParallelProjection = 0
    SaveScreenshot(os.path.join(CARP, f"tmp_{i:04d}.png"), vista, ImageResolution=[W, H])
    os.replace(os.path.join(CARP, f"tmp_{i:04d}.png"), os.path.join(CARP, f"c_{i:04d}.png"))
    print(f"cuadro {i + 1}/{n}", flush=True)
