"""Rutas del proyecto, en un solo lugar (funcionan desde cualquier carpeta de trabajo).

  RAIZ/src/sim/            scripts de simulación térmica y render
  RAIZ/src/combustion/     CFD (JAX) y sus gráficas
  RAIZ/results/            datos (npz, msh, json, csv) y cuadros intermedios del render
  RAIZ/renders/            lo que se mira: 2D/ videos del corte 2D, 3D/ videos de ParaView, geometry/ vistas del CAD
  RAIZ/docs/images/study/  las figuras de docs/NOTAS_TECNICAS.md
"""
import os
import sys

SIM = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(SIM)
RAIZ = os.path.dirname(SRC)
COMB = os.path.join(SRC, "combustion")
RES = os.path.join(RAIZ, "results")
REN = os.path.join(RAIZ, "renders")
FIG = os.path.join(RAIZ, "docs", "images", "study")
if SRC not in sys.path:
    sys.path.insert(0, SRC)           # para `import entradas`
os.makedirs(RES, exist_ok=True)
os.makedirs(REN, exist_ok=True)


def res(*p):
    return os.path.join(RES, *p)


def _en(carpeta, nombre):
    os.makedirs(os.path.join(REN, carpeta), exist_ok=True)
    return os.path.join(REN, carpeta, nombre)


def fig(nombre):
    """Figura fija (.png)."""
    os.makedirs(FIG, exist_ok=True)
    return os.path.join(FIG, nombre)


def video2d(nombre):
    """Video dibujado con matplotlib sobre el corte 2D."""
    return _en("2D", nombre)


def video3d(nombre):
    """Video renderizado con ParaView."""
    return _en("3D", nombre)
