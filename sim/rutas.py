"""Rutas del proyecto, en un solo lugar (funcionan desde cualquier carpeta de trabajo).

  RAIZ/sim/         scripts de simulación térmica y render
  RAIZ/combustion/  CFD (JAX) y sus gráficas
  RAIZ/resultados/  datos (npz, msh, json, csv) y cuadros intermedios del render
  RAIZ/renders/     lo que se mira: Pic/ figuras, 2D/ videos del corte 2D, 3D/ videos de ParaView,
                    geometria/ vistas del CAD
"""
import os
import sys

SIM = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(SIM)
COMB = os.path.join(RAIZ, "combustion")
RES = os.path.join(RAIZ, "resultados")
REN = os.path.join(RAIZ, "renders")
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)          # para `import entradas`
os.makedirs(RES, exist_ok=True)
os.makedirs(REN, exist_ok=True)


def res(*p):
    return os.path.join(RES, *p)


def _en(carpeta, nombre):
    os.makedirs(os.path.join(REN, carpeta), exist_ok=True)
    return os.path.join(REN, carpeta, nombre)


def fig(nombre):
    """Figura fija (.png)."""
    return _en("Pic", nombre)


def video2d(nombre):
    """Video dibujado con matplotlib sobre el corte 2D."""
    return _en("2D", nombre)


def video3d(nombre):
    """Video renderizado con ParaView."""
    return _en("3D", nombre)
