"""Celdas de una cuña de 360°/k alrededor del eje: cómo se numeran, quién es vecina de quién y cuánto miden.

La usan el mallador (programa/mallador.py --tipo cuna) y el solver (cfd_general_3d.py --cuna). Solo numpy.

Celda (i, j, q): i a lo largo del eje, j el anillo (r de j·h a (j+1)·h) y q el ángulo. En s y en r miden h.

Por qué cada anillo tiene su propio número de celdas en θ
    Si todos los anillos se partieran en el mismo número de ángulos, junto al eje las celdas serían astillas: miden r·Δθ, que
    tiende a cero con r, y el paso de tiempo Δt = CFL·(lado)/(|u| + c) se iría a cero con ellas. Aquí cada anillo lleva las que
    hagan falta para que r·Δθ ≈ h: el número se duplica cada vez que el radio se duplica (1, 2, 4, 8…). Donde cambia, una celda
    de adentro toca a dos de afuera: la cara se parte en dos y lo que sale de una entra en las otras. No se pierde nada.

Por qué la cuña vale por el motor entero
    Si al girar 360°/k todo queda igual, el gas que sale por un lado de la cuña es el mismo que entra por el otro. En la malla
    eso es solo decir que la vecina de la última celda de cada anillo es la primera: q da la vuelta, módulo n.
"""
import math

import numpy as np


def anillos(nr, ang):
    """Celdas en θ de cada anillo: la potencia de 2 que deja el arco r·Δθ más cerca de h, sin saltarse ninguna."""
    n = []
    for j in range(nr):
        q = 2 ** max(0, round(math.log2((j + 0.5) * ang)))
        n.append(q if not n else min(max(q, n[-1]), 2 * n[-1]))
    return np.array(n)


def validas(nx, nth):
    """(nx, nr, nt): qué huecos de la rejilla densa son celdas (los anillos de adentro usan menos)."""
    nt = int(nth.max())
    return np.broadcast_to(np.arange(nt)[None, None] < nth[None, :, None], (nx, len(nth), nt))


def vecinos(num, nth):
    """Para cada dirección (s, r, θ), las celdas (L, R) a los dos lados de cada cara; −1 = no es gas.
    s: caras (nx+1, nr, nt). r: la cara (i, j, q) es la de adentro de la celda (i, j, q). θ: la cara entre q − 1 y q."""
    nx, nr, nt = num.shape
    Ls, Rs = np.full((nx + 1, nr, nt), -1, num.dtype), np.full((nx + 1, nr, nt), -1, num.dtype)
    Ls[1:], Rs[:-1] = num, num
    Lr, Lt = np.full_like(num, -1), np.full_like(num, -1)
    for j, n in enumerate(nth):
        q = np.arange(n)
        if j:
            Lr[:, j, :n] = num[:, j - 1, q // (n // nth[j - 1])]
        Lt[:, j, :n] = num[:, j, (q - 1) % n]
    return [(Ls, Rs), (Lr, num), (Lt, num)]


def medidas(ijk, nth, h, ang):
    """Radio del centro, ancho en θ (rad) y volumen de cada celda."""
    r = (ijk[:, 1] + 0.5) * h
    dth = ang / nth[ijk[:, 1]]
    return r, dth, r * h * h * dth


def caras(d, fijk, nth, h, ang):
    """Centro (s, r, θ) relativo al inicio de la rejilla y área de las caras de índice fijk en la dirección d.
    Área: en s, un trozo de anillo r·Δθ·h; en r, un trozo de cilindro r·Δθ·h con el r de la cara; en θ, un cuadrado h²."""
    i, j, q = fijk.T
    dth = ang / nth[j]
    s = (i + (0.0 if d == 0 else 0.5)) * h
    r = (j + (0.0 if d == 1 else 0.5)) * h
    th = (q + (0.0 if d == 2 else 0.5)) * dth
    return s, r, th, np.full(len(i), h * h) if d == 2 else r * dth * h


def buscar(num, nth, s0, h, ang, th0, s, y, z):
    """Número de celda en los puntos (s, y, z) de cualquier lugar de la vuelta: se gira hasta caer en la cuña."""
    nx, nr, _ = num.shape
    i, j = np.floor((s - s0) / h).astype(int), np.floor(np.hypot(y, z) / h).astype(int)
    ok = (i >= 0) & (i < nx) & (j < nr)
    i, j = np.where(ok, i, 0), np.where(ok, j, 0)
    q = np.minimum((np.mod(np.arctan2(z, y) - th0, ang) / ang * nth[j]).astype(int), nth[j] - 1)
    return np.where(ok, num[i, j, q], -1)
