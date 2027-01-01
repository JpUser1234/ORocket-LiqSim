"""Arma results/motor_cfd.zip: lo mínimo para correr el 3D de vuelta completa (cfd_3d.py) en Google Colab.

Contenido (~20 MB):
  src/entradas.py, src/combustion/{cfd_axi,cfd_cuna,cfd_3d,equilibrio}.py, termo_nasa7.json, docs/PLAN_3D_REAL.md
  results/cfd_cuna/reinicio.npz   estado de la cuña desde el que arranca el 3D (el que haya ahora)
  results/cfd_pluma.npz           SOLO el último instante del 2D (lo usa `--pruebas`); el original pesa 260 MB

Volver a correrlo, y subir el zip de nuevo, cuando cambie el código, entradas.py o el estado de la cuña.
Uso:  python src/remote/empaquetar.py
"""
import io
import json
import os
import zipfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SRC)
SALIDA = os.path.join(RAIZ, "results", "motor_cfd.zip")

CODIGO = ["src/entradas.py", "src/combustion/cfd_axi.py", "src/combustion/cfd_cuna.py", "src/combustion/cfd_3d.py",
          "src/combustion/equilibrio.py", "src/combustion/termo_nasa7.json", "src/combustion/propelentes.json", "docs/PLAN_3D_REAL.md"]


def npz_bytes(**arrs):
    b = io.BytesIO()
    np.savez_compressed(b, **arrs)
    return b.getvalue()


def main():
    rein = np.load(os.path.join(RAIZ, "results", "cfd_cuna", "reinicio.npz"))
    rein = {k: rein[k] for k in rein.files}      # si la cuña lo está escribiendo, esto falla en vez de copiar basura
    assert np.isfinite(rein["UI"]).all() and np.isfinite(rein["UE"]).all(), "reinicio de la cuña con NaN"
    t_cuna = float(rein["t"]) * 1e3
    # el reinicio viaja sin su malla.npz: se le añaden el gas y los nodos para que cfd_3d.py pueda comprobarlos
    mal = np.load(os.path.join(RAIZ, "results", "cfd_cuna", "malla.npz"))
    gas = json.loads(str(mal["meta"]))["gas"]
    rein.update(gas=json.dumps(gas), **{k: mal[k] for k in ("x_nodos", "r_nodos", "x_nodos_E", "r_nodos_E")})

    d = np.load(os.path.join(RAIZ, "results", "cfd_pluma.npz"))
    pluma = {k: d[k] for k in d.files}
    for k in ("W_I", "W_E", "tiempos"):
        pluma[k] = pluma[k][-1:]

    with zipfile.ZipFile(SALIDA, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODIGO:
            z.write(os.path.join(RAIZ, f), "motor_cfd/" + f)
        z.writestr("motor_cfd/results/cfd_cuna/reinicio.npz", npz_bytes(**rein))
        z.writestr("motor_cfd/results/cfd_pluma.npz", npz_bytes(**pluma))
        z.writestr("motor_cfd/ESTADO.txt", f"cuña en t = {t_cuna:.3f} ms, O/F {gas['of']:g}, Tc {gas['Tc']:.0f} K\n")
    print(f"{SALIDA}: {os.path.getsize(SALIDA) / 1e6:.1f} MB, cuña en t = {t_cuna:.3f} ms")


if __name__ == "__main__":
    main()
