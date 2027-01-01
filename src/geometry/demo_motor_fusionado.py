"""Archivo de prueba: las 4 piezas del Mojave Sphinx en UN solo STEP, fusionadas en un sólido.

Solo sirve para probar el flujo genérico (src/geometry/modelo.py) con un motor "como lo subiría un usuario":
un único archivo, sin nombres de piezas. Usa el ensamble por contacto de leer_step.py para colocar las
piezas una sola vez; el programa nunca vuelve a mirar las piezas sueltas.
"""
import pathlib
import sys

import gmsh
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import leer_step as L  # noqa: E402

DEST = L.RAIZ / "cad" / "demo" / "motor_demo_fusionado.step"


def main():
    _, piezas = L.analizar()
    L._ini()
    gmsh.model.add("fusion")
    gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-4)
    vols = []
    for p in piezas:
        o = np.array(p["eje"]["punto"]); a = np.array(p["eje"]["dir"])
        e1 = np.array(p["eje"]["e1"]); e2 = np.array(p["eje"]["e2"])
        R = np.vstack([e1, e2, a])                        # filas: ejes del marco del motor
        t = -R @ o + np.array([0.0, 0.0, p["dz"]])
        v = gmsh.model.occ.importShapes(str(p["ruta"]))
        v = [d for d in v if d[0] == 3]
        # giro rígido + traslación (affineTransform convertiría las superficies en B-splines)
        rv = Rotation.from_matrix(R).as_rotvec()
        ang = float(np.linalg.norm(rv))
        if ang > 1e-12:
            gmsh.model.occ.rotate(v, 0, 0, 0, *(rv / ang), ang)
        gmsh.model.occ.translate(v, *t)
        vols += v
    out, _ = gmsh.model.occ.fuse(vols[:1], vols[1:])
    gmsh.model.occ.synchronize()
    print("volúmenes tras fusionar:", gmsh.model.getEntities(3), "caras:", len(gmsh.model.getEntities(2)))
    DEST.parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(DEST))
    print("escrito", DEST, DEST.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
