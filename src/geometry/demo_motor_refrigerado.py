"""STEP de prueba: un motor pequeño con camisa de refrigeración, para probar los canales con líquido (src/sim/refrigeracion.py).

    python src/geometry/demo_motor_refrigerado.py      →  cad/demo/motor_refrigerado.step

Un solo sólido. La pared caliente mide 2 mm; detrás hay una camisa de 1.5 mm que sigue la forma de la tobera; el líquido entra por una boquilla
cerca de la boca y sale por otra junto al inyector (al revés que el gas: así el líquido más frío pasa por donde más calor hay). El inyector son dos
agujeros rectos. No es un diseño: las medidas solo sirven para probar.
"""
import pathlib
import sys

import gmsh

RAIZ = pathlib.Path(__file__).resolve().parents[2]
DEST = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "cad" / "demo" / "motor_refrigerado.step"
GAS = [(0, 20), (80, 20), (100, 8), (104, 8), (128, 14)]          # (x, r) de la pared que toca el gas, mm
PARED, CAMISA, R_EXT = 2.0, 1.5, 32.0


def main():
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("m"); o = gmsh.model.occ

    def gira(pts):
        p = [o.addPoint(x, r, 0) for x, r in pts]
        c = o.addCurveLoop([o.addLine(p[i], p[(i + 1) % len(p)]) for i in range(len(p))])
        import math
        return [q for q in o.revolve([(2, o.addPlaneSurface([c]))], 0, 0, 0, 1, 0, 0, 2 * math.pi) if q[0] == 3]
    r = lambda x: next(a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]) for a, b in zip(GAS, GAS[1:]) if a[0] <= x <= b[0])
    cuerpo = [(3, o.addCylinder(-10, 0, 0, 138, 0, 0, R_EXT))]
    cuerpo += [(3, o.addCylinder(x, 0, 0, 0, 40, 0, 5.5)) for x in (12, 114)]
    cuerpo, _ = o.fuse(cuerpo[:1], cuerpo[1:])
    hueco = gira([(0, 0)] + GAS + [(128, 0)])
    xs = [6.0, 80, 100, 104, 120]
    dentro = [(x, r(x) + PARED) for x in xs]
    camisa = gira(dentro + [(x, q + CAMISA) for x, q in dentro[::-1]])
    agujeros = [(3, o.addCylinder(x, r(x) + PARED + 0.7, 0, 0, 40 - r(x) - PARED - 0.7, 0, 2.5)) for x in (12, 114)]
    agujeros += [(3, o.addCylinder(-10, y, 0, 10.5, 0, 0, d)) for y, d in ((0.0, 3.0), (11.0, 2.2))]
    out, _ = o.cut(cuerpo, hueco + camisa + agujeros)
    o.synchronize()
    print("sólidos:", len(out), "· caras:", len(gmsh.model.getEntities(2)), f"· {o.getMass(3, out[0][1]) / 1e3:.1f} cm³")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(DEST))
    print("escrito", DEST)


if __name__ == "__main__":
    main()
