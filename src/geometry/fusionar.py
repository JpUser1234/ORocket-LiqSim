"""Fusiona los cuerpos de un STEP en un proceso aparte, para poder cortarlo si no termina.

    python src/geometry/fusionar.py modelo.step limite_s

La fusión es una operación booleana de OpenCASCADE: busca la curva de corte entre cada par de caras cercanas. Entre
planos y cilindros es inmediato. Entre dos roscas modeladas (hélices B-spline casi paralelas, separadas por el juego
de la rosca) puede no terminar nunca, y gmsh no se puede interrumpir desde dentro.

Escribe al lado del STEP uno de estos dos archivos:
    <nombre>_fusionado.brep       los cuerpos unidos en el menor número posible de sólidos
    <nombre>_sin_fusionar.brep    los cuerpos tal como vienen (si se acaba el tiempo)
"""
import pathlib
import signal
import subprocess
import sys

AQUI = pathlib.Path(__file__).resolve().parent


def rutas(step):
    step = pathlib.Path(step)
    return step.with_name(step.stem + "_fusionado.brep"), step.with_name(step.stem + "_sin_fusionar.brep")


def preparado(step):
    """El archivo que hay que leer en lugar del STEP: el ya fusionado, el que no se pudo fusionar, o el propio STEP."""
    step = pathlib.Path(step)
    for f in rutas(step):
        if f.exists() and f.stat().st_mtime >= step.stat().st_mtime:
            return f
    return step


def fusionar(step, limite_s, al_empezar=None):
    """Devuelve el archivo que hay que leer. No repite el trabajo si ya se hizo con este STEP.
    al_empezar(pid): con ese pid, quien llama puede acabar antes (SIGALRM hace lo mismo que el límite de tiempo)."""
    f = preparado(step)
    if f != pathlib.Path(step):
        return f
    for r in rutas(step):
        r.unlink(missing_ok=True)
    p = subprocess.Popen([sys.executable, str(AQUI / "fusionar.py"), str(step), str(limite_s)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True)
    if al_empezar:
        al_empezar(p.pid)
    try:
        _, err = p.communicate(timeout=limite_s + 60)          # el límite cuenta desde que terminó de leer el archivo
        if p.returncode not in (0, -signal.SIGALRM):
            print(err[-2000:], file=sys.stderr)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
    return preparado(step)


def main():
    step, limite = pathlib.Path(sys.argv[1]), int(float(sys.argv[2]))
    import gmsh
    fus, sin = rutas(step)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-4)
    gmsh.option.setNumber("Geometry.OCCParallel", 1)
    gmsh.model.occ.importShapes(str(step))
    gmsh.model.occ.synchronize()
    gmsh.write(str(sin))
    vols = gmsh.model.getEntities(3)
    signal.alarm(limite)          # sin manejador: corta el proceso aunque gmsh esté dentro de su código C++
    gmsh.model.occ.fuse(vols[:1], vols[1:])
    gmsh.model.occ.synchronize()
    signal.alarm(0)
    tmp = fus.with_name("_" + fus.name)
    gmsh.write(str(tmp))
    tmp.replace(fus)
    sin.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
