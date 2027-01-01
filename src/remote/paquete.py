"""Qué hay que llevar a otra computadora para correr el CFD general de un proyecto del programa (Modal o Colab).

El código viaja con cada corrida, no con el servicio: así la corrida usa exactamente lo que había en la laptop al lanzarla,
y queda guardado junto a sus resultados. Este mismo archivo viaja también (codigo/remoto_paquete.py) y allá corre correr_en().
"""
import json
import os
import pathlib
import queue
import shutil
import subprocess
import sys
import threading
import time

SRC = pathlib.Path(__file__).resolve().parents[1]
RAIZ = SRC.parent
# rutas dentro de src/; en el paquete quedan igual, dentro de codigo/
CODIGO = ["entradas.py", "combustion/cfd_general.py", "combustion/cfd_general_3d.py", "combustion/cuadros.py", "combustion/compilado.py", "combustion/cfd_arbol.py", "combustion/arbol.py", "combustion/malla_cuna.py", "combustion/gotas.py", "combustion/equilibrio.py",
          "combustion/termo_nasa7.json", "combustion/propelentes.json", "app/__init__.py", "app/trabajos.py"]
OPCIONALES = ["reacciones_usuario.json"]             # reacciones añadidas desde la interfaz
DATOS_OPC = ["pared_T.npz"]                          # temperatura de la pared, si algún grupo está acoplado al térmico
# Las tres corridas: qué malla leen, dónde dejan los resultados y quién las resuelve. n: cómo se llaman; en: cómo se mallan
CASOS = {"2d": dict(n="2D", en="en 2D", malla="malla_2d", sal="cfd", solver="cfd_general.py", extra=[]),
         "3d": dict(n="3D", en="en 3D", malla="malla_3d", sal="cfd3d", solver="cfd_general_3d.py", extra=[]),
         "cuna": dict(n="cuña", en="la cuña", malla="malla_cuna", sal="cfdcuna", solver="cfd_general_3d.py", extra=["--cuna"])}


def clave(dim):
    """La interfaz manda 2, 3 o "cuna"."""
    k = {"2": "2d", "3": "3d"}.get(str(dim), str(dim))
    if k not in CASOS:
        raise ValueError(f"no existe la corrida «{dim}»")
    return k


def archivos(carpeta, dim, continuar=False):
    """[(ruta local, ruta dentro del paquete)]: código en codigo/, el proyecto en proyecto/."""
    carpeta, caso = pathlib.Path(carpeta), CASOS[clave(dim)]
    out = [(SRC / f, f"codigo/{f}") for f in CODIGO] + [(RAIZ / f, f"codigo/{f}") for f in OPCIONALES if (RAIZ / f).exists()]
    out += [(pathlib.Path(__file__).resolve(), "codigo/remoto_paquete.py")]
    out += [(carpeta / f, f"proyecto/{f}") for f in ("proyecto.json", "gas_seccion.json", caso["malla"] + ".npz", caso["malla"] + ".json")] + [(carpeta / f, f"proyecto/{f}") for f in DATOS_OPC if (carpeta / f).exists()]
    if continuar:
        s = caso["sal"]
        out += [(carpeta / s / f, f"proyecto/{s}/{f}") for f in ("estado_final.npz", "serie.json")]
        if (carpeta / s / "malla.npz").exists():         # adaptativa: la malla del último instante, que ya no es la del CAD
            out += [(carpeta / s / "malla.npz", f"proyecto/{s}/malla.npz")]
    falta = [str(a) for a, _ in out if not a.exists()]
    if falta:
        raise SystemExit("falta " + ", ".join(falta))
    return out


def poner_superficie(carpeta, sal):
    """La superficie del gas no viaja: al traer los resultados se copia la del proyecto, que es de la que salió la malla."""
    f = pathlib.Path(carpeta) / "gas_superficie.npz"
    if f.exists() and not (sal / f.name).exists():
        shutil.copyfile(f, sal / f.name)


def opciones_solver(o, continuar=False, t_fin_ms=None):
    """Argumentos de cfd_general(_3d).py a partir de las opciones de la interfaz."""
    cmd = []
    for k in ("dt_guardar_ms", "cfl", "tau_ms", "of", "p_ini_psi", "d_turb"):
        if o.get(k) not in (None, ""):
            cmd += ["--" + k.replace("_", "-"), str(float(o[k]))]
    cmd += ["--t-fin-ms", str(float(t_fin_ms if t_fin_ms is not None else o.get("t_fin_ms", 1.0)))]
    if o.get("reaccion"):
        cmd += ["--reaccion", str(o["reaccion"])]
    if float(o.get("parar_regimen") or 0) > 0:
        cmd += ["--parar-regimen", str(float(o["parar_regimen"]))]
    if o.get("inicial") in ("camara", "aire"):
        cmd += ["--inicial", o["inicial"]]
    k = clave(o.get("dim", 3))
    cmd += CASOS[k]["extra"]
    if k == "3d" and float(o.get("seguir") or 0) > 0:
        cmd += ["--seguir", str(float(o["seguir"]))]
    if k != "2d" and str(o.get("precision", "64")) == "32":
        cmd += ["--precision", "32"]
    if k != "2d" and o.get("volumen") is not None:
        cmd += ["--volumen", str(int(bool(o["volumen"])))]
    if continuar:
        cmd += ["--continuar"]
    return cmd


# =================================================================================================== en la otra computadora
def correr_en(base, o, tope_s, persistir=lambda: None, aviso=print):
    """Corre la corrida guardada en `base` (carpeta con codigo/ y proyecto/). `o`: opciones de la interfaz.
    Devuelve dict(fin='ok'|'tope'|'error'|'banco', ...). Se puede volver a llamar: sigue desde el último estado guardado."""
    base = pathlib.Path(base)
    caso = CASOS[clave(o.get("dim", 3))]
    sal = base / "proyecto" / caso["sal"]
    solver = base / "codigo" / "combustion" / caso["solver"]
    cuenta = base / "cuenta.json"                              # segundos usados en total, con los reintentos
    C = json.loads(cuenta.read_text()) if cuenta.exists() else dict(seg=0.0, intentos=0, t0_sim=None)
    C["intentos"] += 1
    t_ini, previo = time.time(), C["seg"]
    usados = lambda: previo + time.time() - t_ini

    def anotar(**k):
        C.update(seg=round(usados(), 1), **k)
        cuenta.write_text(json.dumps(C))

    estado = sal / "estado_final.npz"
    t_hecho = 0.0
    if estado.exists():
        import numpy as np
        t_hecho = float(np.load(estado)["t"]) * 1e3
    if C["t0_sim"] is None:                                    # primer intento: de dónde parte esta corrida
        C["t0_sim"] = t_hecho if o.get("continuar") else 0.0
    falta = C["t0_sim"] + float(o.get("t_fin_ms", 1.0)) - t_hecho
    seguir_de = bool(o.get("continuar") or C["intentos"] > 1) and estado.exists()
    if not seguir_de:
        falta = float(o.get("t_fin_ms", 1.0))
    if falta <= 1e-9 and not o.get("banco"):
        anotar(fin="ok")
        persistir()
        return dict(fin="ok", seg=C["seg"])
    cmd = [sys.executable, "-u", str(solver), "--proyecto", str(base / "proyecto")] + opciones_solver(o, seguir_de, falta)
    if o.get("banco"):
        cmd += ["--banco", str(int(o["banco"]))]
    prog = base / "progreso.json"
    log = open(base / "salida.log", "a")
    log.write(f"--- intento {C['intentos']} · {'sigue desde %.4f ms' % t_hecho if seguir_de else 'desde el principio'}\n")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(base), env=dict(os.environ, PROGRESO=str(prog), PYTHONUNBUFFERED="1"))
    cola = queue.Queue()
    lector = threading.Thread(target=lambda: [cola.put(x) for x in p.stdout], daemon=True)
    lector.start()
    fin, t_pers, ultimas = None, time.time(), []
    while True:
        while not cola.empty():
            l = cola.get().rstrip("\n")
            aviso(l)
            log.write(l + "\n")
            ultimas = (ultimas + [l])[-12:]
            if l.startswith("t ") or l.startswith("banco:"):
                t_pers = 0.0                                   # hay un cuadro nuevo: a guardarlo ya
        if usados() > tope_s and fin is None:
            fin = "tope"
            p.terminate()
        if time.time() - t_pers > 15:
            log.flush()
            anotar(ultimas=ultimas)
            persistir()
            t_pers = time.time()
        if not lector.is_alive() and p.poll() is not None and cola.empty():
            break
        time.sleep(0.2)
    log.close()
    rc = p.returncode
    if fin is None:
        fin = ("banco" if o.get("banco") else "ok") if rc == 0 else "error"
    anotar(fin=fin, rc=rc, ultimas=ultimas)
    persistir()
    return dict(fin=fin, seg=C["seg"], ultimas=ultimas)
