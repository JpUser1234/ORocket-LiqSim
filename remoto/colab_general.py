"""Cuaderno de Colab para la geometría importada: un solo archivo .ipynb con el código y la malla dentro.

    python remoto/colab_general.py --proyecto proyectos/X --opciones '{"dim":3,"t_fin_ms":0.5}'

En Colab: Archivo → Subir cuaderno, elegir GPU T4 y «Ejecutar todo». Guarda en Drive cada pocos minutos, así que si la sesión
se corta basta con volver a ejecutar todo: sigue desde el último estado. La última celda descarga resultados_<nombre>.zip, que el
programa recibe con «Traer resultados» (ventana Ejecutar → Colab).
"""
import argparse
import base64
import hashlib
import io
import json
import pathlib
import re
import shutil
import sys
import zipfile

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(1, str(AQUI.parent))
import paquete as P  # noqa: E402
from programa.idioma import T, TM  # noqa: E402

VERSION_JAX = "0.12.1"
LIMITE_MB = 15                    # Colab no acepta cuadernos de más de unos 20 MB

INTRO = """# CFD · {nombre} en Colab

{resumen}

1. *Entorno de ejecución → Cambiar tipo de entorno → **GPU T4***.
2. *Entorno de ejecución → **Ejecutar todo***. Pide permiso para guardar en tu Drive.
3. Al terminar se descarga `resultados_{nombre}.zip`: en el programa, *Ejecutar → Colab → Traer resultados*.

Si la sesión se corta (la gratuita dura unas 12 h como mucho), vuelve a *Ejecutar todo*: sigue desde el último estado guardado."""

C_DRIVE = """# 1) Drive y paquete (el código y la malla vienen dentro de este cuaderno)
import base64, glob, io, json, os, shutil, sys, time, zipfile
from google.colab import drive
drive.mount("/content/drive")
CORRIDA = {corrida!r}
OPCIONES = json.loads({opciones!r})
HORAS = 11.5                       # se detiene solo antes de que Colab corte
BASE, GUARDADO = "/content/" + CORRIDA, "/content/drive/MyDrive/motor_cfd/" + CORRIDA
os.makedirs(GUARDADO, exist_ok=True)
if not os.path.exists(BASE):
    if glob.glob(GUARDADO + "/proyecto/*/estado_final.npz"):
        shutil.copytree(GUARDADO, BASE); print("Se sigue desde lo guardado en Drive")
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAQUETE))).extractall(BASE)
"""

C_JAX = """# 2) JAX en la GPU. Colab trae su propio plugin CUDA; dos versiones a la vez hacen fallar a JAX, así que se quitan todos y se pone uno.
import subprocess
pip = [sys.executable, "-m", "pip"]
viejos = [l.split("==")[0] for l in subprocess.run(pip + ["freeze"], capture_output=True, text=True).stdout.split() if l.lower().startswith(("jax-cuda", "jax_cuda"))]
if viejos:
    subprocess.run(pip + ["uninstall", "-y", "-q"] + viejos, check=True)
subprocess.run(pip + ["install", "-q", "jax[cuda12]=={jax}"], check=True)
print(subprocess.run([sys.executable, "-c", "import jax; print(jax.__version__, jax.devices())"], capture_output=True, text=True, env=dict(os.environ, JAX_PLATFORMS="cuda")).stdout or "SIN GPU: cambia el tipo de entorno")
"""

C_CORRER = """# 3) La corrida. Cada cuadro se copia a Drive.
os.environ["JAX_PLATFORMS"] = "cuda"
sys.path.insert(0, BASE + "/codigo")
import remoto_paquete as P

def persistir():
    # Drive falla a ratos: se copia solo lo nuevo y, si falla, se reintenta en el siguiente cuadro
    for r, _, fs in os.walk(BASE):
        for f in fs:
            a = os.path.join(r, f); b = os.path.join(GUARDADO, os.path.relpath(a, BASE))
            if "_tmp" in f or f.endswith((".tmp", ".pyc")): continue
            try:
                if not os.path.exists(b) or os.path.getmtime(b) < os.path.getmtime(a):
                    os.makedirs(os.path.dirname(b), exist_ok=True); shutil.copyfile(a, b)
            except OSError as e:
                print("Drive no respondió, se reintenta:", e)

cuenta = BASE + "/cuenta.json"
if os.path.exists(cuenta):          # las horas cuentan por sesión
    c = json.load(open(cuenta)); c["seg"] = 0.0; json.dump(c, open(cuenta, "w"))
R = P.correr_en(BASE, OPCIONES, HORAS * 3600, persistir)
print("FIN:", R["fin"], "·", round(R["seg"] / 60, 1), "min")
"""

C_BAJAR = """# 4) Descargar los resultados (también quedan en Drive)
from google.colab import files
sal = {salida!r}
nombre = "/content/resultados_" + CORRIDA + ".zip"
with zipfile.ZipFile(nombre, "w", zipfile.ZIP_STORED) as z:
    for f in sorted(glob.glob(BASE + "/proyecto/" + sal + "/**", recursive=True)):
        if os.path.isfile(f) and "_tmp" not in f:
            z.write(f, sal + "/" + os.path.relpath(f, BASE + "/proyecto/" + sal))
print(round(os.path.getsize(nombre) / 1e6, 1), "MB"); files.download(nombre)
"""


# lo que lee una persona dentro del código del cuaderno; en inglés se cambia por su traducción
FRASES = ["Drive y paquete (el código y la malla vienen dentro de este cuaderno)", "se detiene solo antes de que Colab corte", "Se sigue desde lo guardado en Drive",
          "JAX en la GPU. Colab trae su propio plugin CUDA; dos versiones a la vez hacen fallar a JAX, así que se quitan todos y se pone uno.",
          "SIN GPU: cambia el tipo de entorno", "La corrida. Cada cuadro se copia a Drive.", "Drive falla a ratos: se copia solo lo nuevo y, si falla, se reintenta en el siguiente cuadro",
          "Drive no respondió, se reintenta:", "las horas cuentan por sesión", "FIN:", "Descargar los resultados (también quedan en Drive)", "Datos del proyecto (no hace falta mirar aquí)"]


def _idioma(txt):
    for f in FRASES:
        txt = txt.replace(f, T(f))
    return txt


def celda(tipo, txt):
    txt = _idioma(txt)
    c = dict(cell_type=tipo, metadata={}, source=txt.splitlines(True))
    return dict(c, execution_count=None, outputs=[]) if tipo == "code" else c


def armar(carpeta, o):
    carpeta = pathlib.Path(carpeta).resolve()
    dim = P.clave(o.get("dim", 3))
    caso = P.CASOS[dim]
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for local, remoto in P.archivos(carpeta, dim):
            z.write(local, remoto)
    datos = b.getvalue()
    mb = len(datos) * 4 / 3 / 1e6
    if mb > LIMITE_MB:
        raise SystemExit(f"la malla pesa {mb:.0f} MB y Colab no acepta cuadernos tan grandes: usa un h más grande o Modal")
    nombre = re.sub(r"[^\w-]", "_", carpeta.name)
    # la huella incluye todo lo que define la corrida: otro ajuste o malla no se mezcla con lo guardado en Drive
    cont = hashlib.md5(json.dumps(o, sort_keys=True).encode())
    for local, _ in P.archivos(carpeta, dim):
        cont.update(pathlib.Path(local).read_bytes())
    corrida = f"{nombre}_{cont.hexdigest()[:8]}"
    M = json.loads((carpeta / f"{caso['malla']}.json").read_text())
    resumen = f"{TM(caso['n'])} · {TM('{:,} celdas de gas'.format(M['fluido']))} · h {M['h']} mm · {o.get('t_fin_ms', 1.0)} ms · O/F {o.get('of', '')} · float{o.get('precision', 64) if dim != '2d' else 64}"
    pq = base64.b64encode(datos).decode()
    nb = dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator="GPU", colab=dict(gpuType="T4", provenance=[]), kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")),
              cells=[celda("markdown", T(INTRO).format(nombre=nombre, resumen=resumen)),
                     dict(celda("code", "#@title 0) Datos del proyecto (no hace falta mirar aquí)\n"), source=[_idioma("#@title 0) Datos del proyecto (no hace falta mirar aquí)\n"), "PAQUETE = \"" + pq + "\"\n"]),
                     celda("code", C_DRIVE.format(corrida=corrida, opciones=json.dumps(o))), celda("code", C_JAX.format(jax=VERSION_JAX)),
                     celda("code", C_CORRER), celda("code", C_BAJAR.format(salida=caso["sal"]))])
    nb["cells"][1]["metadata"] = dict(cellView="form")
    f = carpeta / "colab" / f"CFD_{nombre}_{'cuna' if dim == 'cuna' else caso['n']}.ipynb"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(nb, ensure_ascii=False))
    return dict(archivo=str(f), mb=round(f.stat().st_size / 1e6, 1), corrida=corrida)


PERMITIDO = re.compile(r"^(cfd3d|cfdcuna|cfd)/(serie\.json|estado_final\.npz|malla\.npz|gas_seccion\.json|vivo_[TpMYG]\.png|campos/f_\d{4}\.npz)$")


def traer(carpeta, datos):
    """Pone en el proyecto el zip que descargó el cuaderno (su ruta o sus bytes). Solo acepta los archivos que escribe el solver."""
    carpeta = pathlib.Path(carpeta).resolve()
    try:
        z = zipfile.ZipFile(io.BytesIO(datos) if isinstance(datos, bytes) else datos)
    except zipfile.BadZipFile:
        raise ValueError("ese archivo no es un .zip de resultados")
    L = [n for n in z.namelist() if PERMITIDO.match(n)]
    s = {n.split("/")[0] for n in L}
    if len(s) != 1 or f"{next(iter(s))}/serie.json" not in L:
        raise ValueError("el .zip no trae una corrida (falta serie.json)")
    s = s.pop()
    S = json.loads(z.read(f"{s}/serie.json"))
    n = len(S["serie"]["t_ms"])
    faltan = [k for k in range(n) if f"{s}/campos/f_{k:04d}.npz" not in L]
    if faltan:
        raise ValueError(f"al .zip le faltan {len(faltan)} de {n} cuadros")
    dim = next(k for k, c in P.CASOS.items() if c["sal"] == s)
    malla = carpeta / f"{P.CASOS[dim]['malla']}.json"
    if not malla.exists():                                     # sin ella no hay cómo saber si la corrida es de este motor
        raise ValueError(f"es una corrida {P.CASOS[dim]['n']} y este proyecto no tiene malla {P.CASOS[dim]['n']}: revisa que sea el proyecto correcto")
    if json.loads(malla.read_text())["fluido"] != S["info"].get("celdas_malla", S["info"]["celdas"]):      # si la malla sigue al flujo, celdas cambia
        raise ValueError(f"esos resultados son de otra malla ({S['info']['celdas']:,} celdas): no corresponden a la malla {P.CASOS[dim]['n']} de este proyecto")
    sal = carpeta / s
    (sal / "campos").mkdir(parents=True, exist_ok=True)
    for f in (sal / "campos").glob("*.npz"):
        f.unlink()
    for x in ("estado_final.npz", "malla.npz", "gas_seccion.json", "gas_superficie.npz", "volumen_final.npz", "volumen_final.error"):
        (sal / x).unlink(missing_ok=True)
    for x in L:
        with z.open(x) as a, open(carpeta / x, "wb") as b:
            shutil.copyfileobj(a, b, 1 << 20)
    P.poner_superficie(carpeta, sal)
    return dict(dim=dim, cuadros=n, t_ms=S["serie"]["t_ms"][-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proyecto", required=True)
    ap.add_argument("--opciones", default="{}")
    a = ap.parse_args()
    print(json.dumps(armar(a.proyecto, json.loads(a.opciones)), ensure_ascii=False))
