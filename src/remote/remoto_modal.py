"""Corre el CFD 3D de vuelta completa (src/combustion/cfd_3d.py) en una GPU de Modal (modal.com), sin navegador.

Es la opción "automática" del equipo remoto: a diferencia de Colab gratis, se lanza, se sigue y se descarga
desde la terminal (y después desde la UI). El solver no cambia: este archivo solo empaqueta el código, sube
el estado de partida a un volumen de Modal y llama a cfd_3d.py dentro de un contenedor con GPU.

PREPARACIÓN (una vez, en tu terminal; las credenciales las maneja Modal, este archivo no las toca)
    pip install modal
    modal setup               # abre el navegador para iniciar sesión
    (Modal exige una tarjeta registrada para usar GPU, aunque se gasten solo los créditos gratis)

USO (desde la raíz del proyecto; M=modal)
    $M run src/remote/remoto_modal.py --accion subir          # sube el reinicio de la cuña y el 2D al volumen
    $M run src/remote/remoto_modal.py --accion pruebas        # 8 pruebas de puerta en la GPU (~min)
    $M run src/remote/remoto_modal.py --accion banco          # s/paso y h por ms simulado
    $M run --detach src/remote/remoto_modal.py --accion correr [--nuevo] [--t-fin-ms 2.0] [--dt-guardar-ms 0.025]
    $M run src/remote/remoto_modal.py --accion estado         # últimas líneas de diag.txt y nº de instantes
    $M run src/remote/remoto_modal.py --accion bajar          # copia los resultados a results/cfd_3d_modal/

    GPU: variable de entorno MOTOR_GPU (por defecto A100-40GB). P. ej.  MOTOR_GPU=H100 $M run ...
    --detach: la corrida sigue aunque cierres la terminal o apagues la laptop.

CORTES Y REINTENTOS
    Las GPU baratas de Modal pueden ser interrumpidas (preemption). La función se reintenta sola y, como
    cfd_3d.py guarda `reinicio.npz` en el volumen en cada instante, el reintento sigue desde ahí
    (--continuar) en vez de empezar de cero. `--nuevo` borra la corrida anterior del volumen.

O/F Y GEOMETRÍA
    Son las de entradas.py, que viaja con el código. El estado de la cuña lleva su gas y su malla, y cfd_3d.py se
    detiene si no coinciden: si cambias OF o GEOMETRIA hay que rehacer antes el 2D y la cuña, y volver a "subir".

COSTE MEDIDO (25-12-2026, A100-SXM4-40GB): 0.024 s/paso, ~8.5 min por ms simulado, 11.5× la T4 de Colab. La corrida
completa de 2 ms (81 instantes) tardó 993 s, ≈ 0.6 USD.
"""
import json
import os
import subprocess
import sys
import time

import modal

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SRC)

REMOTO = "/root/motor_cfd"           # código dentro del contenedor (RAIZ remota)
VOL = "/vol"                         # volumen persistente
ENTRADA = f"{VOL}/entrada"           # reinicio de la cuña + último instante del 2D
GPU = os.environ.get("MOTOR_GPU", "A100-40GB")
VERSION_JAX = "0.12.1"               # la misma que en la laptop

volumen = modal.Volume.from_name("motor-cfd", create_if_missing=True)

imagen = (
    modal.Image.debian_slim(python_version="3.12")
    # imagen limpia: un solo plugin CUDA (en Colab el choque entre dos plugins rompía JAX)
    .pip_install(f"jax[cuda12]=={VERSION_JAX}", "numpy")
    .env({"JAX_PLATFORMS": "cuda", "PYTHONUNBUFFERED": "1"})
    .add_local_file(os.path.join(SRC, "entradas.py"), f"{REMOTO}/src/entradas.py")
    .add_local_dir(os.path.join(SRC, "combustion"), f"{REMOTO}/src/combustion",
                   ignore=["__pycache__", "*.pyc", "*.npz", "*.mp4", "*.png"])
)

app = modal.App("motor-cfd-3d", image=imagen)


def _preparar_resultados():
    """cfd_3d.py busca el 2D en RAIZ/results/cfd_pluma.npz (solo para --pruebas): se enlaza al volumen."""
    os.makedirs(f"{REMOTO}/results", exist_ok=True)
    enlace = f"{REMOTO}/results/cfd_pluma.npz"
    if not os.path.exists(enlace):
        os.symlink(f"{ENTRADA}/cfd_pluma.npz", enlace)


def _ejecutar(args, al_guardar=None):
    """Corre cfd_3d.py, reenvía su salida y llama a `al_guardar` cada vez que escribe un instante."""
    p = subprocess.Popen([sys.executable, "-u", "cfd_3d.py", *args], cwd=f"{REMOTO}/src/combustion",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    divergio = origen_malo = False
    for linea in p.stdout:
        if "WARNING" in linea:
            continue
        print(linea, end="", flush=True)
        divergio |= "DIVERGIÓ" in linea
        origen_malo |= "se corrió a O/F" in linea or "no es la de esta corrida" in linea      # comprobar_origen
        if al_guardar and linea.lstrip().startswith("t ="):
            al_guardar()
    if p.wait() != 0:
        if divergio:
            # No se lanza excepción: Modal reintentaría desde el mismo reinicio y volvería a divergir
            # (pasó el 25-12-2026). Los reintentos son solo para cortes de la GPU.
            print("La solución divergió: no se reintenta. Revisar el último instante guardado.", flush=True)
            return False
        if origen_malo:
            print("El estado de la cuña no es el de esta corrida: no se reintenta (fallaría igual, pagando GPU).", flush=True)
            return False
        raise RuntimeError(f"cfd_3d.py terminó con código {p.returncode}")
    return True


@app.function(gpu=GPU, volumes={VOL: volumen}, timeout=30 * 60)
def probar(modo: str, nt: int):
    """--pruebas o --banco N en la GPU."""
    _preparar_resultados()
    args = ["--pruebas"] if modo == "pruebas" else ["--banco", "10"]
    _ejecutar(args + ["--nt", str(nt), "--desde", f"{ENTRADA}/reinicio_cuna.npz"])


@app.function(gpu=GPU, volumes={VOL: volumen}, timeout=24 * 3600,
              retries=modal.Retries(max_retries=5, initial_delay=10.0))
def correr(nt: int, t_fin_ms: float, dt_guardar_ms: float, nuevo: bool, id_corrida: str = ""):
    _preparar_resultados()
    salida = f"{VOL}/cfd_3d"
    os.makedirs(salida, exist_ok=True)
    marca = f"{salida}/.id_corrida"
    # --nuevo borra solo en el PRIMER intento de ESTA llamada: si Modal reintenta tras un corte, debe
    # continuar, no borrar. La marca guarda el id de la llamada (una marca vieja de una corrida detenida a
    # mano no debe impedir que una corrida nueva borre; pasó el 25-12-2026).
    ya = open(marca).read() if os.path.exists(marca) else ""
    if nuevo and ya != id_corrida:
        for f in os.listdir(salida):
            os.remove(os.path.join(salida, f))
        open(marca, "w").write(id_corrida)
        volumen.commit()
    continuar = os.path.exists(f"{salida}/reinicio.npz")
    print(("Continuando desde el reinicio del volumen" if continuar else "Arranque desde la cuña") +
          f" en {GPU}", flush=True)
    args = ["--nt", str(nt), "--t-fin-ms", str(t_fin_ms), "--dt-guardar-ms", str(dt_guardar_ms),
            "--salida", salida, "--desde", f"{ENTRADA}/reinicio_cuna.npz"] + (["--continuar"] if continuar else [])
    ok = _ejecutar(args, al_guardar=volumen.commit)   # cada instante queda persistido en el volumen
    if not ok:
        volumen.commit()
        return
    volumen.commit()


# ----------------------------------------------------------------------------- lado local
def _subir():
    import numpy as np
    rein = os.path.join(RAIZ, "results", "cfd_cuna", "reinicio.npz")
    d = np.load(rein)
    assert np.isfinite(d["UI"]).all() and np.isfinite(d["UE"]).all(), "reinicio de la cuña con NaN"
    # el reinicio viaja solo: se le añaden el gas y la malla (de malla.npz) para que cfd_3d.py pueda comprobarlos
    mal = np.load(os.path.join(os.path.dirname(rein), "malla.npz"))
    tmp_cuna = os.path.join(AQUI, "_reinicio_cuna.npz")
    np.savez(tmp_cuna, t=d["t"], UI=d["UI"], UE=d["UE"], gas=json.dumps(json.loads(str(mal["meta"]))["gas"]),
             **{k: mal[k] for k in ("x_nodos", "r_nodos", "x_nodos_E", "r_nodos_E")})
    # el 2D completo pesa 260 MB: se sube solo el último instante (lo único que usa --pruebas)
    d2 = np.load(os.path.join(RAIZ, "results", "cfd_pluma.npz"))
    pluma = {k: d2[k] for k in d2.files}
    for k in ("W_I", "W_E", "tiempos"):
        pluma[k] = pluma[k][-1:]
    tmp = os.path.join(AQUI, "_pluma_ultimo.npz")
    np.savez_compressed(tmp, **pluma)
    with volumen.batch_upload(force=True) as b:
        b.put_file(tmp_cuna, "/entrada/reinicio_cuna.npz")
        b.put_file(tmp, "/entrada/cfd_pluma.npz")
    os.remove(tmp)
    os.remove(tmp_cuna)
    print(f"Subido al volumen 'motor-cfd': cuña en t = {float(d['t']) * 1e3:.3f} ms")


def _leer(ruta):
    return b"".join(volumen.read_file(ruta))


def _estado():
    try:
        diag = _leer("/cfd_3d/diag.txt").decode().strip().splitlines()
    except Exception:
        print("Todavía no hay diag.txt en el volumen (¿se lanzó la corrida?)")
        return
    n = sum(1 for e in volumen.listdir("/cfd_3d") if os.path.basename(e.path).startswith("inst_"))
    print(diag[0])
    print("\n".join(diag[-5:]))
    print(f"{n} instantes guardados")


def _bajar():
    destino = os.path.join(RAIZ, "results", "cfd_3d_modal")
    os.makedirs(destino, exist_ok=True)
    for e in volumen.listdir("/cfd_3d"):
        nombre = os.path.basename(e.path)
        if nombre.startswith(("tmp_", ".")):
            continue
        local = os.path.join(destino, nombre)
        if os.path.exists(local) and nombre.startswith("inst_"):
            continue                      # los instantes no cambian una vez escritos
        with open(local, "wb") as f:
            for trozo in volumen.read_file(e.path):
                f.write(trozo)
        print("bajado", nombre)
    print("Resultados en", destino)


@app.local_entrypoint()
def main(accion: str = "estado", nt: int = 48, t_fin_ms: float = 2.0, dt_guardar_ms: float = 0.025,
         nuevo: bool = False):
    if accion == "subir":
        _subir()
    elif accion in ("pruebas", "banco"):
        probar.remote(accion, nt)
    elif accion == "correr":
        correr.remote(nt, t_fin_ms, dt_guardar_ms, nuevo, f"{time.time():.6f}")
    elif accion == "estado":
        _estado()
    elif accion == "bajar":
        _bajar()
    else:
        raise SystemExit("accion: subir | pruebas | banco | correr | estado | bajar")
