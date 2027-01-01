"""CFD de la geometría importada (cfd_general_3d.py o cfd_general.py) en una GPU de Modal. Lo usa la ventana Ejecutar.

Partes
    correr()     lo que pasa dentro del contenedor: paquete.correr_en corre el solver sobre la carpeta de la corrida en el
                 volumen, guarda en cada cuadro y se detiene al llegar al tope de gasto.
    seguir()     lo que pasa en la laptop: sube el paquete, lanza, baja los cuadros según salen y termina con la corrida.
                 Es un trabajo normal del programa. Si se cierra el programa, la corrida sigue en Modal y al abrir el
                 proyecto se vuelve a enganchar (projects/<nombre>/modal.json dice cuál es).

Gasto
    Modal cobra por segundo de contenedor: GPU + núcleos + memoria. Las tarifas se leen de la cuenta (`modal billing rates`).
    El tope en USD se convierte en segundos, tope_s = USD / (USD por segundo), y lo aplica el propio contenedor; además es
    el límite de tiempo de la función, por si el contenedor fallara.

Desde la terminal (M=python):
    $M src/remote/modal_general.py cuenta
    $M src/remote/modal_general.py lanzar --proyecto projects/X --gpu A100-40GB --tope-usd 1 --t-fin-ms 1
    $M src/remote/modal_general.py seguir --proyecto projects/X          # reengancharse
    $M src/remote/modal_general.py cancelar --proyecto projects/X

MOTOR_MODAL_SIMULADO=/una/carpeta hace lo mismo sin Modal: el "volumen" es esa carpeta y el "contenedor" un proceso en la CPU.
Sirve para probar el programa sin gastar.
"""
import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
SERVICIO = "motor-cfd-general"
VERSION_JAX = "0.12.1"                       # la misma que en la laptop
try:                                         # en la laptop; dentro del contenedor no hace falta (ya está reservado)
    sys.path.insert(0, str(AQUI.parent))
    from entradas import REMOTO
except ImportError:
    REMOTO = dict(gpu="A100-40GB", tope_usd=1.0, nucleos=2.0, memoria_gb=16, banco_pasos=30)
NUCLEOS, MEMORIA_GB = float(REMOTO["nucleos"]), int(REMOTO["memoria_gb"])
SIMULADO = os.environ.get("MOTOR_MODAL_SIMULADO")
# nombre en Modal → (nombre visible, memoria GB, clave de la tarifa, velocidad en float64 respecto de float32)
GPUS = {"T4": ("Nvidia T4", 16, "t4", 1 / 32), "L4": ("Nvidia L4", 24, "l4", 1 / 64), "A10G": ("Nvidia A10G", 24, "a10g", 1 / 64),
        "A100-40GB": ("Nvidia A100 40 GB", 40, "a100_40gb", 1 / 2), "H100": ("Nvidia H100", 80, "h100", 1 / 2)}


# =================================================================================================== dentro del contenedor
def _corredor(base):
    """El corredor viaja en el paquete (codigo/remoto_paquete.py): el servicio publicado nunca queda desactualizado."""
    from importlib import util
    esp = util.spec_from_file_location("remoto_paquete", pathlib.Path(base) / "codigo" / "remoto_paquete.py")
    P = util.module_from_spec(esp)
    esp.loader.exec_module(P)
    return P


if not SIMULADO:
    try:
        import modal
    except ImportError:
        modal = None
else:
    modal = None

if modal is not None:
    volumen = modal.Volume.from_name(SERVICIO, create_if_missing=True)
    imagen = (modal.Image.debian_slim(python_version="3.12")
              .pip_install(f"jax[cuda12]=={VERSION_JAX}", "numpy", "scipy", "pillow", "matplotlib")
              .env({"JAX_PLATFORMS": "cuda", "PYTHONUNBUFFERED": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}))
    app = modal.App(SERVICIO, image=imagen)

    # Los reintentos son solo para cortes de la GPU: si el solver falla, correr() devuelve fin="error" y no se repite.
    @app.function(gpu="T4", cpu=NUCLEOS, memory=MEMORIA_GB * 1024, volumes={"/vol": volumen}, timeout=24 * 3600, scaledown_window=2,
                  max_containers=1, retries=modal.Retries(max_retries=4, initial_delay=5.0))
    def correr(corrida: str, o: dict, tope_s: float):
        volumen.reload()
        return _corredor(f"/vol/{corrida}").correr_en(f"/vol/{corrida}", o, tope_s, volumen.commit)


# =================================================================================================== en la laptop
class Nube:
    """El volumen y las llamadas de Modal, detrás de cinco métodos (los mismos de Simulada)."""

    def __init__(self):
        if modal is None:
            raise SystemExit(f"falta la biblioteca de Modal: {sys.executable} -m pip install modal")

    def publicar(self):
        # Con la imagen ya hecha tarda unos segundos; la primera vez Modal instala JAX (unos minutos).
        app.deploy()

    def subir(self, corrida, archivos):
        with volumen.batch_upload(force=True) as b:
            for local, remoto in archivos:
                b.put_file(str(local), f"/{corrida}/{remoto}")

    def leer(self, ruta):
        try:
            return b"".join(volumen.read_file(ruta))
        except Exception:                                      # todavía no existe
            return None

    def listar(self, ruta):
        try:
            return [os.path.basename(e.path) for e in volumen.listdir(ruta)]
        except Exception:
            return []

    def lanzar(self, corrida, o, tope_s, gpu):
        f = modal.Function.from_name(SERVICIO, "correr").with_options(gpu=gpu, timeout=int(min(24 * 3600, tope_s + 600)), volumes={"/vol": volumen})
        return f.spawn(corrida, o, tope_s).object_id

    def resultado(self, llamada):
        """None si sigue; dict si terminó; dict(fin='error') si se cayó o se canceló."""
        X = modal.exception
        try:
            return modal.FunctionCall.from_id(llamada).get(timeout=0)
        except (X.OutputExpiredError, X.FunctionTimeoutError) as e:      # son subclases de TimeoutError, pero ya no corre
            return dict(fin="tope" if isinstance(e, X.FunctionTimeoutError) else "error", ultimas=[f"{type(e).__name__}: {e}"])
        except (TimeoutError, X.TimeoutError):
            return None                                        # sigue corriendo
        except (X.ConnectionError, X.InternalError, X.ServiceError, OSError):
            return None                                        # sin red: la corrida sigue allá
        except Exception as e:
            return dict(fin="error", ultimas=[f"{type(e).__name__}: {e}"])

    def cancelar(self, llamada):
        modal.FunctionCall.from_id(llamada).cancel(terminate_containers=True)

    def borrar(self, corrida):
        volumen.remove_file(f"/{corrida}", recursive=True)


class Simulada:
    def __init__(self):
        self.d = pathlib.Path(SIMULADO)
        self.d.mkdir(parents=True, exist_ok=True)

    def publicar(self):
        time.sleep(0.3)

    def subir(self, corrida, archivos):
        for local, remoto in archivos:
            f = self.d / corrida / remoto
            f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, f)

    def leer(self, ruta):
        f = self.d / ruta.lstrip("/")
        return f.read_bytes() if f.is_file() else None

    def listar(self, ruta):
        f = self.d / ruta.lstrip("/")
        return [x.name for x in f.iterdir()] if f.is_dir() else []

    def lanzar(self, corrida, o, tope_s, gpu):
        codigo = f"import sys,json; sys.path.insert(0,{str(AQUI)!r}); import modal_general as m; r=m._corredor(sys.argv[1]).correr_en(sys.argv[1], json.loads(sys.argv[2]), float(sys.argv[3])); open(sys.argv[1]+'/fin.json','w').write(json.dumps(r))"
        p = subprocess.Popen([sys.executable, "-c", codigo, str(self.d / corrida), json.dumps(o), str(tope_s)], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=open(self.d / f"{corrida}.err", "w"), env=dict(os.environ, JAX_PLATFORMS="cpu"))
        return f"sim:{p.pid}:{corrida}"

    def resultado(self, llamada):
        _, pid, corrida = llamada.split(":")
        f = self.d / corrida / "fin.json"
        if f.exists():
            return json.loads(f.read_text())
        try:
            s = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            s = "X"
        return dict(fin="error", ultimas=["el proceso simulado terminó sin resultado"]) if s in "XZ" else None

    def cancelar(self, llamada):
        os.killpg(int(llamada.split(":")[1]), signal.SIGKILL)

    def borrar(self, corrida):
        shutil.rmtree(self.d / corrida, ignore_errors=True)


def nube():
    return Simulada() if SIMULADO else Nube()


# ---------------------------------------------------------------------------------------------------- cuenta y costos
def _modal_json(*args):
    m = pathlib.Path(sys.executable).with_name("modal")
    r = subprocess.run([str(m), *args, "--json"], capture_output=True, text=True, timeout=40)
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "modal no respondió")
    return json.loads(r.stdout)


def cuenta():
    """Estado de la cuenta para la ventana: sesión, tarifas en USD/h y consumo del mes. No gasta."""
    out = dict(simulado=bool(SIMULADO), python=sys.executable, instalado=True, sesion=None, gpus=[], usado_usd=None, error=None)
    if SIMULADO:
        T = dict(gpu_hour_cost_t4=0.54, gpu_hour_cost_l4=0.74, gpu_hour_cost_a10g=0.99, gpu_hour_cost_a100_40gb=2.19, gpu_hour_cost_h100=4.29, cpu_hour_cost=0.0473, memory_gib_hour_cost=0.008)
        out.update(sesion="simulada", usado_usd=0.0)
    else:
        if modal is None:
            return dict(out, instalado=False)
        try:
            T = _modal_json("billing", "rates")
            out["sesion"] = "ok"
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as e:
            return dict(out, error=str(e))
        try:
            S = _modal_json("billing", "summary")
            out["usado_usd"] = _buscar(S, "metered")
            out["cobrado_usd"] = _buscar(S, "billed")
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
            pass
    fijo = NUCLEOS * _tarifa(T, "cpu") + MEMORIA_GB * _tarifa(T, "memory")
    for k, (n, mem, clave, f64) in GPUS.items():
        g = _tarifa(T, clave)
        if g:
            out["gpus"].append(dict(k=k, n=n, mem_gb=mem, usd_h=round(g + fijo, 4), f64=f64))
    return out


def _tarifa(T, clave):
    """USD por hora. Las claves de `modal billing rates --json` son gpu_hour_cost_<gpu>, cpu_hour_cost y la de la memoria por GiB."""
    if clave == "memory":
        k = next((k for k in T if "hour" in k and "gib" in k and k.startswith(("mem", "ram")) and "sandbox" not in k), None)
        return float(T[k]) if k else 0.0
    return float(T.get(f"gpu_hour_cost_{clave}", T.get(f"{clave}_hour_cost", 0.0)))


def _buscar(S, que):
    for k, v in (S.items() if isinstance(S, dict) else []):
        if que in k.lower() and not isinstance(v, (dict, list)):
            return float(v)
    return None


MEDIDAS = AQUI / "medidas.json"


def medidas():
    return json.loads(MEDIDAS.read_text()) if MEDIDAS.exists() else []


def anotar_medida(gpu, precision, dim, celdas, s_paso, arbol=False):
    """arbol: malla adaptativa; cada celda le cuesta a la GPU casi el triple que en una uniforme, así que no se mezclan."""
    M = [m for m in medidas() if not (m["gpu"] == gpu and m["precision"] == precision and m["dim"] == dim and m["celdas"] == celdas)]
    M.append(dict(gpu=gpu, precision=precision, dim=dim, celdas=celdas, arbol=bool(arbol), s_paso=round(s_paso, 5), t=time.strftime("%Y-%m-%d"), simulado=bool(SIMULADO)))
    MEDIDAS.write_text(json.dumps(M, indent=1))


# ---------------------------------------------------------------------------------------------------- lanzar y seguir
def _registro(carpeta):
    return pathlib.Path(carpeta) / "modal.json"


def leer_registro(carpeta):
    f = _registro(carpeta)
    return json.loads(f.read_text()) if f.exists() else None


def _escribir(carpeta, R):
    f = _registro(carpeta)
    f.with_suffix(".tmp").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    os.replace(f.with_suffix(".tmp"), f)


def progreso(frac, msg):
    ruta = os.environ.get("PROGRESO")
    if ruta:
        pathlib.Path(ruta + ".tmp").write_text(json.dumps(dict(frac=round(float(frac), 4), msg=msg)))
        os.replace(ruta + ".tmp", ruta)


SENALES = {signal.SIGTERM, signal.SIGINT}
CORTAR = []


def lanzar(carpeta, o, gpu, tope_usd):
    sys.path.insert(0, str(AQUI))
    import paquete as P
    carpeta = pathlib.Path(carpeta).resolve()
    previo = leer_registro(carpeta)
    if previo and previo["estado"] == "corriendo":
        raise SystemExit("este proyecto ya tiene una corrida en Modal: síguela o cancélala antes de lanzar otra")
    G = next((g for g in cuenta()["gpus"] if g["k"] == gpu), None)
    if G is None:
        raise SystemExit(f"no hay tarifa para la GPU {gpu}: revisa la sesión con {sys.executable} -m modal profile list")
    tope_s = float(tope_usd) / (G["usd_h"] / 3600)
    dim = P.clave(o.get("dim", 3))
    corrida = f"{carpeta.name}-{time.strftime('%Y%m%d-%H%M%S')}".replace(" ", "_")
    N = nube()
    progreso(0.0, "subiendo la malla y el código")
    A = P.archivos(carpeta, dim, bool(o.get("continuar")))
    print(f"paquete: {len(A)} archivos, {sum(pathlib.Path(a).stat().st_size for a, _ in A) / 1e6:.1f} MB", flush=True)
    N.subir(corrida, A)
    progreso(0.0, "preparando el servicio (la primera vez instala JAX: unos minutos)")
    N.publicar()
    malla = json.loads((carpeta / f"{P.CASOS[dim]['malla']}.json").read_text())
    celdas = malla["fluido"]
    # Entre lanzar y anotar no se atiende ninguna señal: una corrida sin anotar gastaría sin que nadie la siguiera.
    signal.pthread_sigmask(signal.SIG_BLOCK, SENALES)
    llamada = N.lanzar(corrida, o, tope_s, gpu)
    R = dict(corrida=corrida, llamada=llamada, gpu=gpu, usd_h=G["usd_h"], tope_usd=float(tope_usd), tope_s=round(tope_s, 1), opciones=o, celdas=celdas, arbol=bool(malla.get("adaptativa")),
             t0=time.time(), estado="corriendo", simulado=bool(SIMULADO), bajados=0, usd=0.0)
    _escribir(carpeta, R)
    signal.signal(signal.SIGTERM, lambda *_: CORTAR.append("cancelar"))
    signal.signal(signal.SIGINT, lambda *_: CORTAR.append("soltar"))
    signal.pthread_sigmask(signal.SIG_UNBLOCK, SENALES)
    print(f"lanzada {corrida} en {gpu} · {G['usd_h']:.2f} USD/h · tope {float(tope_usd):.2f} USD = {tope_s / 60:.0f} min", flush=True)
    return seguir(carpeta)


def seguir(carpeta, cada=6.0):
    """Baja lo que va saliendo hasta que la corrida termine. SIGTERM (botón Cancelar) cancela también la corrida; SIGINT o
    cerrar el programa solo deja de mirarla."""
    carpeta = pathlib.Path(carpeta).resolve()
    R = leer_registro(carpeta)
    if not R:
        raise SystemExit("este proyecto no tiene ninguna corrida en Modal")
    import paquete as P
    N, o = nube(), R["opciones"]
    k = P.clave(o.get("dim", 3))
    dim, sal = {"2d": 2, "3d": 3}.get(k, k), carpeta / P.CASOS[k]["sal"]
    c, pre = R["corrida"], f"/{R['corrida']}"
    cortar = CORTAR
    signal.signal(signal.SIGTERM, lambda *_: cortar.append("cancelar"))
    signal.signal(signal.SIGINT, lambda *_: cortar.append("soltar"))
    visto = 0
    empezo = False
    while True:
        fin = N.resultado(R["llamada"]) if R["estado"] == "corriendo" else dict(fin=R["estado"])
        C = json.loads(N.leer(f"{pre}/cuenta.json") or b"{}")
        R["usd"] = round((C.get("seg", 0.0) if C else 0.0) * R["usd_h"] / 3600, 4)
        L = (N.leer(f"{pre}/salida.log") or b"").decode("utf-8", "replace")
        if len(L) > visto:
            print(L[visto:], end="", flush=True)
            visto = len(L)
        pr = json.loads(N.leer(f"{pre}/progreso.json") or b"{}")
        ver = lambda: progreso(pr.get("frac", 0.0), f"Modal {R['gpu']} · {R['usd']:.2f} de {R['tope_usd']:.2f} USD · {pr.get('msg') or 'arrancando el contenedor'}"
                               + (f" · faltan {R['faltan']} cuadros por bajar" if R.get("faltan", 0) > 3 else ""))
        ver()
        if not o.get("banco"):
            nuevos = _bajar_cuadros(N, pre, sal, dim, R, limpio=empezo or R["bajados"] > 0, corta=cortar, plazo=None if fin is not None else 15.0)
            empezo = empezo or nuevos
            ver()
        _escribir(carpeta, R)
        if fin is not None:
            break
        for _ in range(int(cada * 5)):
            if cortar:
                break
            time.sleep(0.2)
        if cortar and cortar[0] == "soltar":
            print("se deja de mirar; la corrida sigue en Modal", flush=True)
            return
        if cortar:
            N.cancelar(R["llamada"])
            R["estado"] = "cancelada"
            _escribir(carpeta, R)
            print("corrida cancelada en Modal", flush=True)
            fin = dict(fin="cancelada")
            break
    R["estado"], R["t1"] = fin["fin"], time.time()
    bajado = True
    if o.get("banco"):
        for l in fin.get("ultimas", []):
            if l.startswith("banco:"):
                s, dt = float(l.split()[1]) * 1e-3, float(l.split("Δt")[1].split()[0])
                anotar_medida(R["gpu"], str(o.get("precision", "64")), dim, R["celdas"], s, R.get("arbol"))
                R["medida"] = dict(s_paso=s, dt_ns=dt)
                print(f"medido: {s * 1e3:.2f} ms por paso con {R['celdas']:,} celdas en {R['gpu']}", flush=True)
    else:
        for _ in range(5):                                     # lo que se calculó se baja siempre, también si se canceló
            _bajar_cuadros(N, pre, sal, dim, R, limpio=empezo or R["bajados"] > 0)
            if not R.get("faltan"):
                break
            time.sleep(3)
        progreso(0.99, "bajando el estado final")
        b = N.leer(f"{pre}/proyecto/{sal.name}/estado_final.npz") if R["bajados"] else None
        if b:
            (sal / "estado_final.npz").write_bytes(b)
        bajado = (bool(b) or not R["bajados"]) and not R.get("faltan")
        if R.get("faltan"):
            print(f"faltan {R['faltan']} cuadros por bajar: la corrida se queda en Modal (volumen {SERVICIO}, {c})", flush=True)
        I = json.loads((sal / "serie.json").read_text())["info"] if R["bajados"] and (sal / "serie.json").exists() else {}
        if I.get("s_paso") and fin["fin"] in ("ok", "tope"):
            anotar_medida(R["gpu"], str(o.get("precision", "64")), dim, R["celdas"], I["s_paso"], R.get("arbol"))
    if L:
        (carpeta / "modal_salida.log").write_text(L)
    if bajado and not SIMULADO:
        try:
            N.borrar(c)                                        # ya está todo en la laptop; guardar en Modal cuesta por GiB y mes
        except Exception as e:                                 # no es grave: se dice y se sigue
            print(f"no se pudo borrar {c} del volumen {SERVICIO}: {e}", flush=True)
    _escribir(carpeta, R)
    msg = {"ok": "listo", "banco": "medido", "tope": "se alcanzó el tope de gasto; se puede continuar", "cancelada": "cancelada"}.get(fin["fin"])
    if msg is None:
        raise SystemExit("la corrida falló en Modal:\n" + "\n".join(fin.get("ultimas", [])))
    progreso(1.0, f"{msg} · {R['usd']:.2f} USD")
    print(f"{msg} · {R['usd']:.2f} USD", flush=True)


def _recortar(x, n0, n):
    """La serie sin los instantes cuyo cuadro no ha llegado: todo lo que se guarda por instante es una lista de n0 valores."""
    if isinstance(x, dict):
        return {k: _recortar(v, n0, n) for k, v in x.items()}
    return x[:n] if isinstance(x, list) and len(x) == n0 else x


def _bajar_cuadros(N, pre, sal, dim, R, limpio, corta=(), plazo=None):
    """Baja serie.json, las imágenes en vivo y los cuadros que falten. Devuelve si ya había algo.

    Con el volumen entero cada cuadro son decenas de MB y con una conexión lenta tarda más en bajar que en calcularse. Por eso cada
    vuelta baja cuadros durante `plazo` segundos y deja la serie hasta el último que llegó; lo demás queda para la siguiente."""
    import paquete as P
    r = f"{pre}/proyecto/{sal.name}"
    S = N.leer(f"{r}/serie.json")
    if not S:
        return False
    try:
        n = len(json.loads(S)["serie"]["t_ms"])
    except (ValueError, KeyError):
        return False
    if R["bajados"] == n and not R.get("faltan"):
        return True
    (sal / "campos").mkdir(parents=True, exist_ok=True)
    if not limpio and not R["opciones"].get("continuar"):       # corrida nueva: los cuadros de la anterior no son suyos
        for f in (sal / "campos").glob("*.npz"):
            f.unlink()
        for f in ("estado_final.npz", "malla.npz", "gas_seccion.json", "gas_superficie.npz", "volumen_final.npz", "volumen_final.error"):
            (sal / f).unlink(missing_ok=True)
    P.poner_superficie(sal.parent, sal)
    R["faltan"] = n - sum((sal / "campos" / f"f_{i:04d}.npz").exists() for i in range(n))
    t0, hay = time.time(), n
    for i in range(n):
        f = sal / "campos" / f"f_{i:04d}.npz"
        if not f.exists():
            if corta or plazo is not None and time.time() - t0 > plazo:       # que ni Cancelar ni las gráficas esperen a que bajen todos
                hay = i
                break
            if plazo is None and R["faltan"] > 3:
                progreso(i / n, f"bajando el cuadro {i + 1} de {n}")
            b = N.leer(f"{r}/campos/f_{i:04d}.npz")
            if b is None:                                      # aún no se ve completo en el volumen: en la próxima vuelta
                hay = i
                break
            tmp = f.with_suffix(".tmp")                        # un cuadro a medias parecería bajado
            tmp.write_bytes(b)
            tmp.replace(f)
            R["faltan"] -= 1
    for x in N.listar(r):
        if x.startswith("vivo_") or x in ("malla.npz", "gas_seccion.json") and not (sal / x).exists():
            b = N.leer(f"{r}/{x}")
            if b:
                (sal / x).write_bytes(b)
    if hay:
        J = json.loads(S)
        if hay < n:
            J["serie"] = _recortar(J["serie"], n, hay)
            J["info"].update(cuadros=hay, t_ms=J["serie"]["t_ms"][-1])
        tmp = sal / "serie.tmp"
        tmp.write_text(json.dumps(J, ensure_ascii=False))
        tmp.replace(sal / "serie.json")
    R["bajados"] = hay
    return True


def cancelar(carpeta):
    R = leer_registro(carpeta)
    if R and R["estado"] == "corriendo":
        nube().cancelar(R["llamada"])
        R["estado"] = "cancelada"
        _escribir(carpeta, R)
        print("cancelada")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["cuenta", "lanzar", "seguir", "cancelar"])
    ap.add_argument("--proyecto")
    ap.add_argument("--gpu", default=REMOTO["gpu"], choices=list(GPUS))
    ap.add_argument("--tope-usd", type=float, default=float(REMOTO["tope_usd"]))
    ap.add_argument("--opciones", default="{}", help="JSON con las opciones de la interfaz (dim, t_fin_ms, of…)")
    ap.add_argument("--t-fin-ms", type=float)
    a = ap.parse_args()
    if a.accion == "cuenta":
        return print(json.dumps(cuenta(), indent=1, ensure_ascii=False))
    if not a.proyecto:
        ap.error("falta --proyecto")
    if a.accion == "lanzar":
        o = json.loads(a.opciones)
        if a.t_fin_ms is not None:
            o["t_fin_ms"] = a.t_fin_ms
        lanzar(a.proyecto, o, a.gpu, a.tope_usd)
    elif a.accion == "seguir":
        seguir(a.proyecto)
    else:
        cancelar(a.proyecto)


if __name__ == "__main__":
    main()
