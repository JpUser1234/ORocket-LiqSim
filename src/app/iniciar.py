"""Arranca el programa en su propia ventana.

    python src/app/iniciar.py                abre la ventana
    python src/app/iniciar.py --navegador    lo abre en el navegador, como antes
    python src/app/iniciar.py --servidor     solo el servidor, sin abrir nada
    python src/app/iniciar.py --menu         añade "Motor CFD" al menú de aplicaciones
    opción --puerto N: puerto local (8765)

La ventana usa Qt (pip install PySide6). Si no está instalado se abre el navegador.

Si el puerto ya está ocupado:
  · por este programa, con el mismo código: la ventana nueva usa ese servidor;
  · por este programa con otro código (una versión anterior que siguió viva) o sin responder: ofrece cerrarlo;
  · por otro programa: se usa el siguiente puerto libre.
"""
import argparse
import errno
import json
import os
import pathlib
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

SRC = pathlib.Path(__file__).resolve().parents[1]
RAIZ = SRC.parent
sys.path.insert(0, str(SRC))
from app.idioma import T, TM, idioma  # noqa: E402
REGISTRO = RAIZ / "programa.log"


def pid_del_puerto(puerto):
    """Proceso que escucha en 127.0.0.1:puerto, si es este programa (por /proc: sin permisos ni herramientas aparte)."""
    inodos = set()
    for tabla in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for l in open(tabla).read().splitlines()[1:]:
                c = l.split()
                if c[3] == "0A" and int(c[1].rsplit(":", 1)[1], 16) == puerto:      # 0A: a la escucha
                    inodos.add(f"socket:[{c[9]}]")
        except OSError:
            pass
    for d in pathlib.Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if any(os.readlink(f) in inodos for f in (d / "fd").iterdir()):
                    orden = (d / "cmdline").read_bytes().decode("utf-8", "replace")
                    if "app/iniciar.py" in orden or "programa/iniciar.py" in orden:      # programa/: versiones anteriores
                        return int(d.name)
            except OSError:
                continue
    return None


def quien_ocupa(puerto):
    """dict(clase='igual'|'viejo'|'otro', pid, trabajos) del programa que ya usa el puerto."""
    from app import servidor
    url, pid = f"http://127.0.0.1:{puerto}/", pid_del_puerto(puerto)
    try:
        with urllib.request.urlopen(url + "api/salud", timeout=4) as r:
            s = json.load(r)
        if s.get("programa") == "MotorCFD":
            igual = s["version"] == servidor.VERSION and s["raiz"] == str(RAIZ)
            return dict(clase="igual" if igual else "viejo", pid=s["pid"], trabajos=s["trabajos"])
    except (OSError, ValueError, KeyError):
        pass                                             # un 404 aquí es una versión anterior a esta comprobación
    if pid is None:
        return dict(clase="otro", pid=None, trabajos=[])
    try:
        with urllib.request.urlopen(url + "api/trabajos", timeout=4) as r:
            tr = [t["titulo"] for t in json.load(r)["trabajos"] if t["estado"] == "corriendo"]
    except (OSError, ValueError, KeyError):
        tr = []
    return dict(clase="viejo", pid=pid, trabajos=tr)


def cerrar_proceso(pid):
    for s, espera in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 3.0)):
        try:
            os.kill(pid, s)
        except ProcessLookupError:
            return True
        t = time.time()
        while time.time() - t < espera:
            if not pathlib.Path(f"/proc/{pid}").exists():
                return True
            time.sleep(0.1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--navegador", action="store_true", help="usar el navegador en vez de la ventana")
    ap.add_argument("--servidor", "--no-abrir", action="store_true", help="solo el servidor, sin abrir nada")
    ap.add_argument("--menu", action="store_true", help="añadir Motor CFD al menú de aplicaciones")
    a = ap.parse_args()
    if a.menu:
        from app.ventana import crear_acceso
        return crear_acceso()
    if not sys.stderr or not sys.stderr.isatty():         # abierto desde el menú: sin terminal, los mensajes van a un archivo
        if not (a.servidor or a.navegador):
            sys.stdout = sys.stderr = open(REGISTRO, "w", buffering=1)

    abrir = preguntar = None
    if not (a.navegador or a.servidor):
        try:
            from app.ventana import abrir, preguntar
        except ImportError as e:
            print(T("Sin ventana propia ({0}): se abre el navegador. Para tenerla: {1} -m pip install PySide6", e, sys.executable))
    if preguntar is None:
        def preguntar(titulo, texto, boton):
            if not sys.stdin or not sys.stdin.isatty():
                print(f"{titulo}. {texto}", file=sys.stderr)
                return False
            return input(f"{titulo}. {texto}\n{boton}? [{'y' if idioma() == 'en' else 's'}/N] ").strip().lower().startswith(("s", "y"))

    from app import servidor
    puerto, srv = a.puerto, None
    while srv is None:
        try:
            srv = servidor.servir(puerto)
            break
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
        q = quien_ocupa(puerto)
        if q["clase"] == "otro":
            print(T("El puerto {0} lo usa otro programa: se prueba el {1}", puerto, puerto + 1), flush=True)
            puerto += 1
            if puerto > a.puerto + 20:
                raise SystemExit(T("no hay un puerto libre cerca; prueba con --puerto"))
        elif q["clase"] == "igual":
            # Dos servidores a la vez escribirían en los mismos proyectos: se usa el que ya está, y al cerrar no se toca.
            url = f"http://127.0.0.1:{puerto}/"
            print(T("El programa ya estaba abierto: se usa ese servidor ({0})", url), flush=True)
            if not a.servidor:
                abrir(url) if abrir else webbrowser.open(url)
            return
        else:
            texto = (T("Quedó abierta una versión anterior del programa (proceso {0}) y ocupa su lugar: con ella, esta ventana daría errores 404 o se quedaría cargando.", q["pid"])
                     + "\n\n" + T("Tus proyectos están guardados en disco y no se pierden."))
            if q["trabajos"]:
                texto += "\n\n" + T("Al cerrarla se cancela:") + "\n· " + "\n· ".join(map(TM, q["trabajos"]))
            if not preguntar(T("Hay una versión anterior abierta"), texto, T("Cerrarla y continuar")):
                return
            if not cerrar_proceso(q["pid"]):
                raise SystemExit(T("no se pudo cerrar el proceso {0}", q["pid"]))

    url = f"http://127.0.0.1:{puerto}/"
    print(f"{T('Motor CFD')} · {url}  " + T("(Ctrl+C para cerrar)"), flush=True)
    try:
        if abrir:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            abrir(url, lambda: [t.titulo for t in servidor.TRABAJOS.corriendo() if not getattr(t, "remoto", False)])
        else:
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            if not a.servidor:
                threading.Timer(0.8, lambda: webbrowser.open(url)).start()
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        servidor.TRABAJOS.cancelar_todo()
        servidor.SESION.cerrar()
        # Salida directa: ningún hilo ni biblioteca a medias puede dejar vivo el proceso con el puerto ocupado.
        for f in (sys.stdout, sys.stderr):
            try:
                f.flush()
            except (OSError, ValueError, AttributeError):
                pass
        os._exit(0)


if __name__ == "__main__":
    main()
