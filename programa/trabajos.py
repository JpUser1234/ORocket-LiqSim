"""Trabajos largos (mallado, CFD) en procesos aparte, con prioridad baja (nice) para no trabar la laptop.

Cada trabajo escribe su salida en <carpeta>/<id>.log y su avance en <carpeta>/<id>.progreso.json
(un JSON que el propio script sobrescribe: {"frac": 0..1, "msg": "..."}). El servidor solo los lee.
"""
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time

PY = sys.executable


class Trabajo:
    def __init__(self, tid, tipo, titulo, cmd, carpeta, al_terminar=None, cwd=None, remoto=False, dim=None):
        # remoto: el cálculo pasa en otra computadora y este proceso solo lo sigue; cerrar el programa no lo detiene
        self.remoto, self.dim = remoto, dim
        self.id, self.tipo, self.titulo, self.cmd = tid, tipo, titulo, cmd
        self.carpeta = pathlib.Path(carpeta)
        self.log = self.carpeta / f"{tid}.log"
        self.prog = self.carpeta / f"{tid}.progreso.json"
        self.t0 = time.time()
        self.t1 = None
        self.estado = "corriendo"
        self.al_terminar = al_terminar
        f = open(self.log, "w")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PROGRESO=str(self.prog))
        self.proc = subprocess.Popen(["nice", "-n", "10"] + cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(cwd or self.carpeta), env=env)
        threading.Thread(target=self._esperar, daemon=True).start()

    def _esperar(self):
        rc = self.proc.wait()
        self.t1 = time.time()
        if self.estado in ("cancelado", "suelto"):
            pass
        elif rc == 0:
            self.estado = "ok"
        else:
            self.estado = "error"
        if self.al_terminar:
            try:
                self.al_terminar(self)
            except Exception:
                pass

    def cancelar(self):
        if self.estado == "corriendo":
            self.estado = "cancelado"
            self.proc.terminate()

    def soltar(self):
        """Dejar de seguir un trabajo remoto sin cancelarlo (modal_general.py distingue las dos señales)."""
        if self.estado == "corriendo":
            self.estado = "suelto"
            self.proc.send_signal(signal.SIGINT)

    def json(self):
        prog = {}
        try:
            prog = json.loads(self.prog.read_text())
        except Exception:
            pass
        cola = ""
        try:
            with open(self.log, "rb") as f:
                f.seek(0, 2)
                n = f.tell()
                f.seek(max(0, n - 3000))
                cola = f.read().decode("utf-8", "replace")
        except Exception:
            pass
        return dict(id=self.id, tipo=self.tipo, titulo=self.titulo, estado=self.estado, t0=self.t0, remoto=self.remoto, dim=self.dim, proyecto=self.carpeta.name,
                    dur=round((self.t1 or time.time()) - self.t0, 1), progreso=prog, log=cola[-3000:])


class Gestor:
    def __init__(self):
        self.lista = []
        self.n = 0
        self.lock = threading.Lock()

    def lanzar(self, tipo, titulo, cmd, carpeta, al_terminar=None, cwd=None, remoto=False, dim=None):
        with self.lock:
            self.n += 1
            tid = f"{tipo}-{time.strftime('%H%M%S')}-{self.n}"
            t = Trabajo(tid, tipo, titulo, cmd, carpeta, al_terminar, cwd, remoto, dim)
            self.lista.append(t)
            return t

    def buscar(self, tid):
        return next((t for t in self.lista if t.id == tid), None)

    def corriendo(self, tipo=None):
        return [t for t in self.lista if t.estado == "corriendo" and (tipo is None or t.tipo == tipo)]

    def json(self):
        return [t.json() for t in reversed(self.lista[-30:])]

    def olvidar(self, carpeta):
        """Quita de la lista los trabajos terminados de un proyecto (se borró él, o sus registros)."""
        with self.lock:
            self.lista = [t for t in self.lista if t.carpeta != pathlib.Path(carpeta) or t.estado == "corriendo"]

    def cancelar_todo(self):
        for t in self.lista:
            t.soltar() if t.remoto else t.cancelar()


def progreso(frac, msg="", **extra):
    """Para los scripts de trabajo: deja el avance donde el servidor lo lee."""
    ruta = os.environ.get("PROGRESO")
    if not ruta:
        return
    try:
        tmp = ruta + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(frac=round(float(frac), 4), msg=msg, **extra), f)
        os.replace(tmp, ruta)
    except Exception:
        pass
