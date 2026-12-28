"""La sesión de gmsh en un proceso aparte, para poder cortarla.

gmsh no se puede interrumpir desde dentro: una operación con roscas modeladas puede no terminar nunca. Si corre en el
mismo proceso que el servidor, traba todo lo que venga detrás y ni cerrar la ventana la detiene. Aquí el servidor habla
con un proceso obrero por un socket; si hay que cortar, se mata el obrero y se arranca otro.

    SESION.importar(...), .bordes(...), .semilla(...), .gas(...)     como geom.Sesion, pero en el obrero
    SESION.estado()        qué está haciendo y desde cuándo (lo lee la pantalla de carga)
    SESION.cancelar()      mata el obrero; la llamada en curso termina con Cancelado
    SESION.saltar_fusion() deja de fusionar los cuerpos y sigue con ellos separados

Un obrero nuevo no tiene modelo: antes de la primera operación que lo necesita se vuelve a leer el último STEP.
"""
import multiprocessing.connection as mpc
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

RAIZ = pathlib.Path(__file__).resolve().parents[1]


class Cancelado(RuntimeError):
    pass


class SesionRemota:
    def __init__(self):
        self.lock = threading.RLock()        # una operación a la vez
        self.proc = self.con = None
        self.ultimo = None                   # (ruta, divisiones, eje) del modelo cargado en el obrero, o del que habría que cargar
        self.cargado = False
        self.eje, self.divisiones = None, []
        self.tarea = None                    # dict(nombre, t0, msg, fusion=pid o None, cancelada)

    # ------------------------------------------------------------------ proceso
    def _arrancar(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self._soltar()
        a, b = socket.socketpair()
        # sesión propia: al cortar se mata el grupo entero (el obrero y, si la hay, su fusión)
        self.proc = subprocess.Popen([sys.executable, "-m", "programa.obrero", str(b.fileno())], cwd=str(RAIZ), pass_fds=[b.fileno()],
                                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        b.close()
        self.con = mpc.Connection(a.detach())
        self.cargado = False

    def _soltar(self):
        if self.con is not None:
            self.con.close()
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait()
        self.proc = self.con = None
        self.cargado = False

    def _pedir(self, metodo, *args, **kw):
        t = self.tarea
        try:
            self.con.send((metodo, args, kw))
            while True:
                que, dato = self.con.recv()
                if que == "msg":
                    t.update(dato)
                    continue
                break
        except (EOFError, OSError, BrokenPipeError):
            self._soltar()
            if t and t.get("cancelada"):
                raise Cancelado("Cancelado.") from None
            raise RuntimeError("gmsh se detuvo de golpe con esta geometría. Puedes volver a intentarlo o usar otro archivo") from None
        t["fusion"] = None
        if que == "error":
            raise ValueError(dato)
        r, meta = dato
        self.eje, self.divisiones = meta["eje"], meta["divisiones"]
        return r

    def _llamar(self, nombre, metodo, *args, **kw):
        with self.lock:
            self._arrancar()
            self.tarea = dict(nombre=nombre, t0=time.time(), msg="", fusion=None, cancelada=False)
            try:
                if metodo != "importar" and not self.cargado:
                    if self.ultimo is None:
                        raise ValueError("primero hay que importar un STEP")
                    self.tarea["msg"] = "leyendo otra vez el modelo"
                    self._pedir("importar", *self.ultimo)
                    self.cargado = True
                r = self._pedir(metodo, *args, **kw)
                if metodo == "importar":
                    self.cargado = True
                return r
            finally:
                self.tarea = None

    # ------------------------------------------------------------------ operaciones
    def importar(self, ruta, divisiones=(), eje=None):
        with self.lock:
            nuevo, previo = (str(ruta), list(divisiones), eje), self.ultimo
            self._arrancar()
            if previo and previo[0] == nuevo[0] and previo[1] != nuevo[1] and not self.cargado:
                self._llamar("Leyendo el STEP", "importar", *previo)      # para saber a qué cara nueva pasa cada una vieja
            self.ultimo, self.cargado = nuevo, False
            return self._llamar("Leyendo el STEP", "importar", *nuevo)

    def olvidar(self):
        """El STEP cambió aunque la ruta sea la misma: no hay caras viejas con las que comparar."""
        with self.lock:
            self.ultimo = None
            if self.proc is not None and self.proc.poll() is None:
                self._arrancar()
                self.tarea = dict(nombre="", t0=time.time(), msg="", fusion=None, cancelada=False)
                try:
                    self._pedir("olvidar")
                finally:
                    self.tarea = None

    def poner_eje(self, eje):
        with self.lock:
            r = self._llamar("Eje", "poner_eje", eje)
            self.ultimo = (*self.ultimo[:2], eje)
            return r

    def bordes(self, cara):
        return self._llamar("Bordes de la cara", "bordes", cara)

    def semilla(self, cara, punto=None):
        return self._llamar("Semilla", "semilla", cara, punto)

    def gas(self, *a, **k):
        return self._llamar("Volumen de gas", "gas", *a, **k)

    # ------------------------------------------------------------------ desde otros hilos (sin candado)
    def estado(self):
        t = self.tarea
        if t is None:
            return None
        return dict(nombre=t["nombre"], seg=round(time.time() - t["t0"], 1), msg=t["msg"], fusionando=bool(t["fusion"]))

    def cancelar(self):
        t, p = self.tarea, self.proc
        if t is None or p is None:
            return False
        t["cancelada"] = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True

    def saltar_fusion(self):
        t = self.tarea
        if t is None or not t["fusion"]:
            return False
        try:
            os.kill(t["fusion"], signal.SIGALRM)     # lo mismo que hace su propio límite de tiempo
        except ProcessLookupError:
            return False
        return True

    def cerrar(self):
        p = self.proc
        if p is not None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _vigilar(padre):
    """Si el servidor muere, el obrero también, aunque esté dentro de gmsh."""
    while True:
        time.sleep(1.0)
        if os.getppid() != padre:
            os.killpg(0, signal.SIGKILL)


def main():
    con = mpc.Connection(int(sys.argv[1]))
    threading.Thread(target=_vigilar, args=(os.getppid(),), daemon=True).start()
    sys.path.insert(0, str(RAIZ))
    from programa import geom
    import numpy as np
    S = geom.Sesion()
    S.aviso = lambda msg, fusion=None: con.send(("msg", dict(msg=msg, fusion=fusion)))
    while True:
        try:
            metodo, args, kw = con.recv()
        except (EOFError, OSError):
            return
        try:
            if metodo == "olvidar":
                S.M, r = None, None
            else:
                r = getattr(S, metodo)(*args, **kw)
            e = (S.M or {}).get("eje")
            meta = dict(eje=None if e is None else dict(o=np.asarray(e["o"]).tolist(), a=np.asarray(e["a"]).tolist()), divisiones=S.divisiones)
            con.send(("ok", (r, meta)))
        except Exception as ex:
            traceback.print_exc()
            con.send(("error", str(ex) or ex.__class__.__name__))


SESION = SesionRemota()

if __name__ == "__main__":
    main()
