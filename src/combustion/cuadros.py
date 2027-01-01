"""Los cuadros de una corrida 3D en el disco: cómo se comprimen, cómo se leen y quién los escribe.

Por qué no basta con un zip: los últimos dígitos de un número son ruido, y el ruido no se comprime. Se hace en tres pasos:
  1. Redondear a un paso fijo (PASO), más fino que un color de la pantalla: q = redondeo(x / paso), un entero. El error es ≤ paso/2. La presión
     va de 0.1 a miles de psi, así que ahí el redondeo es relativo: se guardan los 10 primeros bits de la mantisa, error ≤ 2⁻¹¹ = 0.05 %.
  2. Guardar la diferencia con la celda anterior. Las celdas van en columnas, así que casi siempre es la de al lado y la diferencia es chica.
     No se pierde nada: q se recupera sumando las diferencias.
  3. Separar cada entero en su byte bajo y el resto. El resto es casi todo ceros, y eso el zip lo deja en nada.
Queda en unos 5 bytes por celda y cuadro (nueve campos), contra 15 en float16.

    D = cuadros.leer("campos/f_0010.npz"); T = D["vol_T"]            # igual con los cuadros de antes
    python src/combustion/cuadros.py --compactar projects/MOTOR/cfd3d   # pasa a este formato los cuadros de una corrida vieja (o de varias)
"""
import os
import pathlib
import queue
import sys
import threading
import zipfile

import numpy as np

# paso de cada campo: K, Mach, m/s, fracción. None = relativo (10 bits)
PASO = dict(T=1.0, M=0.002, u=0.1, v=0.1, w=0.1, ut=0.1, Yo=1 / 1024, Yf=1 / 1024, Yp=1 / 1024, p=None, liq=None)
_Q = "~q"


def _campo(k):
    return k[4:] if k.startswith("vol_") else k


def empacar(k, x):
    """{nombre: arreglo} de un campo. Lo que no se sabe redondear (o no es finito) va tal cual."""
    x = np.asarray(x)
    c = _campo(k)
    if c not in PASO or x.dtype.kind != "f" or x.ndim == 0 or not np.isfinite(x).all():
        return {k: x}
    f = np.ascontiguousarray(x, np.float32).ravel()
    if PASO[c] is None:
        q = (f.view(np.int32) & 0x7FFFFFFF) + 4096 >> 13      # ordenados igual que los números: valores vecinos dan enteros vecinos
        q = np.where(f < 0, -q, q)
    else:
        if np.abs(f).max(initial=0) / PASO[c] > 2 ** 24:       # más allá, un float32 ya no distingue dos enteros seguidos
            return {k: x}
        q = np.rint(f * np.float32(1 / PASO[c])).astype(np.int32)
    d = np.diff(q, prepend=np.int32(0))
    z = ((d << 1) ^ (d >> 31)).view(np.uint32)                 # 0, −1, 1, −2, 2… → 0, 1, 2, 3, 4…: el signo no ocupa el byte alto
    alto = z >> 8
    m = int(alto.max(initial=0))
    return {k + "~a": (z & 255).astype(np.uint8), k + "~b": alto.astype(np.uint8 if m < 256 else np.uint16 if m < 65536 else np.uint32),
            k + _Q: np.array([PASO[c] or 0.0, *x.shape])}


def _desempacar(D, k):
    paso, *forma = D[k + _Q]
    z = D[k + "~a"] | (D[k + "~b"].astype(np.uint32) << 8)
    q = np.cumsum((z >> 1).view(np.int32) ^ -(z & 1).view(np.int32), dtype=np.int32)
    if paso:
        x = q.astype(np.float32)
        x *= np.float32(paso)
    else:
        x = (np.abs(q) << 13).view(np.float32)
        x = np.where(q < 0, -x, x)
    return x.reshape([int(n) for n in forma])


def guardar(ruta, compacto=True, nivel=5, **A):
    """Como np.savez_compressed, con los campos empacados."""
    with zipfile.ZipFile(ruta, "w", zipfile.ZIP_DEFLATED, compresslevel=nivel) as z:
        for k, v in A.items():
            for n, x in (empacar(k, v) if compacto else {k: v}).items():
                with z.open(n + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, np.asanyarray(x), allow_pickle=False)


class Cuadro:
    """Un cuadro abierto. Se usa como lo que devuelve np.load: D["vol_T"], "vol_T" in D, D.files, with…"""

    def __init__(self, ruta):
        self.D = np.load(ruta)
        self.files = [k[:-2] if k.endswith(_Q) else k for k in self.D.files if not k.endswith(("~a", "~b"))]

    def __contains__(self, k):
        return k in self.files

    def __getitem__(self, k):
        return _desempacar(self.D, k) if k + _Q in self.D.files else self.D[k]

    def __iter__(self):
        return iter(self.files)

    def close(self):
        self.D.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


leer = Cuadro


class Escritor:
    """Escribe en otro hilo, en orden: la GPU sigue calculando mientras se comprime. Con `cola` tareas ya en espera, quien pide otra aguarda:
    cada una tiene en memoria un cuadro entero. Un fallo al escribir (disco lleno) sale en la siguiente tarea o al cerrar."""

    def __init__(self, cola=1):
        self.q, self.error = queue.Queue(cola), None
        self.h = threading.Thread(target=self._trabaja, daemon=True)
        self.h.start()

    def _trabaja(self):
        while (f := self.q.get()) is not None:
            try:
                if self.error is None:
                    f()
            except BaseException as e:
                self.error = e
            self.q.task_done()

    def _revisa(self):
        if self.error is not None:
            e, self.error = self.error, None
            raise e

    def __call__(self, f):
        self._revisa()
        self.q.put(f)

    def esperar(self):
        self.q.join()
        self._revisa()

    def cerrar(self):
        """Termina lo pendiente. Se puede llamar dos veces."""
        if self.h.is_alive():
            self.q.put(None)
            self.h.join()
        self._revisa()

    def __enter__(self):
        return self

    def __exit__(self, tipo, *_):
        try:
            self.cerrar()
        except BaseException:
            if tipo is None:                                   # si ya se iba por otro fallo, ese es el que cuenta
                raise


def compactar(sal):
    """Los cuadros de una corrida, en el formato de ahora. Devuelve (bytes antes, bytes después)."""
    antes = despues = 0
    F = sorted((pathlib.Path(sal) / "campos").glob("f_*.npz"))
    for i, f in enumerate(F):
        antes += f.stat().st_size
        with leer(f) as D:
            if "T" in D.D.files or "vol_T" in D.D.files:       # con el nombre tal cual: sin empacar
                tmp = f.with_suffix(".tmp")
                guardar(tmp, **{k: D[k] for k in D})
                with leer(tmp) as N:                           # se comprueba antes de tocar el original
                    for k in D:
                        a, b = np.asarray(D[k], float), np.asarray(N[k], float)
                        tol = (PASO[_campo(k)] or 0) * 0.5001 + np.abs(a) * 2 ** -10.9 if _campo(k) in PASO and k != "liq_ref" else 0
                        if a.shape != b.shape or not (np.abs(a - b) <= tol).all():
                            tmp.unlink()
                            raise SystemExit(f"{f.name}: {k} no se recupera igual; ese cuadro se queda como estaba")
                e = f.stat()
                os.utime(tmp, ns=(e.st_atime_ns, e.st_mtime_ns))   # la corrida sigue siendo de cuando se hizo
                tmp.replace(f)
        despues += f.stat().st_size
        if (i + 1) % 25 == 0 or i + 1 == len(F):
            print(f"{sal}: {i + 1}/{len(F)} · {antes / 1e6:.0f} → {despues / 1e6:.0f} MB", flush=True)
    return antes, despues


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "--compactar":
        raise SystemExit(__doc__)
    for carpeta in sys.argv[2:]:
        compactar(carpeta)
