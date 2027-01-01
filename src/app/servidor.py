"""Servidor local del programa: sirve la interfaz (src/app/web) y la API que usa gmsh, el mallador y el CFD.

Solo escucha en 127.0.0.1: no se ve desde la red. Cada proyecto es una carpeta en projects/<nombre>/ con
  proyecto.json        lo que el usuario decidió (tapas, semilla, grupos, ajustes); lo escribe la interfaz
  modelo.step          copia del STEP importado
  gas_seccion.json     corte meridiano del gas (para 2D y cuña)
  gas_superficie.npz   triángulos del gas con el id de cada cara (para el mallador 3D)
  malla_*.npz / .png   mallas y sus vistas previas; cfd/ resultados del CFD
"""
import gzip
import hashlib
import http.server
import json
import mimetypes
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
SRC = AQUI.parent
RAIZ = SRC.parent
sys.path.insert(0, str(SRC))
from app.obrero import SESION, Cancelado  # noqa: E402
from app.mallador import asignacion, contornos, huella_gas  # noqa: E402
from app.trabajos import Gestor, PY  # noqa: E402
from remote.paquete import CASOS, clave as clave_dim, opciones_solver  # noqa: E402
from remote.colab_general import armar as armar_cuaderno, traer as traer_resultados  # noqa: E402
from app import gas_vista, idioma, termico_vista  # noqa: E402
from combustion import cuadros  # noqa: E402
import entradas as ENTRADAS  # noqa: E402
from entradas import REMOTO  # noqa: E402

WEB = AQUI / "web"
PROY = RAIZ / "projects"
DEMO = RAIZ / "cad" / "demo" / "motor_demo_fusionado.step"
TRABAJOS = Gestor()
T_INICIO = time.time()


def version_codigo():
    """Huella del código del programa: si el servidor que ocupa el puerto tiene otra, es de una versión anterior."""
    h = hashlib.md5()
    for f in sorted([*AQUI.glob("*.py"), *WEB.glob("*.*"), *(WEB / "locales").glob("*.json"), *(SRC / "geometry").glob("*.py"), *(SRC / "remote").glob("*.py"), SRC / "entradas.py"]):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


VERSION = version_codigo()
VERSION_GAS = 2             # sube cuando cambia cómo se calcula el gas: lo guardado por versiones anteriores se recalcula


def _num(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, pathlib.Path):
        return str(o)
    raise TypeError(type(o))


def nombre_valido(n):
    n = re.sub(r"[^\w\-. áéíóúñÁÉÍÓÚÑ]", "_", (n or "").strip())[:60].strip(" .")
    return n or "proyecto"


class Proyecto:
    def __init__(self, nombre):
        self.nombre = nombre_valido(nombre)
        self.carpeta = PROY / self.nombre
        self.carpeta.mkdir(parents=True, exist_ok=True)
        (self.carpeta / "cfd").mkdir(exist_ok=True)
        self.archivo = self.carpeta / "proyecto.json"
        self.estado = json.loads(self.archivo.read_text()) if self.archivo.exists() else {}

    def guardar(self, estado):
        self.estado = estado
        tmp = self.archivo.with_suffix(".tmp")
        tmp.write_text(json.dumps(estado, ensure_ascii=False, indent=1, default=_num))
        tmp.replace(self.archivo)

    @property
    def step(self):
        return self.carpeta / "modelo.step"


ACTUAL = {"p": None}


def proyecto():
    if ACTUAL["p"] is None:                      # al empezar, o tras borrar el que estaba abierto
        raise ValueError("no hay ningún proyecto abierto")
    return ACTUAL["p"]


# ------------------------------------------------------------------------------------------- acciones

def accion_proyectos(_):
    PROY.mkdir(exist_ok=True)
    out = []
    for d in sorted(PROY.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            j = d / "proyecto.json"
            out.append(dict(nombre=d.name, modificado=j.stat().st_mtime if j.exists() else d.stat().st_mtime,
                            step=(d / "modelo.step").exists()))
    out.sort(key=lambda o: -o["modificado"])
    return dict(proyectos=out, actual=ACTUAL["p"].nombre if ACTUAL["p"] else None)


def accion_abrir(q):
    SESION.cancelar()            # lo que estuviera calculando era del proyecto que se deja
    p = Proyecto(q.get("nombre") or "proyecto")
    ACTUAL["p"] = p
    _reenganchar(p)
    return dict(nombre=p.nombre, estado=p.estado, modelo=None, hay_step=p.step.exists(), mb=round(p.step.stat().st_size / 1e6, 1) if p.step.exists() else 0)


def accion_modelo(_):
    """Lee el STEP del proyecto abierto. Va aparte de accion_abrir: si tarda o se cancela, el proyecto ya está abierto y su
    estado no se pierde."""
    p = proyecto()
    out = dict(nombre=p.nombre, modelo=None, cuerpos=None)
    if p.step.exists():
        out["modelo"] = SESION.importar(p.step, p.estado.get("divisiones", []), p.estado.get("eje"))
        out["modelo"]["archivo"] = p.estado.get("archivo") or out["modelo"]["archivo"]
        if not p.estado.get("cuerpos"):                      # al leer el archivo ya unido, gmsh solo cuenta uno
            p.guardar(dict(p.estado, cuerpos=out["modelo"]["cuerpos"]))
        out["modelo"]["cuerpos"] = p.estado["cuerpos"]
        g = p.carpeta / "gas.json"
        if g.exists():
            G = json.loads(g.read_text())
            e = p.estado
            # se comparan los objetos (no el texto): 20 y 20.0, o -0.0 y 0, son lo mismo
            if e.get("semilla") and json.loads(G.get("clave", "null")) == json.loads(_clave_gas(
                    e["semilla"].get("punto"), [t for t in e.get("tapas", []) if t.get("on", True)], e.get("recinto"), e.get("divisiones", []), e.get("eje"), e.get("corte2d"))):
                out["gas"] = G["r"]
        out["cuerpos"] = p.estado.get("cuerpos")
    return out


def accion_guardar(q):
    n = nombre_valido(q["nombre"]) if q.get("nombre") else proyecto().nombre
    p = ACTUAL["p"]
    if p is None or p.nombre != n:               # llegó tarde: ya se había cambiado de proyecto, o ya se borró
        if not (PROY / n).is_dir():
            return dict(ok=False, t=time.time())
        p = Proyecto(n)
    p.guardar(q.get("estado", {}))
    return dict(ok=True, t=time.time())


def accion_importar(q, cuerpo=None, nombre_arch=None):
    SESION.cancelar()
    if q.get("nuevo"):                           # en un proyecto nuevo con el nombre del archivo, sin pisar el que está abierto
        base = nombre_valido(q["nuevo"])
        n, k = base, 2
        while (PROY / n).exists():
            n, k = f"{base} {k}", k + 1
        ACTUAL["p"] = Proyecto(n)
    p = proyecto()
    if q.get("demo"):
        shutil.copyfile(DEMO, p.step)
        nombre_arch = DEMO.name
    elif q.get("ruta"):
        src = pathlib.Path(q["ruta"]).expanduser()
        if not src.exists():
            raise ValueError(f"no existe {src}")
        shutil.copyfile(src, p.step)
        nombre_arch = src.name
    elif cuerpo:
        p.step.write_bytes(cuerpo)
    else:
        raise ValueError("no llegó ningún archivo")
    for f in ("gas.json", "gas_seccion.json", "gas_superficie.npz", "modelo_fusionado.brep", "modelo_sin_fusionar.brep", "pared_T.npz"):
        (p.carpeta / f).unlink(missing_ok=True)
    for f in p.carpeta.glob("vol_V*.*"):
        f.unlink()
    SESION.olvidar()
    est = dict(p.estado)
    aj = dict(est.get("ajustes") or {})
    aj["termico"] = {k: v for k, v in (aj.get("termico") or {}).items() if k != "materiales"}      # eran de las piezas anteriores
    est.update(ajustes=aj, archivo=nombre_arch or "modelo.step", cuerpos=None, divisiones=[], tapas=[], semilla=None, grupos=None, recinto=None, eje=None, corte2d=None, canales=None)
    p.guardar(est)
    return dict(nombre=p.nombre, estado=est, mb=round(p.step.stat().st_size / 1e6, 1))      # lo lee accion_modelo


# Lo que se puede borrar de un proyecto sin perder la geometría ni los contornos: clave → (qué es, archivos de su carpeta)
PARTES = {"2d": ("Corrida 2D", ["cfd/*"]), "3d": ("Corrida 3D", ["cfd3d"]), "cuna": ("Corrida de la cuña", ["cfdcuna"]),
          "termico": ("Térmico", ["termico", "pared_T.npz"]), "videos": ("Videos", ["render"]), "mallas": ("Mallas", ["malla_*.npz", "malla_*.json", "malla_*.png", "malla_*.msh", "malla_*.vtu"]),
          "remoto": ("Modal y Colab", ["modal.json", "modal_salida.log", "colab"]), "registros": ("Registros de trabajos", ["*-*-*.log", "*-*-*.progreso.json"])}


def _pesa(ruta):
    if ruta.is_symlink() or ruta.is_file():
        return ruta.lstat().st_size
    return sum(f.lstat().st_size for f in ruta.rglob("*") if f.is_symlink() or f.is_file())


def _parte(carpeta, k):
    return sorted({f for g in PARTES[k][1] for f in carpeta.glob(g)})


def _ocupado_por(carpeta):
    """Qué impide borrar cosas de este proyecto, o None."""
    for t in TRABAJOS.corriendo():
        if t.carpeta == carpeta:
            return f"«{t.titulo}» está corriendo en este proyecto"
    try:
        if json.loads((carpeta / "modal.json").read_text()).get("estado") == "corriendo":
            return "tiene una corrida andando en Modal"
    except (OSError, ValueError, AttributeError):
        pass
    return None


def accion_uso(_):
    """Cuánto ocupa cada proyecto y cada parte suya, para la ventana Proyectos."""
    out = []
    for d in sorted(PROY.iterdir()):
        if not d.is_dir() or d.is_symlink() or d.name.startswith("."):
            continue
        j = d / "proyecto.json"
        partes = {k: dict(n=v[0], bytes=sum(map(_pesa, _parte(d, k)))) for k, v in PARTES.items()}
        out.append(dict(nombre=d.name, bytes=_pesa(d), modificado=j.stat().st_mtime if j.exists() else d.stat().st_mtime, step=(d / "modelo.step").exists(),
                        impide=_ocupado_por(d), partes={k: v for k, v in partes.items() if v["bytes"]}))
    return dict(proyectos=sorted(out, key=lambda o: -o["bytes"]), libre=shutil.disk_usage(PROY).free)


def _quitar(ruta):
    shutil.rmtree(ruta) if ruta.is_dir() and not ruta.is_symlink() else ruta.unlink()


def accion_borrar(q):
    """Borra para siempre un proyecto entero (partes = "todo") o algunas de sus partes. La interfaz pide confirmación antes."""
    n, partes = q.get("nombre") or "", q.get("partes")
    d = PROY / n
    if not n or nombre_valido(n) != n or d.is_symlink() or not d.is_dir() or d.resolve().parent != PROY.resolve():
        raise ValueError(f"no hay ningún proyecto «{n}»")
    if q.get("confirmo") != n:
        raise ValueError("falta confirmar qué proyecto se borra")
    motivo = _ocupado_por(d)
    if motivo:
        raise ValueError(f"no se borró nada: {motivo}. Cancélalo o espera a que termine")
    antes = _pesa(d)
    if partes == "todo":
        abierto = ACTUAL["p"] is not None and ACTUAL["p"].nombre == n
        if abierto:                              # nada debe volver a escribir en esa carpeta
            SESION.cancelar()
            ACTUAL["p"] = None
            SESION.olvidar()
        fuera = PROY / f".borrando-{os.getpid()}-{int(time.time() * 1e3)}"
        d.rename(fuera)                          # desaparece de una vez, aunque borrar los archivos tarde o se corte
        TRABAJOS.olvidar(d)
        shutil.rmtree(fuera)
        return dict(ok=True, bytes=antes, abierto=abierto)
    if not isinstance(partes, list) or not partes or set(partes) - set(PARTES):
        raise ValueError("no se dijo qué borrar")
    for k in partes:
        for f in _parte(d, k):
            _quitar(f)
    if "registros" in partes:
        TRABAJOS.olvidar(d)
    return dict(ok=True, bytes=antes - _pesa(d), abierto=False)


def accion_salud(_):
    """Quién es este servidor. Lo pregunta otra ventana antes de usarlo (iniciar.py)."""
    return dict(programa="MotorCFD", version=VERSION, pid=os.getpid(), raiz=str(RAIZ), t_inicio=T_INICIO,
                trabajos=[t.titulo for t in TRABAJOS.corriendo() if not t.remoto])


def accion_ocupado(_):
    return dict(tarea=SESION.estado())


def accion_cortar(q):
    return dict(ok=SESION.saltar_fusion() if q.get("que") == "fusion" else SESION.cancelar())


def accion_bordes(q):
    return dict(bordes=SESION.bordes(q["cara"]))


def accion_semilla(q):
    return dict(punto=SESION.semilla(q["cara"], q.get("punto")))


def accion_dividir(q):
    p = proyecto()
    m = SESION.importar(p.step, q.get("divisiones", []), _eje_limpio(q.get("eje")))
    return dict(modelo=m)


def _eje_limpio(e):
    """{o, a} con números, o None (el automático)."""
    if not e:
        return None
    try:
        r = {k: [float(str(x).replace(",", ".")) for x in e[k]] for k in ("o", "a")}
    except (KeyError, TypeError, ValueError):
        raise ValueError("el eje necesita tres números para el punto y tres para la dirección") from None
    if any(len(v) != 3 or not np.isfinite(v).all() for v in r.values()) or np.linalg.norm(r["a"]) < 1e-9:
        raise ValueError("el eje necesita un punto y una dirección que no sea cero")
    return r


def accion_eje(q):
    e = _eje_limpio(q.get("eje"))
    return dict(SESION.poner_eje(e), dado=e)


def _corte_limpio(c):
    """Lo que del corte plano cambia su forma: {theta, desfase}, o None si el 2D es axisimétrico."""
    if not c:
        return None
    n = lambda k: float(str(c.get(k) or 0).replace(",", ".") or 0)
    return dict(theta=n("theta"), desfase=n("desfase"))


def _clave_gas(semilla, tapas, recinto, divisiones, eje=None, corte=None):
    t = [dict(id=x.get("id"), centro=x.get("centro"), normal=x.get("normal"), radio=float(x.get("radio"))) for x in tapas or []]
    r = None
    if recinto and recinto.get("on"):
        r = dict(desde=recinto.get("desde"), largo=float(recinto.get("largo", 120)), radio=float(recinto.get("radio", 60)))
    extra = ([dict(eje=eje)] if eje else []) + ([dict(corte=_corte_limpio(corte))] if corte else [])      # sin ellos, la clave de siempre
    return json.dumps([VERSION_GAS, semilla, t, r, divisiones, *extra], sort_keys=True, default=_num)


def _guardar_superficie(sup, ruta):
    """Triángulos de un volumen con el nombre de la cara de cada uno."""
    ids, xyz, tri = sup["ids"], sup["xyz"], sup["tri"]
    T = [t for t in tri.values() if len(t)]
    tt = np.concatenate([np.full(len(t), k) for k, t in tri.items() if len(t)])
    nombres = sorted(set(ids.values()))
    idx = {n: i for i, n in enumerate(nombres)}
    np.savez_compressed(ruta, xyz=xyz, tri=np.vstack(T), cara=np.array([idx[ids[int(k)]] for k in tt]), nombres=np.array(nombres))


def _tocan(tapas, r):
    """Las tapas que son borde de este volumen. Las demás cierran otro hueco: ponerlas o quitarlas no lo cambia."""
    return [t for t in tapas or [] if "tapa:" + str(t.get("id")) in (r.get("mojadas") or {}) or "tapa:" + str(t.get("id")) == r.get("boca")]


# ---------------------------------------------------------------------------- canales de refrigeración: otros huecos del mismo STEP
def _tapas_on(e):
    return [t for t in e.get("tapas") or [] if t.get("on", True)]


def _huella_canal(c, e, r):
    return _clave_gas(c["semilla"]["punto"], _tocan(_tapas_on(e), r), None, e.get("divisiones") or [])


def _canal_guardado(p, c):
    """El volumen de un canal, si se sacó y nada de lo que lo define cambió; si no, None."""
    f = p.carpeta / f"vol_{c['id']}.json"
    if not c.get("semilla") or not re.fullmatch(r"V\d+", str(c.get("id"))) or not f.exists():
        return None
    G = json.loads(f.read_text())
    tapadas = {"tapa:" + str(t["id"]) for t in _tapas_on(p.estado)}
    if any(k.startswith("tapa:") and k not in tapadas for k in (G["r"].get("mojadas") or {})):
        return None                                          # le quitaron una tapa
    return G["r"] if json.loads(G["clave"]) == json.loads(_huella_canal(c, p.estado, G["r"])) else None


def accion_canales(_):
    p = proyecto()
    return dict(canales={c["id"]: r for c in p.estado.get("canales") or [] if (r := _canal_guardado(p, c))})


def accion_canal(q):
    """Saca del STEP el volumen de un canal: el hueco de su semilla, cerrado por las mismas tapas del proyecto."""
    p = proyecto()
    c = next((c for c in p.estado.get("canales") or [] if c["id"] == q.get("id")), None)
    if c is None or not c.get("semilla") or not re.fullmatch(r"V\d+", str(c["id"])):
        raise ValueError("ese canal no tiene semilla")
    r = _canal_guardado(p, c)
    if r:
        return r
    r = SESION.gas(c["semilla"]["punto"], [{k: t[k] for k in ("id", "centro", "normal", "radio")} for t in _tapas_on(p.estado)], None, seccion=False)
    sup = r.pop("_superficie", None)
    if sup is not None:
        _guardar_superficie(sup, p.carpeta / f"vol_{c['id']}.npz")
    (p.carpeta / f"vol_{c['id']}.json").write_text(json.dumps(dict(clave=_huella_canal(c, p.estado, r), r=r), default=_num))
    return r


def _canales_termico(p):
    """Los canales encendidos, como los pide src/sim/termico_general.py."""
    e, out = p.estado, []
    T = {t["id"]: t for t in _tapas_on(e)}
    with np.load(SRC / "combustion" / "refrigerantes.npz") as D:
        fluidos = [str(k) for k in D["fluidos"]]
    for c in e.get("canales") or []:
        if not c.get("on", True):
            continue
        n = c.get("n") or c["id"]
        r = _canal_guardado(p, c)
        if not r or r.get("estado") != "cerrado":
            raise ValueError(f"«{n}»: falta sacar el canal del modelo, o cambió desde que se sacó (Refrigeración)")
        if c.get("entra") == c.get("sale") or any(c.get(k) not in T or "tapa:" + c[k] not in r["mojadas"] for k in ("entra", "sale")):
            raise ValueError(f"«{n}»: elige por qué tapa entra el líquido y por cuál sale")
        if c.get("liquido") not in fluidos:
            raise ValueError(f"«{n}»: no hay datos de ese líquido")
        tapa = lambda k: {q: T[c[k]][q] for q in ("centro", "normal", "radio")}
        v = dict(id=c["id"], n=n, tipo=c.get("tipo", "refrigerante"), liquido=c["liquido"], entrada=tapa("entra"), salida=tapa("sale"), volumen=r["volumen"],
                 T_ent=_rango(c.get("T"), 14, 900, f"«{n}»: la temperatura de entrada (K)"), p_ent_psi=_rango(c.get("p"), 15, 3000, f"«{n}»: la presión de entrada (psi)"),
                 rug_um=_rango(c.get("rug"), 0, 1000, f"«{n}»: la rugosidad (µm)"))
        if c.get("de"):
            v["de"] = c["de"]
        else:
            v["mdot"] = _rango(c.get("mdot"), 1e-6, 1e3, f"«{n}»: el caudal (kg/s)")
        out.append(v)
    return out


def accion_gas(q):
    p = proyecto()
    r = SESION.gas(q["semilla"], q.get("tapas", []), q.get("recinto"), corte=_corte_limpio(q.get("corte")))
    sup = r.pop("_superficie", None)
    if sup is not None:
        _guardar_superficie(sup, p.carpeta / "gas_superficie.npz")
    if "seccion" in r:
        eje = SESION.eje
        extra = dict(volumen=r.get("volumen", 0) + r.get("volumen_recinto", 0), semilla=q["semilla"], tapas=_tocan(q.get("tapas"), r), recinto=q.get("recinto"))
        if eje is not None:
            extra["eje"] = eje
        (p.carpeta / "gas_seccion.json").write_text(json.dumps(dict(r["seccion"], **extra), default=_num))
    d4 = (q["semilla"], q.get("tapas", []), q.get("recinto"), SESION.divisiones, q.get("eje"))
    clave = _clave_gas(*d4, q.get("corte"))
    # la malla la guarda: dice de qué gas salió. Sin el corte: cambiarlo solo invalida la malla 2D, que guarda el suyo. Y sin las tapas que
    # no tocan este gas: son de los canales de refrigeración
    r["huella"] = hashlib.md5(_clave_gas(d4[0], _tocan(d4[1], r), *d4[2:]).encode()).hexdigest()[:12]
    (p.carpeta / "gas.json").write_text(json.dumps(dict(clave=clave, r=r), default=_num))
    return r


def accion_mallar(q):
    p = proyecto()
    tipo = q.get("tipo", "2d")
    if TRABAJOS.corriendo("malla"):
        raise ValueError("ya hay un mallado corriendo")
    cmd = [PY, str(AQUI / "mallador.py"), "--proyecto", str(p.carpeta), "--tipo", tipo, "--h", str(float(q.get("h", 0.5)))]
    if q.get("n_dh"):
        cmd += ["--n-dh", str(q["n_dh"])]
    if tipo == "cuna":
        cmd += ["--k", str(int(_rango(q.get("k"), 2, 72, "cuántas veces se repite la pieza")))]
    if tipo == "3d" and q.get("adaptativa"):
        cmd += ["--adaptativa"]
        for k, lo, hi, que in (("finos", 0, 5, "cuántas veces se parte la celda"), ("gruesos", 0, 4, "cuántas veces se agranda la celda")):
            if q.get(k) is not None:
                cmd += ["--" + k, str(int(_rango(q[k], lo, hi, que)))]
        for k, lo, hi, que in (("celdas_paso", 2, 64, "las celdas a través de cada conducto"), ("cerrar", 0, 50, "el hueco que se cierra (mm)")):
            if q.get(k) not in (None, ""):
                cmd += ["--" + k.replace("_", "-"), str(_rango(q[k], lo, hi, que))]
    t = TRABAJOS.lanzar("malla", f"Malla {'cuña de %g°' % (360 / int(q['k'])) if tipo == 'cuna' else tipo.upper() + (' adaptativa' if q.get('adaptativa') else '')} · h {q.get('h', 0.5)} mm", cmd, p.carpeta, cwd=RAIZ)
    return dict(trabajo=t.id)


def _malla_vieja(p, dim):
    """Por qué la malla guardada ya no corresponde al proyecto, o None. Cambiar los parámetros de un grupo no la invalida."""
    m = json.loads((p.carpeta / f"malla_{dim}.json").read_text())
    if "asigna" not in m:
        return "la malla es de una versión anterior del programa"
    if m.get("gas") != huella_gas(p.carpeta):
        return "el volumen de gas cambió después de mallar"
    if dim == "2d" and (m.get("corte") or None) != _corte_limpio(p.estado.get("corte2d")):
        return "el corte del 2D cambió después de mallar"
    lista, mapa, _ = contornos(p.estado, list(m["asigna"]))
    if asignacion(lista, mapa, m["asigna"]) != m["asigna"]:
        return "las caras de los grupos cambiaron después de mallar"
    for c in m.get("cerradas", []):
        if lista[mapa.get(c, 1) - 1]["t"] in ("in_m", "in_p", "out"):
            return f"«{lista[mapa[c] - 1]['n']}» era pared al mallar y ahora es entrada o salida"
    return None


def accion_equipo(_):
    """Hilos y memoria de este equipo, para la ventana Ejecutar."""
    m = {}
    f = pathlib.Path("/proc/meminfo")
    if f.exists():
        m = {k: int(v.split()[0]) / 1024 for k, v in (l.split(":") for l in f.read_text().splitlines()) if k in ("MemTotal", "MemAvailable")}
    return dict(hilos=os.cpu_count(), ram_mb=round(m.get("MemTotal", 0)), libre_mb=round(m.get("MemAvailable", 0)))


def _comprobar_cfd(p, q, remoto=False):
    """Lo que tiene que cumplirse antes de correr, aquí o fuera. Devuelve qué corrida es: 2d, 3d o cuna."""
    dim = clave_dim(q.get("dim", 2))
    n, en = CASOS[dim]["n"], CASOS[dim]["en"]
    for t in TRABAJOS.corriendo("cfd"):
        if t.carpeta == p.carpeta and t.dim == dim:
            raise ValueError(f"ya hay un CFD {n} de este proyecto corriendo; cancélalo antes de lanzar otro")
        if not remoto and not t.remoto:
            raise ValueError("ya hay un CFD corriendo en este equipo; cancélalo antes de lanzar otro")
    if not (p.carpeta / f"malla_{dim}.npz").exists():
        raise ValueError(f"primero hay que mallar {en} (Geometría → Modo y malla)")
    acopl = [g["n"] for g in (p.estado.get("grupos") or []) if g.get("t") == "wall" and int((g.get("p") or {}).get("term") or 0) == 2]
    if acopl and not (p.carpeta / "pared_T.npz").exists():
        raise ValueError(f"«{acopl[0]}» usa la temperatura del térmico y todavía no hay. Ponla en «Adiabática», corre el CFD, calcula Térmico → Pared del motor y después vuelve a elegir «La del térmico»")
    motivo = _malla_vieja(p, dim)
    if motivo:
        raise ValueError(f"{motivo}: vuelve a mallar {en} antes de correr")
    if dim != "2d" and q.get("volumen", True) and not q.get("banco"):       # ≈5 bytes por celda y cuadro (src/combustion/cuadros.py); con margen
        gb = 6e-9 * json.loads((p.carpeta / f"malla_{dim}.json").read_text())["fluido"] * (float(q.get("t_fin_ms", 1)) / max(float(q.get("dt_guardar_ms", 0.025)), 1e-6) + 1)
        libre = shutil.disk_usage(p.carpeta).free / 1e9
        if gb > 0.9 * libre:
            raise ValueError(f"guardar el volumen de cada cuadro ocuparía hasta {gb:.0f} GB y en el disco quedan {libre:.0f}: guarda cuadros menos seguido o elige «Solo los cortes»")
    return dim


def accion_cfd(q):
    p = proyecto()
    dim = _comprobar_cfd(p, q)
    cmd = [PY, str(SRC / "combustion" / CASOS[dim]["solver"]), "--proyecto", str(p.carpeta)]
    cmd += opciones_solver(dict(q, dim=dim), bool(q.get("continuar")))
    t = TRABAJOS.lanzar("cfd", f"CFD {CASOS[dim]['n']} · {q.get('t_fin_ms', 1)} ms", cmd, p.carpeta, cwd=RAIZ, dim=dim)
    return dict(trabajo=t.id)


# ------------------------------------------------------------------------------------- térmico de la pared
TERMICO = str(SRC / "sim" / "termico_general.py")


_STEP = {}


def _clave_step(p):
    e = p.step.stat()
    k = (str(p.step), e.st_mtime_ns, e.st_size)
    if _STEP.get("k") != k:
        _STEP.update(k=k, v=hashlib.md5(p.step.read_bytes()).hexdigest()[:16])
    return _STEP["v"]


def accion_cuerpos(_):
    """Cuerpos del STEP sin fusionar (nombre, volumen) y la biblioteca de materiales, para asignarlos a mano."""
    p = proyecto()
    if not p.step.exists():
        raise ValueError("primero importa un STEP")
    f, clave = p.carpeta / "cuerpos.json", _clave_step(p)
    C = json.loads(f.read_text()) if f.exists() else {}
    if C.get("clave") != clave:
        r = subprocess.run([PY, TERMICO, "--cuerpos", "--proyecto", str(p.carpeta)], capture_output=True, text=True, timeout=180)
        if r.returncode or not f.exists():
            raise ValueError("no se pudieron leer los cuerpos: " + (r.stderr or r.stdout).strip()[-300:])
        C = json.loads(f.read_text())
    mats = [dict(k=k, n=m["nombre"], fuente=m["fuente"], T_lim=m["T_resistencia"], T_sol=m["T_solidus"], k300=float(np.interp(300, m["T_tabla"], m["k_tabla"])),
                 k800=float(np.interp(800, m["T_tabla"], m["k_tabla"]))) for k, m in ENTRADAS.MATERIALES.items()]
    TE = ENTRADAS.TERMICO
    with np.load(SRC / "combustion" / "refrigerantes.npz") as D:
        refr = [dict(k=str(k), n=str(n)) for k, n in zip(D["fluidos"], D["nombres"])]
    return dict(cuerpos=C["cuerpos"], materiales=mats, defecto=next(k for k, m in ENTRADAS.MATERIALES.items() if m is ENTRADAS.MATERIAL),
                valores=dict(h=TE["h_vox_mm"], t_encendido_s=TE["t_encendido_s"], t_total_s=TE["t_total_s"], T_ini=TE["T_inicial"], h_ext=TE["h_ext"], radiacion=ENTRADAS.RADIACION["modelo"],
                             refrigeracion=ENTRADAS.REFRIGERACION, refrigerantes=refr))


def accion_termico(q):
    p = proyecto()
    if TRABAJOS.corriendo("termico"):
        raise ValueError("ya hay un térmico corriendo; cancélalo antes de lanzar otro")
    dim = clave_dim(q.get("cfd", "2d"))
    if not (p.carpeta / CASOS[dim]["sal"] / "estado_final.npz").exists():
        raise ValueError(f"no hay una Corrida {CASOS[dim]['n']} guardada: el calor sale del gas de esa corrida")
    num = lambda k, lo, hi, que: _rango(q.get(k), lo, hi, que)
    cmd = [PY, TERMICO, "--proyecto", str(p.carpeta), "--cfd", dim, "--h", str(num("h", 0.1, 20, "el lado del vóxel (mm)")),
           "--t-encendido-s", str(num("t_encendido_s", 0.01, 3600, "el tiempo encendido (s)")), "--t-total-s", str(num("t_total_s", 0.01, 7200, "el tiempo total (s)")),
           "--T-ini", str(num("T_ini", 200, 2000, "la temperatura inicial (K)")), "--h-ext", str(num("h_ext", 0, 1e5, "la h exterior")),
           "--f-h", str(num("f_h", 0.05, 20, "el factor de h")), "--h-contacto", str(num("h_contacto", 0, 1e7, "la h de contacto")),
           "--radiacion", q["radiacion"] if q.get("radiacion") in ("ninguna", "gris", "leckner") else "leckner", "--materiales", json.dumps(q.get("materiales") or {}),
           "--refrigeracion", json.dumps(_canales_termico(p), ensure_ascii=False)] + (["--refrigera-apagado"] if q.get("sigue_apagado") else [])
    t = TRABAJOS.lanzar("termico", f"Térmico · {q.get('t_encendido_s')} s encendido", cmd, p.carpeta, cwd=RAIZ)
    return dict(trabajo=t.id)


def _rango(v, lo, hi, que):
    try:
        x = float(str(v).replace(",", "."))
    except ValueError:
        raise ValueError(f"{que}: «{v}» no es un número")
    if not lo <= x <= hi:
        raise ValueError(f"{que} tiene que estar entre {lo:g} y {hi:g}")
    return x


def accion_termico_malla(_):
    return termico_vista.superficie(proyecto().carpeta)


def accion_termico_T(q):
    return termico_vista.temperaturas(proyecto().carpeta, q.get("n", 0))


# ------------------------------------------------------------------------------------- el gas del CFD en 3D
def accion_gas_vista(q):
    return gas_vista.vista(proyecto().carpeta, clave_dim(q.get("dim", "2")))


def accion_gas_cuadros(q):
    return gas_vista.completos(proyecto().carpeta, clave_dim(q.get("dim", "2")))


def accion_gas_cuadro(q):
    P = [dict({k: [float(x) for x in p[k]][:3] for k in ("o", "a", "u")}, lim=[float(x) for x in p["lim"]][:4]) for p in q.get("planos", [])[:3]]
    return gas_vista.cuadro(proyecto().carpeta, clave_dim(q.get("dim", "2")), q.get("n", 0), q.get("campo", "T"), P, bool(q.get("superficie")), bool(q.get("borde", True)), bool(q.get("chorro", True)))


def accion_gas_final(q):
    return gas_vista.armar_final(proyecto().carpeta, clave_dim(q.get("dim", "2")))


# ------------------------------------------------------------------------------------- videos (ParaView)
RENDER = str(SRC / "sim" / "render_general.py")


def accion_render(q):
    p = proyecto()
    if TRABAJOS.corriendo("render"):
        raise ValueError("ya se está haciendo un video; espera a que termine o cancélalo")
    que, campo = q.get("que"), q.get("campo", "T")
    if que not in ("gas2d", "gas3d", "gascuna", "pared") or campo not in ("T", "p", "M", "Y", "G"):
        raise ValueError("no sé qué video es ese")
    for prog, paq in (("pvpython", "paraview"), ("ffmpeg", "ffmpeg")):
        if not shutil.which(prog):
            raise ValueError(f"falta instalar {paq} para hacer videos")
    alto = int(q.get("alto", 1080))
    cmd = [PY, RENDER, "--proyecto", str(p.carpeta), "--que", que, "--campo", campo, "--alto", str(alto if alto in (480, 720, 1080) else 1080),
           "--segundos", str(_rango(q.get("segundos", 8), 1, 60, "la duración del video (s)"))] + ([] if q.get("orbita", True) else ["--sin-orbita"])
    return dict(trabajo=TRABAJOS.lanzar("render", "Video · " + {"gas2d": "gas 2D", "gas3d": "gas 3D", "gascuna": "gas cuña", "pared": "pared"}[que] + ("" if que == "pared" else f" · {campo}"), cmd, p.carpeta, cwd=RAIZ).id)


def accion_videos(_):
    d = proyecto().carpeta / "render"
    V = [json.loads(f.read_text()) for f in d.glob("*.json")] if d.exists() else []
    return dict(videos=sorted((v for v in V if (d / f"{v['nombre']}.webm").exists()), key=lambda v: v["t"], reverse=True))


# ------------------------------------------------------------------------------------- Modal (GPU alquilada)
MODAL = str(SRC / "remote" / "modal_general.py")
_CUENTA = {"t": 0.0, "r": None, "lock": threading.Lock()}


def accion_modal(q):
    """Cuenta, tarifas, velocidades medidas y la corrida de este proyecto. No gasta: solo consulta."""
    p = proyecto()
    with _CUENTA["lock"]:
        if _CUENTA["r"] is None or time.time() - _CUENTA["t"] > 600 or q.get("refrescar"):
            r = subprocess.run([PY, MODAL, "cuenta"], capture_output=True, text=True, timeout=90)
            try:
                _CUENTA["r"] = json.loads(r.stdout)
            except ValueError:
                return dict(cuenta=dict(sesion=None, gpus=[], instalado=True, error=(r.stderr or r.stdout).strip()[-400:]), medidas=[], corrida=None, valores=REMOTO)
            _CUENTA["t"] = time.time()
        C = _CUENTA["r"]
    f, g = SRC / "remote" / "medidas.json", p.carpeta / "modal.json"
    return dict(cuenta=C, medidas=json.loads(f.read_text()) if f.exists() else [], corrida=json.loads(g.read_text()) if g.exists() else None, valores=REMOTO)


def _opciones(q, dim):
    o = {k: q[k] for k in ("t_fin_ms", "dt_guardar_ms", "cfl", "tau_ms", "of", "p_ini_psi", "d_turb", "reaccion", "inicial", "precision", "parar_regimen", "continuar", "volumen") if q.get(k) not in (None, "")}
    return dict(o, dim={"2d": 2, "3d": 3}.get(dim, dim))


def accion_modal_lanzar(q):
    """Lanza una corrida pagada. La ventana solo llama aquí tras marcar la casilla con el tope en USD."""
    p = proyecto()
    if not q.get("acepto"):
        raise ValueError("falta aceptar el gasto")
    tope = float(q["tope_usd"])
    if not 0.01 <= tope <= 100:
        raise ValueError("el tope tiene que estar entre 0.01 y 100 USD")
    dim = _comprobar_cfd(p, q, remoto=True)
    gpu, n = str(q["gpu"]), int(q.get("banco") or 0)
    o = dict(_opciones(q, dim), banco=n)
    cmd = [PY, MODAL, "lanzar", "--proyecto", str(p.carpeta), "--gpu", gpu, "--tope-usd", str(tope), "--opciones", json.dumps(o)]
    que = "medir velocidad" if n else f"{q.get('t_fin_ms', 1)} ms"
    t = TRABAJOS.lanzar("cfd", f"CFD {CASOS[dim]['n']} · Modal {gpu} · {que}", cmd, p.carpeta, cwd=RAIZ, remoto=True, dim=dim, al_terminar=lambda _: _CUENTA.update(t=0.0))
    return dict(trabajo=t.id)


def accion_colab(q):
    """Arma el cuaderno de Colab con la malla y el código dentro. No sale nada de este equipo: lo sube la persona."""
    p = proyecto()
    return armar_cuaderno(p.carpeta, _opciones(q, _comprobar_cfd(p, dict(q), remoto=True)))


def accion_abrir_fuera(q):
    """Abre en el navegador o en el gestor de archivos del sistema una de tres cosas fijas."""
    import webbrowser
    if q.get("que") == "colab":
        webbrowser.open("https://colab.research.google.com/")
    else:
        d = proyecto().carpeta / ("render" if q.get("que") == "videos" else "colab")
        d.mkdir(exist_ok=True)
        subprocess.Popen(["xdg-open", str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dict(ok=True)


def accion_traer(f, n):
    p = proyecto()
    zip_ = p.carpeta / "colab" / f"trayendo-{os.getpid()}-{threading.get_ident()}.zip"
    try:
        zip_.parent.mkdir(exist_ok=True)
        with open(zip_, "wb") as s:                          # se lee entero antes de contestar: si no, el navegador da un error de red
            while n > 0 and (b := f.read(min(n, 1 << 22))):
                s.write(b)
                n -= len(b)
        return _traer(p, zip_)
    finally:
        zip_.unlink(missing_ok=True)


def _traer(p, zip_):
    if any(t.carpeta == p.carpeta for t in TRABAJOS.corriendo("cfd")):
        raise ValueError("hay un CFD de este proyecto corriendo: espera a que termine o cancélalo antes de traer resultados")
    return traer_resultados(p.carpeta, zip_)


def _reenganchar(p):
    """Si el proyecto dejó una corrida andando en Modal (se cerró el programa), se vuelve a seguir. No lanza nada nuevo."""
    f = p.carpeta / "modal.json"
    if not f.exists():
        return
    R = json.loads(f.read_text())
    if R.get("estado") != "corriendo" or any(t.remoto and t.carpeta == p.carpeta for t in TRABAJOS.corriendo("cfd")):
        return
    dim = clave_dim(R["opciones"].get("dim", 3))
    TRABAJOS.lanzar("cfd", f"CFD {CASOS[dim]['n']} · Modal {R['gpu']} · {R['opciones'].get('t_fin_ms', '')} ms", [PY, MODAL, "seguir", "--proyecto", str(p.carpeta)],
                    p.carpeta, cwd=RAIZ, remoto=True, dim=dim)


def png_cuadro(n, campo, dim="2d"):
    import io
    import matplotlib
    from PIL import Image
    p = proyecto()
    sal, d3 = p.carpeta / CASOS[dim]["sal"], dim != "2d"
    info = json.loads((sal / "serie.json").read_text())["info"]
    D = cuadros.leer(sal / "campos" / f"f_{int(n):04d}.npz")
    if d3:
        fl = D["mascara"]
    else:                                       # la malla con la que se corrió; las corridas viejas no traen copia
        fl = np.load(sal / "malla.npz" if (sal / "malla.npz").exists() else p.carpeta / "malla_2d.npz")["fluido"]
        if fl.shape != D["T"].shape:
            raise ValueError("esta corrida es de otra malla: vuelve a correrla para ver sus cuadros")
    k = {"T": "T", "p": "p", "M": "M", "Y": "Yp", "G": "ut" if d3 else "w"}[campo]
    if k not in D or campo not in info["rangos"]:
        raise ValueError("esta corrida no guardó ese campo: es de antes de que se guardara")
    a = D[k] / (6894.757293168 if campo == "p" else 1.0)
    lo, hi = info["rangos"][campo]
    rgba = (matplotlib.colormaps[info["cmaps"][campo]](np.clip((a - lo) / max(hi - lo, 1e-30), 0, 1)) * 255).astype(np.uint8)
    if "liq" in D:                              # inyección líquida: las gotas, encima
        _quimica()                              # deja src/combustion/ en la ruta de importación
        from gotas import pintar_gotas
        rgba = pintar_gotas(rgba, D["liq"], float(D["liq_ref"]))
    rgba[..., 3] = np.where(fl, 255, 0)
    if d3:                                      # los cortes 3D (y los de la cuña) ya vienen armados como imagen
        img = rgba
    else:
        img = np.transpose(rgba, (1, 0, 2))[::-1]
        if not info.get("plano"):
            img = np.concatenate([img, img[::-1]], axis=0)
        if info.get("voltear"):
            img = img[:, ::-1]
    b = io.BytesIO()
    Image.fromarray(img, "RGBA").save(b, "PNG")
    return b.getvalue(), float(D["t"])


def accion_trabajos(_):
    """La cola de trabajos, y si el código que cargan este proceso o el de geometría cambió en disco después de abrirlos."""
    propios = [SRC / "entradas.py", *(f for d in ("app", "geometry", "remote") for f in (SRC / d).glob("*.py"))]
    return dict(trabajos=TRABAJOS.json(), viejo=any(f.stat().st_mtime > T_INICIO for f in propios))


def accion_cancelar(q):
    t = TRABAJOS.buscar(q.get("id"))
    if t:
        t.cancelar()
    return dict(ok=bool(t))


def accion_resultado(q):
    """Lo que dejó el último mallado / CFD en la carpeta del proyecto (para mostrarlo al abrir)."""
    p = proyecto()
    out = {}
    for k in ("malla_2d", "malla_3d", "malla_cuna", "malla_tetra"):
        j = p.carpeta / f"{k}.json"
        if j.exists():
            out[k] = json.loads(j.read_text())
    for k in ("cfd", "cfd3d", "cfdcuna", "termico"):
        j = p.carpeta / k / "serie.json"
        if j.exists():
            out[k] = json.loads(j.read_text())
    if "termico" in out and p.step.exists():
        out["termico"]["viejo"] = out["termico"]["info"].get("step") != _clave_step(p)
    return out


_EQ = {"lock": threading.Lock(), "mod": None, "hecho": {}}


def _quimica():
    if _EQ["mod"] is None:
        sys.path.insert(0, str(SRC / "combustion"))
        import reacciones as rx  # noqa: E402
        _EQ["mod"] = rx
    return _EQ["mod"]


def _con_cfd(rx, r):
    ok, nota = rx.eq.apto_cfd(rx.E.REACCIONES["presets"][r["clave"]])
    P = rx.E.REACCIONES["presets"][r["clave"]]
    editable = {k: [dict(p=c.get("p"), frac=c["frac_masa"], nombre=c["nombre"], formula="".join(f"{e}{'' if n == 1 else n}" for e, n in c["formula"].items()),
                         T_K=c["T_K"], h_kJ_mol=c["h_J_mol"] / 1e3 if "h_J_mol" in c else None, liquido=c["fase"] != "gas", vapor=c.get("vapor")) for c in P[k]]
                for k in ("oxidante", "combustible")} if P.get("usuario") else None
    import gotas as GO

    def liq(k):                                 # lo que la ficha de una entrada líquida necesita para decir velocidad, presión y tamaño de gota
        try:
            return GO.liquido(P[k])
        except ValueError as e:
            return dict(falta=str(e))
    return dict(r, cfd_ok=ok, nota_cfd=nota, usuario=bool(P.get("usuario")), editable=editable, liquido=dict(oxidante=liq("oxidante"), combustible=liq("combustible")),
                gotas=dict({k: rx.E.GOTAS[k] for k in ("Cd", "cono_deg", "d32_um")}, We=GO.WE_CRIT, k32=GO.K32))


def accion_reacciones(_):
    """Biblioteca de la ventana Reacción: los presets de entradas.REACCIONES con lo que ya calculó reacciones.py."""
    with _EQ["lock"]:
        rx = _quimica()
        R = rx.E.REACCIONES
        f = RAIZ / "results" / "reacciones.json"
        J = json.loads(f.read_text()) if f.exists() else {}
        out = []
        for k, P in R["presets"].items():
            r = (J.get("presets") or {}).get(k)
            if r is None or abs(r["OF"] - P["OF"]) > 1e-9 or abs(J.get("Pc_psi", 0) / R["Pc_psi"] - 1) > 1e-6:
                r = _resumen(rx, k, P["OF"], R["Pc_psi"])       # no está calculado, o entradas.py cambió después
            out.append(_con_cfd(rx, r))
        return dict(activa=R["activa"], Pc_psi=R["Pc_psi"], tau_ms=rx.E.OPERACION["tau_combustion_ms"], presets=out)


def _resumen(rx, clave, of, pc_psi):
    llave = (clave, round(of, 6), round(pc_psi, 4))
    if llave not in _EQ["hecho"]:
        P, PSI = rx.E.REACCIONES["presets"][clave], rx.eq.PSI
        _EQ["hecho"][llave] = rx.resumir(clave, dict(P, OF=of), pc_psi * PSI, rx.E.OPERACION["p_amb_psi"] * PSI,
                                         2 * rx.E.MOTOR["r_camara"] / 10)
    return _EQ["hecho"][llave]


RX_USUARIO = RAIZ / "reacciones_usuario.json"
PROPELENTES = SRC / "combustion" / "propelentes.json"


def _formula(t):
    """«C2H5OH» → {C: 2, H: 6, O: 1}. Solo C, H, O y N: son los elementos del equilibrio."""
    t = str(t).strip().translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉,", "0123456789."))
    f = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d+(?:\.\d+)?|)", t):
        f[el] = f.get(el, 0) + (float(n) if n else 1.0)
    if not t or re.sub(r"[A-Z][a-z]?(\d+(\.\d+)?|)", "", t) or set(f) - set("CHON"):
        raise ValueError(f"no entiendo la fórmula «{t}»: escríbela como C12H26, solo con C, H, O y N y sin paréntesis")
    return {el: int(f[el]) if f[el] == int(f[el]) else f[el] for el in "CHON" if f.get(el)}


def _lado(filas, cual, lib):
    """Componentes de un lado, tal como los espera equilibrio.reactivos_mezcla."""
    n = lambda x, que: _num(x, f"{que} del {cual}")
    out = []
    for c in filas or []:
        y = n(c.get("frac"), "la fracción en masa")
        if y <= 0:
            raise ValueError(f"cada componente del {cual} necesita una fracción en masa mayor que 0")
        if c.get("p") in lib:
            out.append(dict({k: v for k, v in lib[c["p"]].items() if k != "lado"}, frac_masa=y, p=c["p"]))
            continue
        nom, T = str(c.get("nombre") or "").strip()[:60], n(c.get("T_K"), "la temperatura")
        if not nom:
            raise ValueError(f"falta el nombre de un componente del {cual}")
        if not 1 <= T <= 1500:
            raise ValueError(f"la temperatura de «{nom}» tiene que estar entre 1 y 1500 K")
        d = dict(nombre=nom, formula=_formula(c.get("formula")), frac_masa=y, fase="líquido" if c.get("liquido", True) else "gas",
                 T_K=T, h_J_mol=n(c.get("h_kJ_mol"), "la entalpía") * 1e3, fuente="escrita a mano")
        if c.get("vapor") in lib:
            d.update(vapor=lib[c["vapor"]]["vapor"], fuente=f"escrita a mano · cp del vapor: el de {lib[c['vapor']]['nombre']}")
        out.append(d)
    if not out:
        raise ValueError(f"falta el {cual}")
    s = sum(c["frac_masa"] for c in out)
    if abs(s - 1) > 0.005:
        raise ValueError(f"las fracciones en masa del {cual} suman {s:.3f} y tienen que sumar 1")
    for c in out:
        c["frac_masa"] /= s
    return out


def _num(x, que):
    try:
        v = float(str(x).replace(",", "."))
    except ValueError:
        v = float("nan")
    if not np.isfinite(v):
        raise ValueError(f"{que}: «{x}» no es un número")
    return v


def _rx_usuario():
    return json.loads(RX_USUARIO.read_text()) if RX_USUARIO.exists() else {}


def _rx_escribir(rx, U, clave):
    if U:
        tmp = RX_USUARIO.with_suffix(".tmp")
        tmp.write_text(json.dumps(U, ensure_ascii=False, indent=1))
        os.replace(tmp, RX_USUARIO)
    else:
        RX_USUARIO.unlink(missing_ok=True)
    rx.E.REACCIONES["presets"].pop(clave, None)
    if clave in U:
        rx.E.REACCIONES["presets"][clave] = U[clave]
    for k in [k for k in _EQ["hecho"] if k[0] == clave]:
        del _EQ["hecho"][k]


def accion_propelentes(_):
    return dict(propelentes=json.loads(PROPELENTES.read_text())["propelentes"])


def accion_reaccion_guardar(q):
    """Crea o cambia una reacción del usuario (reacciones_usuario.json). Se calcula antes de guardarla: si el equilibrio no
    sale, no queda nada a medias."""
    lib = json.loads(PROPELENTES.read_text())["propelentes"]
    nombre = str(q.get("nombre") or "").strip()[:60]
    if not nombre:
        raise ValueError("ponle un nombre a la reacción")
    ox, cb = _lado(q.get("oxidante"), "oxidante", lib), _lado(q.get("combustible"), "combustible", lib)
    of = _num(q.get("OF"), "la O/F")
    if not 0.05 <= of <= 50:
        raise ValueError("la O/F tiene que estar entre 0.05 y 50")
    with _EQ["lock"]:
        rx = _quimica()
        U = _rx_usuario()
        clave = q.get("clave")
        if clave and clave not in U:
            raise ValueError("solo se pueden cambiar las reacciones que creaste tú")
        if not clave:
            clave = next(f"U{k}" for k in range(1, 10000) if f"U{k}" not in rx.E.REACCIONES["presets"])
        bo, bf = rx.atomos_por_kg(ox), rx.atomos_por_kg(cb)
        pide, da = 2 * bf[0] + bf[1] / 2 - bf[2], bo[2] - 2 * bo[0] - bo[1] / 2
        if da <= 0:
            raise ValueError("el lado oxidante no tiene oxígeno de sobra: revisa sus componentes")
        if pide <= 0:
            raise ValueError("el lado combustible no necesita oxígeno para quemarse: revisa sus componentes")
        est = pide / da
        P = dict(nombre=nombre, etiqueta="hecha por ti", OF=of, oxidante=ox, combustible=cb, usuario=True,
                 OF_barrido=sorted({round(est * k, 2) for k in (0.4, 0.55, 0.7, 0.85, 1.0, 1.2)} | {of}))
        if any(c["T_K"] < 150 for c in ox + cb):
            P["criogenico"] = True
        D = 2 * rx.E.MOTOR["r_camara"] / 10
        r = rx.resumir(clave, P, rx.E.REACCIONES["Pc_psi"] * rx.eq.PSI, rx.E.OPERACION["p_amb_psi"] * rx.eq.PSI, D)
        if not np.isfinite([r["Tc"], r["cstar"], r["Isp_amb"]]).all():
            raise ValueError("el equilibrio no converge con esos datos: revisa las entalpías y la O/F")
        U[clave] = P
        _rx_escribir(rx, U, clave)
        _EQ["hecho"][(clave, round(of, 6), round(rx.E.REACCIONES["Pc_psi"], 4))] = r
    return dict(clave=clave)


def accion_reaccion_borrar(q):
    clave = q.get("clave")
    with _EQ["lock"]:
        rx, U = _quimica(), _rx_usuario()
        if clave not in U:
            raise ValueError("solo se pueden borrar las reacciones que creaste tú")
        usan = []
        for d in sorted(PROY.iterdir()):
            try:
                if (((json.loads((d / "proyecto.json").read_text()).get("ajustes") or {}).get("reac")) or {}).get("clave") == clave:
                    usan.append(d.name)
            except (OSError, ValueError):
                pass
        if usan:
            raise ValueError(f"la usa {', '.join(usan)}: cambia antes la reacción de ese proyecto")
        del U[clave]
        _rx_escribir(rx, U, clave)
    return dict(ok=True)


def accion_equilibrio(q):
    """Resumen de una reacción a la O/F y la Pc que pida la interfaz (equilibrio propio, src/combustion/equilibrio.py)."""
    with _EQ["lock"]:
        rx = _quimica()
        clave, of, pc = q.get("clave") or rx.E.REACCIONES["activa"], float(q.get("of", 2.0)), float(q.get("pc_psi", 255.46))
        if clave not in rx.E.REACCIONES["presets"]:
            raise ValueError(f"no existe la reacción «{clave}» en entradas.REACCIONES")
        if not (0.05 <= of <= 50 and 1 <= pc <= 5000):
            raise ValueError("la O/F tiene que estar entre 0.05 y 50, y la Pc entre 1 y 5000 psi")
        t0 = time.time()
        return dict(_con_cfd(rx, _resumen(rx, clave, of, pc)), pc_psi=pc, seg=round(time.time() - t0, 2))


def accion_idioma(q):
    idioma.guardar(q.get("idioma"))
    return dict(idioma=idioma.idioma())


def _pagina():
    """index.html en el idioma elegido: la interfaz lee cuál es en <html lang>."""
    s = (WEB / "index.html").read_text(encoding="utf-8")
    return s.replace('<html lang="es">', f'<html lang="{idioma.idioma()}">').replace("Motor CFD", idioma.T("Motor CFD")).replace("Cargando…", idioma.T("Cargando…"))


GET = {"/api/proyectos": accion_proyectos, "/api/uso": accion_uso, "/api/bordes": accion_bordes, "/api/trabajos": accion_trabajos,
       "/api/salud": accion_salud, "/api/ocupado": accion_ocupado, "/api/resultado": accion_resultado, "/api/reacciones": accion_reacciones, "/api/propelentes": accion_propelentes, "/api/equipo": accion_equipo, "/api/modal": accion_modal, "/api/cuerpos": accion_cuerpos, "/api/videos": accion_videos,
       "/api/termico_malla": accion_termico_malla, "/api/termico_T": accion_termico_T, "/api/canales": accion_canales,
       "/api/gas_vista": accion_gas_vista, "/api/gas_cuadros": accion_gas_cuadros}
POST = {"/api/idioma": accion_idioma, "/api/cortar": accion_cortar, "/api/borrar": accion_borrar, "/api/modelo": accion_modelo, "/api/abrir": accion_abrir, "/api/guardar": accion_guardar, "/api/importar": accion_importar,
        "/api/semilla": accion_semilla, "/api/canal": accion_canal, "/api/dividir": accion_dividir, "/api/eje": accion_eje, "/api/gas": accion_gas, "/api/mallar": accion_mallar,
        "/api/cfd": accion_cfd, "/api/modal_lanzar": accion_modal_lanzar, "/api/colab": accion_colab, "/api/termico": accion_termico, "/api/render": accion_render, "/api/abrir_fuera": accion_abrir_fuera, "/api/cancelar": accion_cancelar, "/api/equilibrio": accion_equilibrio,
        "/api/reaccion_guardar": accion_reaccion_guardar, "/api/reaccion_borrar": accion_reaccion_borrar, "/api/gas_cuadro": accion_gas_cuadro, "/api/gas_final": accion_gas_final}


class Manejador(http.server.BaseHTTPRequestHandler):
    server_version = "MotorCFD/0.1"

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else "") and "trabajos" not in (args[0] if args else ""):
            sys.stderr.write("%s  %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _enviar(self, codigo, cuerpo, tipo="application/json; charset=utf-8", cache=False):
        if isinstance(cuerpo, str):
            cuerpo = cuerpo.encode("utf-8")
        gz = len(cuerpo) > 20000 and "gzip" in self.headers.get("Accept-Encoding", "") and not tipo.startswith(("image/", "video/"))
        if gz:
            cuerpo = gzip.compress(cuerpo, 5)
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(cuerpo)

    def _json(self, obj, codigo=200):
        self._enviar(codigo, json.dumps(obj, ensure_ascii=False, default=_num))

    def _error(self, e):
        if isinstance(e, Cancelado):
            return self._json(dict(error=str(e), cancelado=True), 409)
        traceback.print_exc()
        self._json(dict(error=str(e) or e.__class__.__name__), 400)

    def _archivo(self, ruta):
        """Un archivo del proyecto. Los reproductores piden los videos por trozos (Range) para poder saltar a cualquier punto."""
        tipo = mimetypes.guess_type(ruta.name)[0] or "application/octet-stream"
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        if not m:
            return self._enviar(200, ruta.read_bytes(), tipo)
        tam = ruta.stat().st_size
        a, b = int(m[1]), min(int(m[2] or tam - 1), tam - 1)
        if a > b:
            return self._enviar(416, "{}")
        with open(ruta, "rb") as f:
            f.seek(a)
            datos = f.read(b - a + 1)
        self.send_response(206)
        for k, v in (("Content-Type", tipo), ("Content-Length", str(len(datos))), ("Content-Range", f"bytes {a}-{b}/{tam}"), ("Accept-Ranges", "bytes"), ("Cache-Control", "no-store")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(datos)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            if u.path in GET:
                return self._json(GET[u.path](q))
            if u.path == "/api/cuadro":
                png, _ = png_cuadro(q.get("n", 0), q.get("campo", "T"), clave_dim(q.get("dim", "2")))
                return self._enviar(200, png, "image/png")
            if u.path == "/api/termico_corte":
                v = lambda k: [float(x) for x in q[k].split(",")]
                return self._enviar(200, termico_vista.corte(proyecto().carpeta, q.get("n", 0), v("o"), v("a"), v("u"), *v("lim")), "image/png")
            if u.path == "/api/archivo":
                p = proyecto()
                ruta = (p.carpeta / q["ruta"]).resolve()
                if p.carpeta.resolve() not in ruta.parents or not ruta.exists():
                    return self._enviar(404, "{}")
                return self._archivo(ruta)
            if u.path == "/api/gas_volumen":                 # sin comprimir: son varios MB y no salen de esta computadora
                return self._enviar(200, gas_vista.volumen(proyecto().carpeta, clave_dim(q.get("dim", "2")), q.get("n", 0), q.get("campo", "T")), "image/x-voxeles")
            ruta = u.path.lstrip("/") or "index.html"
            if ruta == "index.html":
                return self._enviar(200, _pagina(), "text/html; charset=utf-8")
            f = (WEB / ruta).resolve()
            if WEB.resolve() not in f.parents and f != WEB.resolve() / "index.html" or not f.is_file():
                return self._enviar(404, "no encontrado", "text/plain")
            tipo = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if f.suffix == ".js":
                tipo = "text/javascript; charset=utf-8"
            self._enviar(200, f.read_bytes(), tipo, cache="/vendor/" in u.path)
        except (BrokenPipeError, ConnectionResetError):
            pass                      # la ventana se cerró antes de recibir la respuesta
        except Exception as e:
            self._error(e)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            n = int(self.headers.get("Content-Length", 0))
            if u.path == "/api/traer":                       # con el volumen de cada cuadro son varios GB: va directo al disco
                return self._json(accion_traer(self.rfile, n))
            cuerpo = self.rfile.read(n) if n else b""
            if u.path == "/api/importar" and self.headers.get("Content-Type", "").startswith("application/octet-stream"):
                return self._json(accion_importar(q, cuerpo, urllib.parse.unquote(self.headers.get("X-Nombre", "modelo.step"))))
            datos = json.loads(cuerpo) if cuerpo else {}
            datos.update(q)
            if u.path in POST:
                return self._json(POST[u.path](datos))
            self._enviar(404, "{}")
        except (BrokenPipeError, ConnectionResetError):
            pass                      # la ventana se cerró antes de recibir la respuesta
        except Exception as e:
            self._error(e)


def servir(puerto=8765):
    viejos = RAIZ / "proyectos"                  # como se llamaba la carpeta en versiones anteriores
    if viejos.is_dir() and not PROY.exists():
        viejos.rename(PROY)
    PROY.mkdir(exist_ok=True)
    for d in PROY.glob(".borrando-*"):           # un borrado que se cortó a medias
        shutil.rmtree(d, ignore_errors=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", puerto), Manejador)
    srv.daemon_threads = True
    return srv
