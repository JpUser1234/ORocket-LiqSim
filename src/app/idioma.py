"""Idioma del programa: español o inglés.

La interfaz se traduce en el navegador (web/idioma.js) y Python siempre le habla en español: errores, avances y registros. Aquí está lo que
Python escribe o dibuja sin pasar por ella: figuras de las mallas, rótulos de los videos, la ventana de Qt, el arranque y el cuaderno de Colab.

    T("corte {0} = {1} mm", "x", 3)    el español es la clave; el inglés sale de web/locales/en.json, sección "python"
    TM(mensaje)                        un mensaje ya armado: se reconoce por su forma

El idioma se elige arriba a la derecha en el programa y se guarda en preferencias.json. Sin elegir es el del sistema: español si está en español
y si no inglés. La variable MOTOR_IDIOMA=es|en manda sobre los dos.
"""
import functools
import json
import locale
import os
import pathlib
import re

AQUI = pathlib.Path(__file__).resolve().parent
PREFERENCIAS = AQUI.parents[1] / "preferencias.json"
IDIOMAS = ("es", "en")
_HUECO = re.compile(r"\{(\d+)\}")
_ADORNO = re.compile(r"^[\s·›]*")


def idioma():
    v = os.environ.get("MOTOR_IDIOMA")
    if v not in IDIOMAS:
        try:
            v = json.loads(PREFERENCIAS.read_text()).get("idioma")
        except (OSError, ValueError, AttributeError):
            v = None
    if v not in IDIOMAS:
        s = os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or locale.getlocale()[0] or ""
        v = "es" if s.lower().startswith(("es", "spanish")) else "en"
    return v


def guardar(v):
    if v not in IDIOMAS:
        raise ValueError(f"no existe el idioma «{v}»")
    try:
        d = json.loads(PREFERENCIAS.read_text())
    except (OSError, ValueError):
        d = {}
    PREFERENCIAS.write_text(json.dumps(dict(d, idioma=v), indent=1))


@functools.lru_cache(1)
def _dic():
    try:
        return json.loads((AQUI / "web/locales/en.json").read_text(encoding="utf-8"))["python"]
    except (OSError, ValueError, KeyError):
        return {}


@functools.lru_cache(1)
def _patrones():
    out = []
    for k, en in _dic().items():
        if _HUECO.search(k):
            p = _HUECO.split(k)
            out.append((sum(map(len, p[::2])), re.compile("(.*?)".join(map(re.escape, p[::2])), re.S), [int(i) for i in p[1::2]], en))
    return sorted(out, key=lambda x: -x[0])


def _rellena(s, v):
    return _HUECO.sub(lambda m: str(v[int(m[1])]), s)


def T(clave, *v):
    if idioma() == "en":
        a = _ADORNO.match(clave)[0]
        en = _dic().get(clave[len(a):].rstrip())
        if en is not None:
            return a + _rellena(en, v) + clave[len(clave.rstrip()):]
    return _rellena(clave, v)


def TM(msg):
    if idioma() != "en" or not msg.strip():
        return msg
    a = _ADORNO.match(msg)[0]
    m = msg[len(a):]
    if m in _dic():
        return a + _dic()[m]
    for _, r, orden, en in _patrones():
        q = r.fullmatch(m)
        if q:
            v = dict(zip(orden, q.groups()))
            return a + re.sub(r"(“?)\{(\d+)\}", lambda h: h[1] + (v[int(h[2])] if h[1] else TM(v[int(h[2])])), en)
    for c in ("\n", " · "):
        if c in m:
            return a + c.join(map(TM, m.split(c)))
    return msg
