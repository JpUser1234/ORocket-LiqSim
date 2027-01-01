"""Dice qué textos de la interfaz faltan por traducir en src/app/web/locales/en.json, y cuáles sobran.

    python src/app/revisar_idioma.py            faltan y sobran; termina con error si falta algo
    python src/app/revisar_idioma.py --lista    todas las claves, una por línea

De la interfaz (src/app/web/*.js) lee las plantillas html`…` y las cadenas tx('…') y tx`…`, igual que web/idioma.js. De Python lee lo
que llega a la pantalla: errores (raise), avances (progreso), registros (print) y avisos (append).
"""
import ast
import json
import pathlib
import re
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[2]
WEB = RAIZ / "src/app/web"
VISIBLES = {"title", "alt", "titulo", "unidad", "l", "a", "placeholder", "ph", "aria-label", "k", "v", "ut"}
# se escriben igual en los dos idiomas
IGUALES = set("mm ms psi GB MB kB min USD kg cm nm rad ns kJ kW MW cm³ mm² kg/s mol bar CFD JAX CFL STEP Modal Colab Mach GPU CPU Log Tc Pc float ph "
              "MW_productos Isp Leckner cos sen msh vtu mp4 step in out nuevo pip install modal setup PLANO θ".split())
PY = ("src/app/servidor.py src/app/iniciar.py src/app/ventana.py src/app/idioma.py src/app/geom.py src/app/mallador.py src/app/mallador_arbol.py src/app/obrero.py src/remote/modal_general.py "
      "src/remote/colab_general.py src/remote/paquete.py src/sim/render_general.py src/sim/postpro_videos.py src/sim/termico_general.py src/sim/refrigeracion.py src/combustion/cfd_general.py "
      "src/combustion/cfd_general_3d.py src/combustion/cfd_arbol.py src/combustion/gotas.py src/app/gas_vista.py").split()
LETRA = re.compile(r"[^\W\d_]{2,}")


def _limpia(s):
    return re.sub(r"\s+", " ", s).strip()


def _hay_texto(clave):
    s = re.sub(r"\{\d+\}", " ", clave)
    return any(p not in IGUALES for p in LETRA.findall(s)) or bool(re.search(r"(?<![\w.])[ayo](?!\w)", s))


def _plantilla(s, i):
    """Desde el carácter siguiente al acento grave: trozos fijos, huecos (código) y posición final."""
    fijos, huecos, b = [], [], ""
    while s[i] != "`":
        if s[i] == "\\":
            b += {"n": "\n", "u": ""}.get(s[i + 1], s[i + 1])
            i += 2
        elif s.startswith("${", i):
            fijos.append(b)
            b, i, j = "", i + 2, i + 2
            prof = 1
            while prof:
                if s[i] in "'\"":
                    q = s[i]
                    i += 1
                    while s[i] != q:
                        i += 2 if s[i] == "\\" else 1
                elif s[i] == "`":
                    i = _plantilla(s, i + 1)[2] - 1
                elif s[i] == "/" and re.search(r"[(,=:?&|]\s*$", s[max(0, i - 6):i]):          # expresión regular
                    i += 1
                    while s[i] != "/":
                        i += 2 if s[i] == "\\" else 1
                prof += (s[i] == "{") - (s[i] == "}")
                i += 1
            huecos.append(s[j:i - 1])
        else:
            b += s[i]
            i += 1
    return fijos + [b], huecos, i + 1


def _segmentos(fijos):
    """Los textos entre etiquetas y los atributos visibles de una plantilla html, con los huecos numerados."""
    t = "".join(f + (f"\x01{k}\x02" if k < len(fijos) - 1 else "") for k, f in enumerate(fijos))
    out, i = [], 0
    while i < len(t):
        j = t.find("<", i)
        j = len(t) if j < 0 else j
        out.append(t[i:j])
        i = j
        while i < len(t) and t[i] != ">":
            if t[i] in "\"'":
                k = t.index(t[i], i + 1)
                m = re.search(r"([\w-]+)=$", t[j:i])
                if m and m[1] in VISIBLES:
                    out.append(t[i + 1:k])
                i = k
            i += 1
        i += 1
    for s in out:
        reales = []
        yield _limpia(re.sub("\x01(\\d+)\x02", lambda m: "{%d}" % (reales.index(m[1]) if m[1] in reales else (reales.append(m[1]), len(reales) - 1)[1]), s))


def claves_js(texto):
    """{clave: línea} de un archivo de la interfaz."""
    out, pila = {}, [(texto, 0)]
    while pila:
        s, l0 = pila.pop()
        i = 0
        while i < len(s):
            if s.startswith("//", i) and (i == 0 or s[i - 1] in " \n;"):
                i = s.find("\n", i)
                if i < 0:
                    break
                continue
            linea = l0 + s.count("\n", 0, i)
            if s[i] in "'\"":
                q, j = s[i], i + 1
                while s[j] != q:
                    j += 2 if s[j] == "\\" else 1
                if s[:i].endswith("tx("):
                    out.setdefault(_limpia(s[i + 1:j].replace("\\'", "'")), linea)
                i = j + 1
            elif s[i] == "`":
                fijos, huecos, j = _plantilla(s, i + 1)
                if s[:i].endswith("html"):
                    for c in _segmentos(fijos):
                        out.setdefault(c, linea)
                elif re.search(r"\btx$", s[max(0, i - 3):i]):
                    out.setdefault(_limpia("".join(f + ("{%d}" % k if k < len(fijos) - 1 else "") for k, f in enumerate(fijos))), linea)
                pila += [(h, linea) for h in huecos]
                i = j
            else:
                i += 1
    return {c: l + 1 for c, l in out.items() if _hay_texto(c)}


def claves_py(texto):
    """{clave: línea} de los mensajes de un archivo de Python que se ven en pantalla."""
    arbol, out = ast.parse(texto), {}

    def frase(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        if isinstance(n, ast.JoinedStr):
            k = iter(range(99))
            return "".join(v.value if isinstance(v, ast.Constant) else "{%d}" % next(k) for v in n.values)
        return None

    def recorre(n, visible):
        if isinstance(n, ast.Call):
            f = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
            if f in ("add_argument", "ArgumentParser", "di", "dice") or f.startswith("prueba"):
                return
            visible = visible or f in ("progreso", "aviso", "print", "verbo", "ValueError", "RuntimeError", "SystemExit", "T", "tr")
            if f == "append" and isinstance(n.func.value, ast.Name) and n.func.value.id == "avisos":
                visible = True
        elif isinstance(n, ast.FunctionDef) and n.name.startswith(("prueba", "_prueba")):
            return
        s = frase(n) if visible else None
        if s is not None and not s.startswith("[interfaz]") and _hay_texto(_limpia(s)) and re.search(r"[áéíóúñ«]| ", s):
            out.setdefault(re.sub(r"^[·›\s]+", "", s).strip(), n.lineno)
        for h in ast.iter_child_nodes(n):
            if not (isinstance(n, ast.JoinedStr) and isinstance(h, ast.Constant)):
                recorre(h, visible)
    recorre(arbol, False)
    return out


def main():
    d = json.loads((WEB / "locales/en.json").read_text()) if (WEB / "locales/en.json").exists() else dict(interfaz={}, python={})
    js, py = {}, {}
    for f in sorted(WEB.glob("*.js")):
        if f.name != "idioma.js":
            for c, l in claves_js(f.read_text()).items():
                js.setdefault(c, f"{f.name}:{l}")
    for f in PY:
        for c, l in claves_py((RAIZ / f).read_text()).items():
            py.setdefault(c, f"{f}:{l}")
    if "--lista" in sys.argv:
        for c, l in [*js.items(), *py.items()]:
            print(f"{l}|{c}")
        return
    falta = [(l, c) for c, l in js.items() if c not in d["interfaz"]] + [(l, c) for c, l in py.items() if c not in d["python"]]
    sobra = [c for c in d["interfaz"] if c not in js]
    for l, c in falta:
        print(f"FALTA  {l}  {c}")
    for c in sobra:
        print(f"sobra  {c}")
    print(f"{len(js)} textos de la interfaz y {len(py)} mensajes de Python: faltan {len(falta)}, sobran {len(sobra)}")
    sys.exit(bool(falta))


if __name__ == "__main__":
    main()
