"""Inyección líquida: gotas que viajan por el gas, se frenan, se calientan y se evaporan. Sirve igual para el 2D, la cuña y el 3D.

    python src/combustion/gotas.py --pruebas          # puertas: hay que pasarlas antes de usarlo

Por qué gotas y no un líquido en la malla
    Una gota mide centésimas de milímetro y una celda décimas: no se puede dibujar su superficie. Pero sí se sabe qué le pasa a una
    esfera en una corriente de gas. Se siguen «paquetes»: cada uno son n gotas iguales, con posición, velocidad, diámetro y
    temperatura propios. El gas lo resuelve la malla de siempre y los dos se hablan en cada paso.

Cómo se hablan (y por qué no se pierde nada)
    En cada paso se compara cada paquete antes y después. Lo que perdió de masa, de cantidad de movimiento y de energía es,
    con el signo cambiado, lo que gana la celda de gas donde está:   gas += −Δ[ m,  m·v,  m·(h_líq + v²/2) ].
    No hay una fórmula para la gota y otra para el gas, así que la suma de los dos se conserva a redondeo pase lo que pase.

De dónde sale cada ley
    Salida del orificio   Bernoulli entre el tanque y la salida: lo que baja la presión lo gana en velocidad, Δp = ½ρV². El orificio
                          real deja pasar una fracción Cd de lo ideal:  ṁ = Cd·A·√(2ρΔp).  Al revés, con ṁ dado, la presión de
                          alimentación es p_cámara + (ṁ/(Cd·A))²/(2ρ). La velocidad es la de llenar el orificio, V = ṁ/(ρA).
    Tamaño de gota        el gas aplasta la gota con una presión ~ρ_g·V² y la tensión superficial la sostiene con ~σ/d. El cociente es el
                          número de Weber, We = ρ_g·V²·d/σ; por encima de ~12 se rompe. Queda la mayor que aguanta: d_máx = 12σ/(ρ_g·V²).
                          Es una estimación de orden de magnitud: si hay una medida del inyector, se escribe esa.
    Tamaños distintos     Rosin–Rammler: la fracción de masa en gotas mayores que d es exp[−(d/X)^q]. Sortear u entre 0 y 1 y despejar d
                          da la distribución: d = X·(−ln u)^(1/q). El diámetro que cuenta para evaporar es el de Sauter, D32 = Σnd³/Σnd² (el
                          que tiene la misma razón volumen/área que el conjunto): D32 = X/Γ(1 − 1/q).
    Arrastre              m·dv/dt = ½ρ_g·Cd·(πd²/4)·|u−v|·(u−v), con Cd = 24/Re·(1 + 0.15·Re^0.687) (Schiller–Naumann; Stokes si Re → 0). Escrito
                          como dv/dt = (u−v)/τ, en un paso la diferencia u−v cae por exp(−Δt/τ): estable para cualquier Δt.
                          Con mucho líquido el gas de la celda pesa menos que las gotas y también se mueve: en lugar de ir hacia u, las gotas van hacia la
                          velocidad común u* = (M_g·u + Σm·k·v)/(M_g + Σm·k), k = 1 − exp(−Δt/τ). Sale de pedir que el momento que ganan las gotas,
                          Σm·k·(u*−v), sea el que pierde el gas, M_g·(u − u*). Con pocas gotas, u* = u.
    Evaporación           en la superficie el vapor está a su presión de vapor; lejos hay menos. El vapor sale por difusión y empuja al gas hacia
                          fuera (Stefan). Integrando el balance en capas esféricas:  ṁ = πd·(ρD)·Sh·ln(1 + B),  B = (Y_s − Y_∞)/(1 − Y_s).
                          Sh = 2 en reposo (difusión pura) y crece con el viento: 2 + 0.6·Re^½·Pr^⅓ (Ranz–Marshall), corregido porque el vapor que
                          sale engorda la capa límite (Abramzon–Sirignano).
    Calentamiento         el calor que llega por el mismo camino se reparte: una parte evapora y el resto calienta la gota,
                          m·c·dT/dt = Q − ṁ·L. Cuando Q = ṁ·L la gota se queda a su temperatura de bulbo húmedo y d² baja en línea recta.
    Ebullición súbita     si la gota está más caliente que la ebullición a la presión del gas (N₂O de un tanque a 39 bar en una cámara a 17), le
                          sobra calor c·(T − T_eb): hierve hasta gastarlo, con la rapidez medida por Adachi. Es la razón de que el N₂O se
                          evapore casi solo.
    Energía               h_líq(T) = h_vapor(TL) − L + c·(T − TL): bajar del vapor al líquido quita L. El calor de reacción q se ajusta para que
                          los reactivos líquidos, a la temperatura de su ficha, quemen justo a la Tc del equilibrio (que ya partía del líquido).

Lo que no hace
    Choques entre gotas, rotura después de salir, la capa de líquido pegada a la cara del inyector, el empuje de los remolinos sobre las
    gotas, ni el hervor dentro del orificio (con N₂O a su presión de vapor, Bernoulli da más caudal del que pasa de verdad).
    Al tocar una pared la gota pierde la velocidad con la que choca y sigue resbalando por ella y evaporándose: no rebota, y no forma película.
    Por encima de la presión crítica (H₂ a 17 bar) ya no hay superficie: aquí la gota se calienta hasta casi la temperatura crítica y desde ahí
    se evapora. El calor total es el correcto; el tamaño de gota pasa a ser solo una longitud de mezcla.
"""
import json
import math
import pathlib
import sys

import numpy as np
import jax
import jax.numpy as jnp

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI))
import entradas as E  # noqa: E402

PSI = 6894.757293168
RU = 8.314462618
WE_CRIT = 12.0
K32 = 1 / (math.log(1000.0) ** (1 / E.GOTAS["n_rr"]) * math.gamma(1 - 1 / E.GOTAS["n_rr"]))      # D32 / (diámetro que solo supera una milésima de la masa)
D_FIN = 1.5e-6                  # una gota así se evapora en menos de lo que tarda el gas en cruzar una celda: se pasa entera al gas


def es_liquida(c):
    return c["t"] in ("in_m", "in_p") and int((c.get("p") or {}).get("fase") or 0) == 1


def lados_liquidos(cont):
    """(oxidante, combustible): qué lados de la reacción entran líquidos."""
    k = {int((c.get("p") or {}).get("prop") or 0) for c in cont if es_liquida(c)}
    return 0 in k, 1 in k


# ------------------------------------------------------------------------------------------- propiedades
def _antoine(f):
    B = math.log(f["pc"] / 101325.0) / (1 / (f["Tn"] + f["C"]) - 1 / (f["Tc"] + f["C"]))
    return math.log(f["pc"]) + B / (f["Tc"] + f["C"]), B


def liquido(lado):
    """Propiedades de un lado de la reacción como líquido. Si son varios componentes: por masa lo que se cuenta por kilo (calor, latente,
    volumen) y, para la presión de vapor, la ley de Raoult: cada uno aporta la suya por su fracción de moles."""
    import equilibrio as eq
    F, y, x = [], [], []
    for c in lado:
        e = eq.especie_vapor(c)
        if e not in E.LIQUIDOS:
            raise ValueError(f"no hay datos del líquido «{c['nombre']}» en entradas.LIQUIDOS")
        F.append(E.LIQUIDOS[e])
        y.append(c["frac_masa"])
        x.append(c["frac_masa"] * eq.propiedades_vapor([dict(c, frac_masa=1.0)], 300.0, 1e6)["R"])
    y, x = np.array(y) / sum(y), np.array(x) / sum(x)
    m = lambda k: float(sum(a * f[k] for a, f in zip(y, F)))
    Tc = float(sum(a * f["Tc"] for a, f in zip(x, F)))
    out = dict(nombre=" + ".join(f["nombre"] for f in F), Tc=Tc, TL=m("TL"), L=m("L"), cl=m("cl"), T0=m("T0"), sigma=m("sigma"),
               rho=1 / float(sum(a / f["rho"] for a, f in zip(y, F))), T_K=float(sum(a * c["T_K"] for a, c in zip(y, lado))))
    if len(F) == 1:
        A, B = _antoine(F[0])
        return dict(out, A=A, B=B, C=F[0]["C"], pc=F[0]["pc"])
    T = np.linspace(0.55 * Tc, 0.96 * Tc, 40)
    p = sum(a * np.exp(A - B / (T + f["C"])) for a, f in zip(x, F) for A, B in [_antoine(f)])
    ln = np.log(p)                                             # ln p·(T + C) = A·(T + C) − B: lineal en A, (A·C − B) y C
    A, AC_B, C = np.linalg.lstsq(np.stack([T, np.ones_like(T), -ln], 1), ln * T, rcond=None)[0]
    return dict(out, A=float(A), B=float(A * C - AC_B), C=float(C), pc=float(math.exp(A - (A * C - AC_B) / (Tc + C))))


rho_l = lambda f, T: f["rho"] * (max(f["Tc"] - T, 0.5) / (f["Tc"] - f["T0"])) ** 0.22      # se anula en el punto crítico; exponentes
sigma_l = lambda f, T: f["sigma"] * (max(f["Tc"] - T, 0.5) / (f["Tc"] - f["T0"])) ** 1.2   # comparados con CoolProp entre T0 y 0.93·Tc
p_sat = lambda f, T: math.exp(f["A"] - f["B"] / (T + f["C"]))
T_sat = lambda f, p: f["B"] / (f["A"] - math.log(min(p, 0.98 * f["pc"]))) - f["C"]


def h_liq(f, cp_v, T, hq=0.0):
    """Entalpía del líquido en la escala del CFD, donde el vapor del reactivo vale cp·T + q."""
    return cp_v * f["TL"] + hq - f["L"] + f["cl"] * (T - f["TL"])


def ajustar_q(gas, P, liquidos):
    """q nueva para que los reactivos que entran líquidos quemen a Tc. El balance por kilo de mezcla, antes y después de quemar:
    Σ s_k·h_k(entrada) = cp_p·Tc, con h = cp·T_ref + q si k entra como gas y h = h_líq(T_K) si entra líquido."""
    q = gas["cp"][3] * gas["Tc"]
    for k, (s, lado) in enumerate(((gas["so"], "oxidante"), (gas["sf"], "combustible"))):
        q -= s * (h_liq(f := liquido(P[lado]), gas["cp"][k], f["T_K"]) if liquidos[k] else gas["cp"][k] * gas["T_ref"])
    return dict(gas, q=float(q), liquidos=[bool(x) for x in liquidos])


def tamano(f, T, V, rho_g, D_or):
    """D32 estimado: la gota más grande que aguanta el viento (We = 12) tomada como la que solo supera una milésima de la masa."""
    d_max = WE_CRIT * sigma_l(f, T) / (rho_g * max(V, 1.0) ** 2)
    lo, hi = (x * 1e-6 for x in E.GOTAS["d32_um"])
    return float(np.clip(K32 * min(d_max, D_or), lo, hi))


# ------------------------------------------------------------------------------------------- de la malla a lo que las gotas necesitan
def _tabla_arbol(M):
    """Lo mismo para la malla adaptativa. `raiz`: una entrada por cubo grande (con un margen de uno); `hijos`: las 8 partes de cada cubo partido.
    Cada entrada es una celda (≥ 0), −1 = pared, −2 = más allá de una salida, o −3 − n: seguir en el cubo partido n."""
    niv, ijk, cod = [M["nivel"].astype(int)], [M["ijk"].astype(np.int64)], [np.arange(M["N"])]
    for d, D in enumerate(M["dirs"]):                          # lo que hay del otro lado de cada cara de salida
        b = D["borde"][D["tipo"] == 4]
        s = M["H0"] / 2.0 ** D["lf"][b]
        x = D["pos"][D["tipo"] == 4].copy()
        x[:, d] -= 0.5 * s * D["lado"][D["tipo"] == 4]
        niv.append(D["lf"][b].astype(int)); ijk.append(np.floor(x / s[:, None]).astype(np.int64)); cod.append(np.full(len(b), -2))
    niv, ijk, cod = np.concatenate(niv), np.concatenate(ijk), np.concatenate(cod)
    ijk = ijk + (1 << niv)[:, None]                            # el margen: un cubo grande de cada lado
    L = int(niv.max())
    n0 = (ijk >> niv[:, None]).max(0) + 2
    clave = lambda q: (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    part = [np.unique(np.concatenate([ijk[niv > l] >> (niv[niv > l] - l)[:, None], np.zeros((0, 3), np.int64)]), axis=0) for l in range(L)]
    ini = np.cumsum([0] + [len(p) for p in part])
    raiz, hijos = np.full(n0, -1, np.int64), np.full((max(ini[-1], 1), 8), -1, np.int64)
    num = [(np.sort(clave(p)), np.argsort(clave(p))) for p in part]

    def pon(l, q, v):
        """Escribe v en la casilla del cubo q de nivel l."""
        if l == 0:
            raiz[tuple(q.T)] = v
        else:
            c, o = num[l - 1]
            hijos[ini[l - 1] + o[np.searchsorted(c, clave(q >> 1))], (q[:, 0] & 1) * 4 + (q[:, 1] & 1) * 2 + (q[:, 2] & 1)] = v
    for l in range(L + 1):
        for m in (cod == -2, cod >= 0):                        # el gas al final: manda sobre la marca de salida
            m = m & (niv == l)
            pon(l, ijk[m], cod[m])
        if l < L:
            pon(l, part[l], -3 - ini[l] - np.arange(len(part[l])))
    return dict(raiz=raiz, hijos=hijos)


def _tabla(M):
    """Tabla de celdas con un margen de una: número de celda, −1 = pared, −2 = más allá de una salida."""
    h = M["h"]
    if M.get("arbol"):
        return _tabla_arbol(M)
    if "dirs" not in M:                                        # 2D: celda = i·nr + j
        nx, nr = M["nx"], M["nr"]
        T = np.full((nx + 2, nr + 2), -1, np.int64)
        T[1:-1, 1:-1] = np.where(M["fl"], np.arange(nx * nr).reshape(nx, nr), -1)
        for d, b, l in ((0, M["bx"], M["B"]["x"]["lado"]), (1, M["br"], M["B"]["r"]["lado"])):
            i, j = np.nonzero(M["cod"][b] == 4)
            # la celda que NO es gas a un lado de la cara de salida
            fuera = (l[i, j] < 0).astype(int)
            a = (i + fuera, j + 1) if d == 0 else (i + 1, j + fuera)
            T[a] = np.where(T[a] < 0, -2, T[a])
        return T
    T = np.pad(M["num"].astype(np.int64), [(1, 1), (1, 1), (0, 0)] if M.get("cil") else 1, constant_values=-1)
    for d, D in enumerate(M["dirs"]):
        m = D["tipo"] == 4
        if not m.any():
            continue
        p, l = D["pos"][m], D["lado"][m]
        if M.get("cil"):
            C = M["cil"]
            q = np.stack([p[:, 0], np.hypot(p[:, 1], p[:, 2]), np.arctan2(p[:, 2], p[:, 1])], 1)
            if d == 2:                                         # una salida en una cara θ no se da con salidas de revolución
                continue
            q[:, d] -= 0.5 * h * l
            i, j = np.floor(q[:, 0] / h).astype(int) + 1, np.floor(q[:, 1] / h).astype(int) + 1
            nt = C["nth"][np.clip(j - 1, 0, len(C["nth"]) - 1)]
            a = (i, j, np.minimum((np.mod(q[:, 2] - C["th0"], C["ang"]) / C["ang"] * nt).astype(int), nt - 1))
        else:
            q = p.copy(); q[:, d] -= 0.5 * h * l
            a = tuple((np.floor(q / h).astype(int) + 1).T)
        T[a] = np.where(T[a] < 0, -2, T[a])
    return T


def _bocas(M, k):
    """Caras de la entrada k: centro, dirección del chorro, hacia dentro, dos medios lados (todo en ejes fijos) y peso (área)."""
    h = M["h"]
    P = {x: [] for x in ("pos", "dir", "e", "t1", "t2", "A", "c")}
    if "dirs" not in M:                                        # 2D: en el plano (s, r); el ángulo se sortea al inyectar
        pl = M.get("plano")
        for d, b, B in ((0, M["bx"], M["B"]["x"]), (1, M["br"], M["B"]["r"])):
            i, j = np.nonzero(b == k)
            l = B["lado"][i, j]
            e = np.zeros((len(i), 3)); e[:, d] = l
            pos = np.stack([(i + 0.5 * d) * h, (j + 0.5 * (1 - d)) * h, 0.0 * i], 1)
            v = e.copy(); v[:, 2] = B["Tw"][i, j] if not pl else 0.0
            t = np.zeros((len(i), 3)); t[:, 1 - d] = h / 2
            ci, cj = (i if d == 0 else i) - ((d == 0) & (l < 0)), j - ((d == 1) & (l < 0))
            for x, y in (("pos", pos), ("dir", v), ("e", e), ("t1", t), ("t2", 0 * t), ("A", B["Ab"][i, j] * (1.0 if pl else pos[:, 1])), ("c", ci * M["nr"] + cj)):
                P[x].append(y)
    else:
        for d, D in enumerate(M["dirs"]):
            m = D["tag"] == k
            n = int(m.sum())
            e, t1, t2 = (np.zeros((n, 3)) for _ in range(3))
            e[:, d] = D["lado"][m]
            t1[:, (d + 1) % 3] = t2[:, (d + 2) % 3] = h / 2
            pos, v, A = D["pos"][m], D["dirv"][m], D["peso"][m] * h * h
            if M.get("arbol"):                                 # cada cara con su lado; e lleva la escala para entrar 0.3 celdas de las suyas
                s = np.sqrt(D["A"][D["borde"]][m])
                A = D["peso"][m] * s * s
                e, t1, t2 = (q * (s / h)[:, None] for q in (e, t1, t2))
            if M.get("cil"):
                th = np.arctan2(pos[:, 2], pos[:, 1])
                Ac = D["A"][D["borde"]][m]
                A = D["peso"][m] * Ac
                if d < 2:                                      # el lado en θ mide r·Δθ = área/h
                    (t1 if d == 1 else t2)[:, 2] = Ac / h / 2
                gl = lambda a: np.stack([a[:, 0], a[:, 1] * np.cos(th) - a[:, 2] * np.sin(th), a[:, 1] * np.sin(th) + a[:, 2] * np.cos(th)], 1)
                e, t1, t2, v = gl(e), gl(t1), gl(t2), gl(v)
            for x, y in (("pos", pos), ("dir", v), ("e", e), ("t1", t1), ("t2", t2), ("A", A), ("c", np.maximum(D["L"][D["borde"]], D["R"][D["borde"]])[m])):
                P[x].append(y)
    P = {x: np.concatenate(y) for x, y in P.items()}
    P["dir"] = P["dir"] / np.maximum(np.linalg.norm(P["dir"], axis=1, keepdims=True), 1e-30)
    return P


def _lamina(M, B, lam, nombre):
    """Las caras de una entrada por donde sale una lámina pegada a la pared de afuera. Un inyector con giro no llena su salida: la centrífuga
    aplasta el líquido contra la pared y deja un hueco de gas en el centro. lam: grosor de la lámina (m); lo menos, una celda."""
    if "dirs" not in M:                                        # 2D: la segunda coordenada ya es el radio
        r = np.abs(B["pos"][:, 1])
    else:
        if M["eje"] is None and not M.get("cil"):
            raise SystemExit(f"«{nombre}»: el grosor de la lámina necesita un eje de revolución")
        o, a = (np.zeros(3), np.array([1.0, 0, 0])) if M.get("cil") else M["eje"]
        q = B["pos"] - o
        r = np.linalg.norm(q - (q @ a)[:, None] * a, axis=1)
    s = 2 * np.linalg.norm(np.maximum(np.abs(B["t1"]), np.abs(B["t2"])), axis=1) / math.sqrt(2)      # lado de cada cara
    con = B["A"] > 1e-6 * B["A"].max()
    borde = float((r + 0.25 * s)[con].max())
    m = con & (r >= borde - np.maximum(lam, s))
    return {k: v[m] for k, v in B.items()}


def gradiente_pared(M):
    """2D: hacia dónde está el gas junto a cada pared. La escalera de celdas, suavizada, recupera la inclinación de la pared de verdad."""
    from scipy.ndimage import gaussian_filter
    fl, nr, plano = M["fl"], M["nr"], M.get("plano")
    s = gaussian_filter(np.pad((fl if plano else np.concatenate([fl[:, ::-1], fl], 1)).astype(float), 6), 2.0)
    return [g[6:-6, (6 if plano else 6 + nr):-6] for g in np.gradient(s)]


def _normales(M):
    """Normal de la pared (hacia el gas) en cada celda que la toca, en las direcciones de la celda; cero en las demás. (3, celdas)"""
    if "dirs" not in M:
        fl = M["fl"]
        q = np.pad(fl, 1, constant_values=False)
        if not M.get("plano"):
            q[:, 0] = True                                     # el eje no es pared
        junto = fl & ~(q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:])
        n = np.stack([*gradiente_pared(M), 0.0 * fl]) * junto
        n = n.reshape(3, -1)
    else:
        n = np.zeros((3, M["N"]))
        for D in M["dirs"]:
            m = D["tipo"] != 4
            A = D["peso"] * (D["A"][D["borde"]] if "A" in D else 1.0)
            np.add.at(n, (slice(None), np.maximum(D["L"], D["R"])[D["borde"]][m]), (D["n_in"] * A[:, None])[m].T)
        if M.get("corte"):
            np.add.at(n, (slice(None), M["corte"]["c"]), M["corte"]["S"])
    L = np.linalg.norm(n, axis=0)
    return np.where(L > 1e-9 * max(L.max(), 1e-300), n / np.maximum(L, 1e-300), 0.0)


def preparar(M, gas, P, p_ini, carpeta=None, verbo=print):
    """Lo de cada entrada líquida (caudal, orificio, tamaño, bocas), o None si todas son de gas. gas ya trae la q ajustada."""
    quien = [k for k, c in enumerate(M["cont"], start=1) if es_liquida(c)]
    if not quien:
        return None
    tipo = "2d" if "dirs" not in M else "cuna" if M.get("cil") else "arbol" if M.get("arbol") else "3d"
    cad = {}
    f = pathlib.Path(carpeta or ".") / f"malla_{tipo}.json"
    if carpeta and f.exists():                                 # el área de verdad del orificio: la de los vóxeles baila con h
        cad = {c["id"]: c.get("area_cad") for c in json.loads(f.read_text()).get("contornos", [])}
    G = []
    for k in quien:
        c = M["cont"][k - 1]
        p = c.get("p") or {}
        def g(key, d):
            v = str(p.get(key) if p.get(key) is not None else "").replace(",", ".").strip()
            return float(v) if v else d
        sp = int(p.get("prop") or 0)
        if sp > 1:
            raise SystemExit(f"«{c['n']}»: una entrada líquida lleva oxidante o combustible, no la mezcla de los dos")
        try:
            F = liquido(P[("oxidante", "combustible")[sp]])
        except ValueError as e:
            raise SystemExit(f"«{c['n']}»: {e}. Ponla como gas o añade sus datos")
        if not (M["area"] if tipo == "2d" else M["area_p"])[k] > 0:
            if M.get("plano"):
                continue
            raise SystemExit(f"la entrada «{c['n']}» no tiene caras en esta malla")
        T = g("T", None) if c["t"] == "in_m" else g("T0", None)
        T = F["T_K"] if T is None else T
        if T >= 0.97 * F["Tc"]:
            raise SystemExit(f"«{c['n']}»: a {T:.0f} K no hay {F['nombre']} líquido (su punto crítico está a {F['Tc']:.0f} K). Baja T o ponla como gas")
        A = g("A_or", 0.0) * 1e-6 or (float(M["area"][k]) if tipo == "2d" else (cad.get(c.get("id")) or 0) * 1e-6 or float(M["area_p"][k]))
        Cd, rl = g("Cd", E.GOTAS["Cd"]), g("rhol", 0.0) or rho_l(F, T)
        if c["t"] == "in_m":
            md, p0 = g("m", 0.5), 0.0
        else:
            p0 = g("p0", 300) * PSI
            md = Cd * A * math.sqrt(2 * rl * max(p0 - p_ini, 0.0))
        V, D_or = md / (rl * A), math.sqrt(4 * A / math.pi)
        d32 = g("d32", 0.0) * 1e-6
        est = not d32
        rg = p_ini / (gas["R"][3] * gas["Tc"])
        d32 = d32 or tamano(F, T, V, rg, D_or)
        B = _bocas(M, k)
        lam = g("lam", E.GOTAS["lamina_mm"]) * 1e-3
        if lam > 0:
            B = _lamina(M, B, lam, c["n"])
        ps = p_sat(F, T)
        alim = p_ini + (md / (Cd * A)) ** 2 / (2 * rl)
        G.append(dict(F, k=k, n=c["n"], sp=sp, T=T, A_or=A, Cd=Cd, rl=rl, m=md if c["t"] == "in_m" else 0.0, p0=p0, d32=d32, est=est, V=V,
                      cono=math.radians(g("cono", E.GOTAS["cono_deg"])), cpv=gas["cp"][sp], Rv=gas["R"][sp], bocas=B, id=c.get("id")))
        verbo(f"  «{c['n']}» entra líquida: {F['nombre']} a {T:.0f} K · {md:.4g} kg/s por {A * 1e6:.2f} mm² → {V:.1f} m/s · pide {alim / PSI:.0f} psi de alimentación "
              f"con la cámara a {p_ini / PSI:.0f} · gotas D32 {d32 * 1e6:.0f} µm{' (estimado)' if est else ''}", flush=True)
        x = F["cl"] * (T - T_sat(F, p_ini)) / F["L"]
        if x > 0:
            verbo(f"    a {p_ini / PSI:.0f} psi hierve a {T_sat(F, p_ini):.0f} K: le sobra calor para evaporar sola el {100 * min(x, 1):.0f} %", flush=True)
        if (p0 or alim) < ps:
            verbo(f"    AVISO: su presión de vapor a {T:.0f} K es {ps / PSI:.0f} psi, más que la de alimentación: llega hirviendo al orificio y "
                  f"{'pasa menos caudal' if p0 else 'pide más presión'} que con Bernoulli", flush=True)
    return dict(grupos=G, tipo=tipo, tabla=_tabla(M), Np=int(E.GOTAS["parcelas"]), nb=int(E.GOTAS["lote"]), vida=E.GOTAS["vida_ms"] * 1e-3, n_rr=float(E.GOTAS["n_rr"])) if G else None


# ------------------------------------------------------------------------------------------- las leyes
def tasas(f, T, d, dv, Tg, p, Yk, cpg, Rg, rg):
    """Lo que le pasa a UNA gota. f: propiedades del líquido. Devuelve ṁ de evaporación y de ebullición súbita (kg/s), calor que le llega (W),
    su conductancia térmica (W/K) y el tiempo τ en que toma la velocidad del gas."""
    pcs = jnp.minimum(p, 0.98 * f["pc"])
    Tb = f["B"] / (f["A"] - jnp.log(pcs)) - f["C"]
    X = jnp.minimum(jnp.exp(f["A"] - f["B"] / (jnp.maximum(T, 1.0) + f["C"])) / p, 1.0)
    Ys = jnp.minimum(X * Rg / (X * Rg + (1 - X) * f["Rv"]), 0.999)      # de moles a masa: M = Ru/R
    Yk = jnp.minimum(Yk, Ys)                                             # no se condensa sobre la gota
    # película: a un tercio del camino entre la superficie y el gas
    Tf = T + (Tg - T) / 3
    Yf = Ys + (Yk - Ys) / 3
    cpf, Rf = Yf * f["cpv"] + (1 - Yf) * cpg, Yf * f["Rv"] + (1 - Yf) * Rg
    gam = cpf / (cpf - Rf)
    Pr = 4 * gam / (9 * gam - 5)
    mu = 46.6e-10 * 17.857967 * jnp.sqrt(8314.462618 / Rf) * (1.8 * Tf) ** 0.6
    Re = rg * dv * d / mu
    x = jnp.log1p((Ys - Yk) / (1 - Ys))                                  # ln(1 + B)
    B = jnp.expm1(x)
    FB = jnp.where(B > 1e-6, (1 + B) ** 0.7 * x / jnp.maximum(B, 1e-6), 1.0)
    Sh = 2 + 0.6 * jnp.sqrt(Re) * Pr ** (1 / 3) / FB
    g0 = jnp.pi * d * mu / Pr * Sh                                       # πd·(ρD)·Sh, con ρD = k/cp = µ/Pr (Le = 1)
    fi = f["cpv"] / cpf
    y = fi * x
    Q = g0 * cpf * (Tg - T) * jnp.where(y > 1e-6, y / jnp.expm1(jnp.maximum(y, 1e-6)), 1.0)      # el vapor que sale estorba al calor que entra
    dT = jnp.maximum(T - Tb, 0.0)
    al = 1e3 * jnp.where(dT < 5, 0.76 * (dT + 1e-12) ** 0.26, jnp.where(dT < 25, 0.027 * dT ** 2.33, 13.8 * (dT + 1e-12) ** 0.39))      # Adachi, W/(m²·K)
    L = f["L"] + (f["cpv"] - f["cl"]) * (T - f["TL"])
    L = jnp.maximum(L, 0.05 * f["L"])
    m_sub = jnp.pi * d * d * al * dT / L
    Cd = jnp.where(Re < 1000, 24 / jnp.maximum(Re, 1e-9) * (1 + 0.15 * Re ** 0.687), 0.44)
    tau = 4 * f["rl"] * d / (3 * rg * Cd * jnp.maximum(dv, 1e-9))
    tau = jnp.where(Re < 1e-3, f["rl"] * d * d / (18 * mu), tau)
    return g0 * x, m_sub, Q, g0 * cpf, tau, L


# ------------------------------------------------------------------------------------------- el solver de gotas
def construir(M, G, S, orden, gas, V_cel, U_tipo):
    """G: de preparar(). orden: dónde está cada cosa en W y U, dict(v=(3 índices: axial/x, radial/y, tangencial/z), p=…, Y=(Yo, Yf, Ya)).
    V_cel: volumen de cada celda (motor entero). Devuelve iniciar(), paso(U, P, W, dt) y medir(P)."""
    gr = G["grupos"]
    K, Np, nb, h = len(gr), G["Np"], G["nb"], M["h"]
    f8 = lambda a: jnp.asarray(a, jnp.float64)
    prop = {x: f8([g[x] for g in gr]) for x in ("A", "B", "C", "pc", "TL", "L", "cl", "rl", "cpv", "Rv")}
    hq = f8([g["cpv"] * g["TL"] + gas["q"] - g["L"] - g["cl"] * g["TL"] for g in gr])      # h_líq(T) = hq + cl·T
    sp = jnp.asarray([g["sp"] for g in gr], jnp.int32)
    T_in, m_in, p0, A_or, Cd = (f8([g[x] for g in gr]) for x in ("T", "m", "p0", "A_or", "Cd"))
    X_rr = f8([g["d32"] * math.gamma(1 - 1 / G["n_rr"]) for g in gr])
    ccono = jnp.cos(f8([g["cono"] for g in gr]))
    bo = [{x: f8(y) for x, y in g["bocas"].items() if x not in ("c", "A")} for g in gr]
    acum = [f8(np.cumsum(g["bocas"]["A"]) / np.sum(g["bocas"]["A"])) for g in gr]
    V_cel = np.asarray(V_cel, float).reshape(-1)
    N = len(V_cel)
    Dt_iny = nb * K * G["vida"] / Np
    tipo = G["tipo"]
    curvo = tipo == "cuna" or (tipo == "2d" and not M.get("plano"))
    if tipo == "arbol":
        H0, L_ = M["H0"], M.get("Lmax", int(M["nivel"].max()))
    else:
        tab = jnp.asarray(G["tabla"], jnp.int32)
        nt_ = tab.shape
    if tipo == "cuna":
        C = M["cil"]
        nth = jnp.asarray(np.concatenate([[C["nth"][0]], C["nth"], [C["nth"][-1]]]), jnp.int32)
        ang, th0 = C["ang"], C["th0"]
    iv, ip, iY = jnp.asarray(orden["v"]), orden["p"], jnp.asarray(orden["Y"])
    con_pluma = M.get("pluma") is not None

    def de_malla(M, V, tab, celdas=None):
        """Lo que cambia si cambia la malla. V: volumen de cada celda (con las ficticias, si las hay). celdas: las que tocan cada entrada."""
        lle = lambda a, v: np.concatenate([a, np.full(a.shape[:-1] + (len(V) - a.shape[-1],), v, a.dtype)], -1)
        cel = celdas or [np.unique(g["bocas"]["c"]) for g in gr]
        Z = dict(V_cel=f8(V), n_par=f8(lle(_normales(M), 0.0)), ci=np.concatenate(cel), cg=np.concatenate([np.full(len(c), i) for i, c in enumerate(cel)]),
                 cw=np.concatenate([V[c] / V[c].sum() for c in cel]))                    # presión junto a cada entrada: media de sus celdas
        if M.get("corte"):                                     # celdas cortadas: cada una con quien está fundida, y el volumen de las dos
            Z.update(fund=jnp.asarray(np.concatenate([M["corte"]["raiz"], np.arange(M["N"], len(V))]), jnp.int32), V_gr=f8(np.concatenate([M["corte"]["Vg"], V[M["N"]:]])))
        if con_pluma:
            Z["pl"] = jnp.asarray(np.concatenate([lle(np.asarray(M["pluma"]).reshape(-1), False), [False]]))
        if tipo == "arbol":
            Z.update(raiz=jnp.asarray(tab["raiz"], jnp.int32), hijos=tab["hijos"])
            if M.get("Lmax"):                                  # con espacio de sobra, para no recompilar cuando la malla cambie
                n = max(4096, 2 * len(Z["ci"]))
                Z.update({k: np.concatenate([Z[k], np.full(n - len(Z[k]), v)]) for k, v in (("ci", 0), ("cg", 0), ("cw", 0.0))})
                m = 1 << math.ceil(math.log2(1.3 * len(Z["hijos"])))
                Z["hijos"] = np.concatenate([Z["hijos"], np.full((m - len(Z["hijos"]), 8), -1)])
            Z["hijos"] = jnp.asarray(Z["hijos"], jnp.int32)
        return dict(Z, ci=jnp.asarray(Z["ci"], jnp.int32), cg=jnp.asarray(Z["cg"], jnp.int32), cw=f8(Z["cw"]))

    def a_q(X):
        return jnp.stack([X[0], jnp.hypot(X[1], X[2]), jnp.arctan2(X[2], X[1])]) if curvo else X

    def de_q(q):
        return jnp.stack([q[0], q[1] * jnp.cos(q[2]), q[1] * jnp.sin(q[2])]) if curvo else q

    def a_local(v, q):
        if not curvo:
            return v
        c, s = jnp.cos(q[2]), jnp.sin(q[2])
        return jnp.stack([v[0], v[1] * c + v[2] * s, v[2] * c - v[1] * s])

    def a_fijo(v, q):
        if not curvo:
            return v
        c, s = jnp.cos(q[2]), jnp.sin(q[2])
        return jnp.stack([v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c])

    def celda(q, mz=None):
        if tipo == "arbol":
            raiz, hijos = mz["raiz"], mz["hijos"]
            z = q / H0 + 1.0
            i = [jnp.clip(jnp.floor(z[k]).astype(jnp.int32), 0, raiz.shape[k] - 1) for k in range(3)]
            c = raiz[i[0], i[1], i[2]]
            for l in range(1, L_ + 1):                         # bajar un nivel por vuelta hasta llegar a una celda
                b = [jnp.floor(z[k] * 2 ** l).astype(jnp.int32) & 1 for k in range(3)]
                c = jnp.where(c <= -3, hijos[jnp.maximum(-3 - c, 0), 4 * b[0] + 2 * b[1] + b[2]], c)
            return c
        i = jnp.clip(jnp.floor(q[0] / h).astype(jnp.int32) + 1, 0, nt_[0] - 1)
        j = jnp.clip(jnp.floor(q[1] / h).astype(jnp.int32) + 1, 0, nt_[1] - 1)
        if tipo == "2d":
            return tab[i, j]
        if tipo == "3d":
            return tab[i, j, jnp.clip(jnp.floor(q[2] / h).astype(jnp.int32) + 1, 0, nt_[2] - 1)]
        n = nth[j]
        return tab[i, j, jnp.minimum((jnp.mod(q[2] - th0, ang) / ang * n).astype(jnp.int32), n - 1)]

    def caudal(W, mz):
        pl_ = jnp.zeros(K).at[mz["cg"]].add(mz["cw"] * W[ip].reshape(-1)[mz["ci"]].astype(jnp.float64))
        md = jnp.where(p0 > 0, Cd * A_or * jnp.sqrt(2 * prop["rl"] * jnp.maximum(p0 - pl_, 0.0)), m_in)
        return md, pl_

    def iniciar(semilla=0):
        z = jnp.zeros(Np)
        return dict(X=jnp.zeros((3, Np)), v=jnp.zeros((3, Np)), m=z, n=z, T=z + 300.0, g=jnp.zeros(Np, jnp.int32), c=jnp.zeros(Np, jnp.int32),
                    acum=jnp.zeros(K), t=jnp.zeros(()), iny=jnp.zeros(K), ev=jnp.zeros(()), fuera=jnp.zeros(()), sal_m=jnp.zeros(()), sal_p=jnp.zeros(3),
                    llave=jax.random.PRNGKey(semilla))

    def inyectar(P, md, mz):
        """Convierte lo acumulado de cada entrada en nb paquetes, en huecos libres. Si no hay huecos, lo acumulado espera."""
        libres = jnp.nonzero(P["m"] <= 0, size=nb * K, fill_value=-1)[0]
        hay = libres[-1] >= 0
        llave, k1 = jax.random.split(P["llave"])
        u = jax.random.uniform(k1, (K, 7, nb), dtype=jnp.float64)
        Q = {x: [] for x in ("X", "v", "m", "n", "T", "g", "c")}
        for k in range(K):
            r = u[k]
            b = bo[k]
            f = jnp.minimum(jnp.searchsorted(acum[k], r[0]), acum[k].shape[0] - 1)
            centro = b["pos"][f] + 0.3 * h * b["e"][f]
            X = centro + (2 * r[1:2].T - 1) * b["t1"][f] + (2 * r[2:3].T - 1) * b["t2"][f]
            e = b["dir"][f]
            # abrir el chorro: dirección al azar dentro de un cono, igual de probable en cada trozo de ángulo sólido
            a = jnp.where(jnp.abs(e[:, :1]) < 0.9, jnp.array([[1.0, 0.0, 0.0]]), jnp.array([[0.0, 1.0, 0.0]]))
            b1 = jnp.cross(a, e); b1 = b1 / jnp.linalg.norm(b1, axis=1, keepdims=True)
            b2 = jnp.cross(e, b1)
            cd = 1 - r[3] * (1 - ccono[k]); sd = jnp.sqrt(jnp.maximum(1 - cd * cd, 0.0)); fi = 2 * jnp.pi * r[4]
            e = cd[:, None] * e + (sd * jnp.cos(fi))[:, None] * b1 + (sd * jnp.sin(fi))[:, None] * b2
            X, e, centro = X.T, e.T, centro.T
            if tipo == "2d":
                if curvo:                                      # el anillo: cualquier ángulo alrededor del eje
                    gi = jnp.stack([jnp.zeros(nb), jnp.ones(nb), 2 * jnp.pi * r[5]])
                    X, e, centro = (a_fijo(z, gi) for z in (X, e, centro))
                else:
                    X, e, centro = X.at[2].set(0.0), e.at[2].set(0.0), centro.at[2].set(0.0)
            c = celda(a_q(X), mz)
            X = jnp.where(c >= 0, X, centro)
            c = celda(a_q(X), mz)
            d = jnp.clip(X_rr[k] * (-jnp.log(jnp.maximum(r[6], 1e-9))) ** (1 / G["n_rr"]), 2 * D_FIN, None)
            m = jnp.where(c >= 0, P["acum"][k] / nb, 0.0)
            V = md[k] / (prop["rl"][k] * A_or[k])
            for x, y in (("X", X), ("v", V * e), ("m", m), ("n", m / (prop["rl"][k] * jnp.pi / 6 * d ** 3)), ("T", jnp.full(nb, T_in[k])),
                         ("g", jnp.full(nb, k, jnp.int32)), ("c", jnp.maximum(c, 0))):
                Q[x].append(y)
        Q = {x: jnp.concatenate(y, axis=-1) for x, y in Q.items()}
        Q2 = dict(P, llave=llave, t=P["t"] - Dt_iny)
        for x, y in Q.items():
            Q2[x] = P[x].at[..., libres].set(jnp.where(hay, y, P[x][..., libres]))
        # una boca cuyo punto cae fuera del gas no inyecta: su parte sigue acumulada
        metida = jnp.zeros(K).at[Q["g"]].add(Q["m"])
        Q2["acum"] = jnp.where(hay, P["acum"] - metida, P["acum"])
        return Q2

    def paso(U, P, W, dt, mz=None):
        """Un paso de las gotas con el gas W, y lo que ganan las celdas."""
        mz = mz or mz0
        V_cel, n_par, pl = mz["V_cel"], mz["n_par"], mz.get("pl")
        V_gr = mz.get("V_gr", V_cel)
        dt = dt.astype(jnp.float64)
        md, _ = caudal(W, mz)
        P = dict(P, acum=P["acum"] + md * dt, iny=P["iny"] + md * dt, t=P["t"] + dt)
        P = jax.lax.cond(P["t"] >= Dt_iny, lambda P: inyectar(P, md, mz), lambda P: P, P)
        m0, n, T0, v0, g, c = P["m"], P["n"], P["T"], P["v"], P["g"], P["c"]
        viva = m0 > 0
        f = {x: y[g] for x, y in prop.items()}
        w = W.reshape(W.shape[0], -1)[:, c].astype(jnp.float64)
        q0 = a_q(P["X"])
        u = a_fijo(w[iv], q0)
        Y = w[iY]
        cpg, Rg, _ = S["mezcla"](Y[0], Y[1], Y[2])
        cpg, Rg = cpg.astype(jnp.float64), Rg.astype(jnp.float64)
        rg, p = w[0], w[ip]
        Tg = p / (rg * Rg)
        d = jnp.cbrt(6 * jnp.maximum(m0, 1e-300) / (jnp.pi * f["rl"] * jnp.maximum(n, 1e-300)))
        d = jnp.where(viva, d, 1e-5)
        dv = jnp.linalg.norm(u - v0, axis=0)
        ev, sub, Q, cond, tau, L = tasas(f, T0, d, dv, Tg, p, jnp.where(sp[g] == 0, Y[0], Y[1]), cpg, Rg, rg)
        # en un paso, las gotas de una celda no pueden sacarle al gas más de una parte del calor que tiene
        cr = c if mz.get("fund") is None else mz["fund"][c]     # las celdas fundidas son una sola
        pide = jnp.zeros(N).at[cr].add(jnp.where(viva, n * cond, 0.0))[cr] * dt
        fre = jnp.minimum(1.0, 0.3 * rg * V_gr[c] * cpg / jnp.maximum(pide, 1e-300))
        dm = jnp.where(viva, dt * n * (fre * ev + sub), 0.0)
        T1 = T0 + jnp.where(viva, dt * n * (fre * Q - L * (fre * ev + sub)) / (jnp.maximum(m0, 1e-300) * f["cl"]), 0.0)
        T1 = jnp.maximum(T1, 0.5 * T0)
        m1 = m0 - dm
        d1 = d * jnp.cbrt(jnp.maximum(m1, 0.0) / jnp.maximum(m0, 1e-300))
        m1 = jnp.where(viva & (d1 > D_FIN), m1, 0.0)
        # arrastre, y movimiento con la velocidad media del paso
        ka = -jnp.expm1(-dt / tau)
        mk = jnp.where(viva, m0 * ka, 0.0)
        dep = jnp.zeros((4, N)).at[:, cr].add(jnp.concatenate([mk[None], mk * (a_local(v0, q0) - w[iv])]))[:, cr]
        u = u + a_fijo(dep[1:] / (rg * V_gr[c] + dep[0]), q0)
        v1 = v0 + (u - v0) * ka
        X1 = P["X"] + 0.5 * dt * (v0 + v1)
        q1 = a_q(X1)
        # una coordenada a la vez: la que entraría en la pared se queda donde estaba
        q, tapa, salio = q0, [], jnp.zeros(Np, bool)
        for i in range(3):
            qi = q.at[i].set(q1[i])
            ce = celda(qi, mz)
            b = ce == -1
            salio = salio | (ce == -2)
            q = q.at[i].set(jnp.where(b, q0[i], q1[i]))
            tapa.append(b)
        choca = (tapa[0] | tapa[1] | tapa[2]) & ~salio
        c1 = jnp.where(salio, -2, celda(q, mz))
        # si aun así cae fuera del gas (una esquina), se queda donde estaba
        malo = c1 == -1
        c1 = jnp.where(malo, c, c1)
        # La pared quita la velocidad que va contra ella, según su inclinación de verdad y no la de los escalones: así resbala por un cono en
        # vez de quedarse en cada escalón. Donde no se conoce la normal, se quita la de la coordenada tapada
        n_ = n_par[:, c1]
        n_ = jnp.where((n_ * n_).sum(0) > 0, n_, n_par[:, c])
        vl = a_local(v1, q)
        vl = jnp.where((n_ * n_).sum(0) > 0, vl - jnp.minimum((vl * n_).sum(0), 0.0) * n_, vl * (1 - jnp.stack(tapa)))
        v2 = jnp.where(malo, 0.0, jnp.where(choca, a_fijo(vl, q), v1))
        X2 = jnp.where(malo, P["X"], jnp.where(choca, de_q(q), X1))
        # lo que perdió la gota lo gana la celda (el golpe contra la pared se lo lleva la pared, no el gas)
        h0, h1 = hq[g] + f["cl"] * T0, hq[g] + f["cl"] * T1
        dM = m0 - m1
        dE = m0 * (h0 + 0.5 * (v0 * v0).sum(0)) - m1 * (h1 + 0.5 * (v1 * v1).sum(0))
        dP = a_local(m0 * v0 - m1 * v1, q0)
        # la energía del choque queda en la gota como calor (décimas de grado)
        T1 = T1 + jnp.where(choca | malo, 0.5 * ((v1 * v1).sum(0) - (v2 * v2).sum(0)) / f["cl"], 0.0)
        ox = sp[g] == 0
        gana = jnp.concatenate([jnp.stack([dM, dE, jnp.where(ox, dM, 0.0), jnp.where(ox, 0.0, dM)]), dP])
        src = jnp.zeros((7, N)).at[:, c].add(jnp.where(viva, gana, 0.0)) / V_cel
        Un = U.reshape(U.shape[0], -1)
        # la energía va donde la presión en las dos ordenaciones
        Un = Un.at[jnp.concatenate([jnp.array([0, ip]), iY[:2], iv])].add(src.astype(U_tipo))
        fuera = salio & (m1 > 0)
        ms = jnp.where(fuera, m1, 0.0)
        if pl is None:
            sale = ms
        else:                                                  # con recinto, el motor termina en la boca
            a, b = pl[c], pl[jnp.where(c1 >= 0, c1, -1)] | (c1 < 0)
            sale = m1 * ((b & ~a).astype(float) - (a & ~b).astype(float))
        P = dict(P, X=X2, v=v2, T=T1, m=jnp.where(fuera, 0.0, m1), c=jnp.maximum(c1, 0), ev=P["ev"] + dM.sum(), fuera=P["fuera"] + ms.sum(),
                 sal_m=P["sal_m"] + sale.sum(), sal_p=P["sal_p"] + (sale * v1).sum(1))
        return Un.reshape(U.shape), P

    @jax.jit
    def medir_(P, W, mz):
        viva = P["m"] > 0
        d = jnp.cbrt(6 * P["m"] / (jnp.pi * prop["rl"][P["g"]] * jnp.maximum(P["n"], 1e-300)))
        s2 = jnp.where(viva, P["n"] * d ** 2, 0.0).sum()
        md, pl_ = caudal(W, mz)
        rho = jnp.zeros(N).at[P["c"]].add(P["m"]) / mz["V_cel"]
        en = P["m"] * (hq[P["g"]] + prop["cl"][P["g"]] * P["T"] + 0.5 * (P["v"] ** 2).sum(0))
        return dict(masa=P["m"].sum() + P["acum"].sum(), n=viva.sum(), d32=jnp.where(viva, P["n"] * d ** 3, 0.0).sum() / jnp.maximum(s2, 1e-300), rho=rho,
                    energia=en.sum(), p_alim=pl_ + (md / (Cd * A_or)) ** 2 / (2 * prop["rl"]), md=md, vuelo=P["m"].sum())

    mz0 = de_malla(M, V_cel, G["tabla"])

    def cambiar(M, V, P):
        """La malla cambió: tablas nuevas, y cada gota en la celda donde está ahora."""
        celdas = []
        for k in range(1, M["K"] + 1):
            if es_liquida(M["cont"][k - 1]):
                celdas.append(np.unique(np.concatenate([np.maximum(D["L"], D["R"])[D["borde"]][D["tag"] == k] for D in M["dirs"]])))
        out["mz"] = mz = de_malla(M, V, _tabla(M), celdas)
        c = recolocar(P["X"], mz)
        return dict(P, c=jnp.where(P["m"] > 0, jnp.maximum(c, 0), 0))

    recolocar = jax.jit(lambda X, mz: celda(a_q(X), mz))
    out = dict(iniciar=iniciar, paso=paso, medir=lambda P, W: medir_(P, W, out["mz"]), grupos=gr, celda=lambda q: celda(q, out["mz"]), a_q=a_q, mz=mz0, cambiar=cambiar)
    return out


# ------------------------------------------------------------------------------------------- lo que las corridas guardan de las gotas
class Diario:
    """Lleva la cuenta de las gotas entre un cuadro guardado y el siguiente, para la serie, la imagen y el empuje."""

    def __init__(self, D, serie=None):
        self.D, self.prev = D, None
        self.serie = serie

    @staticmethod
    def vacia(G):
        return dict(liquido_g=[], evapora_kgs=[], escape_kgs=[], d32_um=[], paquetes=[], p_alim={g["n"]: [] for g in G["grupos"]})

    def anotar(self, P, W, t, serie):
        """Añade un punto a la serie. Devuelve {grupo: ṁ medio desde el cuadro anterior}, el empuje que se llevan las gotas y la densidad de líquido."""
        d = {k: np.asarray(v) for k, v in self.D["medir"](P, W).items()}
        a = {k: np.asarray(P[k]).copy() for k in ("iny", "ev", "sal_m", "sal_p")}
        if self.prev is None or t <= self.prev[0]:
            md, ev, es, F = d["md"] * 0.0, 0.0, 0.0, np.zeros(3)
        else:
            t0, b = self.prev
            md, ev, es, F = ((a[k] - b[k]) / (t - t0) for k in ("iny", "ev", "sal_m", "sal_p"))
        self.prev = (t, a)
        L = serie["liquido"]
        for k, v, nd in (("liquido_g", d["masa"] * 1e3, 5), ("evapora_kgs", ev, 5), ("escape_kgs", es, 6), ("d32_um", d["d32"] * 1e6, 2), ("paquetes", d["n"], 0)):
            L[k].append(round(float(v), nd))
        for i, g in enumerate(self.D["grupos"]):
            L["p_alim"][g["n"]].append(round(float(d["p_alim"][i]) / PSI, 2))
        return {g["n"]: float(md[i]) for i, g in enumerate(self.D["grupos"])}, F, d["rho"]

    def seguir(self, P, t):
        """Al continuar: el cuadro anterior es el último guardado."""
        self.prev = (t, {k: np.asarray(P[k]).copy() for k in ("iny", "ev", "sal_m", "sal_p")})


a_disco = lambda P: {} if P is None else {"gota_" + k: np.asarray(v) for k, v in P.items()}


def de_disco(D, P):
    """Las gotas guardadas, o un aviso claro si no corresponden a esta corrida. P: estado recién iniciado, para comparar formas."""
    hay = {k[5:]: D[k] for k in D.files if k.startswith("gota_")}
    if (P is None) != (not hay) or (P is not None and (set(hay) != set(P) or any(hay[k].shape != P[k].shape for k in P))):
        raise SystemExit("las entradas cambiaron de gas a líquido (o al revés) desde la corrida anterior: lanza una nueva en vez de continuar")
    return None if P is None else {k: jnp.asarray(hay[k], P[k].dtype) for k in P}


def resumen(D, G):
    """Para la interfaz: lo que entra líquido y con qué supuestos."""
    return [dict(n=g["n"], nombre=g["nombre"], T=g["T"], rho=round(g["rl"], 1), A_mm2=round(g["A_or"] * 1e6, 3), Cd=g["Cd"], V=round(g["V"], 2), d32_um=round(g["d32"] * 1e6, 1),
                 estimado=g["est"], cono_deg=round(math.degrees(g["cono"]), 1)) for g in G["grupos"]]


def texto(serie):
    """El final de la línea que se imprime en cada cuadro."""
    L = serie.get("liquido")
    return "" if not L else f" · líquido {L['liquido_g'][-1]:.3f} g, D32 {L['d32_um'][-1]:.0f} µm, se evapora {L['evapora_kgs'][-1]:.3f} y escapa {L['escape_kgs'][-1]:.4f} kg/s"


def pintar_gotas(rgba, rho_px, rho_ref):
    """Encima de una imagen ya coloreada: más blanco cuanto más líquido hay en ese píxel, comparado con la densidad del gas."""
    a = np.clip(0.35 + 0.65 * rho_px / max(rho_ref, 1e-9), 0, 1) * (rho_px > 1e-4 * rho_ref)
    rgba[..., :3] = (rgba[..., :3] * (1 - a[..., None]) + np.array([222, 247, 255]) * a[..., None]).astype(np.uint8)
    return rgba


if __name__ == "__main__":
    if "--pruebas" not in sys.argv:
        raise SystemExit(__doc__)
    sys.path.insert(0, str(AQUI.parents[1] / "tests"))
    import pruebas_gotas
    sys.exit(pruebas_gotas.main())
