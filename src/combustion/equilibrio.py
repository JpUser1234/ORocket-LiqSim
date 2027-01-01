"""Equilibrio químico de la combustión E85 + N2O, escrito en JAX (mismo método que NASA CEA).

POR QUÉ EQUILIBRIO. A 1700-2000 K y ~17 bar las reacciones son tan rápidas comparadas con el
tiempo de residencia en la cámara (~1 ms) que el gas quemado llega a la composición que minimiza
la energía de Gibbs G = H - T S. Es la misma hipótesis de CEA, que es lo que usa HalfCatSim por
dentro (hoja "Fuel": "Raw from CEA").

DE DÓNDE SALEN LAS ECUACIONES
1) Termodinámica de cada especie (polinomios NASA-7, ajustados a datos espectroscópicos):
       cp/R  = a1 + a2 T + a3 T² + a4 T³ + a5 T⁴
       h/RT  = a1 + a2 T/2 + a3 T²/3 + a4 T³/4 + a5 T⁴/5 + a6/T      (integrando cp: h = ∫cp dT)
       s°/R  = a1 ln T + a2 T + a3 T²/2 + a4 T³/3 + a5 T⁴/4 + a7      (integrando cp/T: ds = cp dT/T)
   a6 y a7 son las constantes de integración: fijan la entalpía de formación y la entropía absoluta.

2) Potencial químico de un gas ideal en una mezcla (de dG = V dp a T constante, con V = nRT/p):
       μ_j / RT = g°_j/RT + ln(n_j / n) + ln(p / p°)
   El término ln(n_j/n) es la entropía de mezcla: diluir una especie baja su μ.

3) Mínimo de G = Σ n_j μ_j con los átomos conservados (Σ_j a_ij n_j = b_i para cada elemento i).
   Con multiplicadores de Lagrange π_i (uno por elemento) la condición de mínimo es
       μ_j / RT = Σ_i a_ij π_i
   es decir: en equilibrio, cada especie "cuesta" lo mismo que la suma de los átomos que la forman.
   Linealizando en ln n_j y resolviendo con Newton (Gordon & McBride, NASA RP-1311, ec. 2.24-2.26)
   queda un sistema de (n_elementos + 1) ecuaciones para π_i y Δln n. Eso es `_paso_newton`.

4) Combustión adiabática a presión constante (problema "HP"): la entalpía de los productos es la
   de los reactivos (primer principio en un flujo estacionario sin calor ni trabajo). Se busca la
   T que lo cumple.  Expansión en la tobera (problema "SP"): isentrópica, se busca la T que da la
   misma entropía a cada presión.

REACTIVOS (configuración de HalfCatSim, hoja Motor Simulation)
  Oxidante: N2O líquido saturado a 48 °F (282 K). Su entalpía = gas ideal a 282 K - calor latente.
            El calor latente sale de la hoja N2O del propio HalfCatSim: H_g - H_l = 208.3 kJ/kg.
  Combustible: E85 = 85 % etanol + 15 % gasolina en volumen (la gasolina se representa con
            isooctano). Con densidades 789 y 692 kg/m³ da 775 kg/m³ (HalfCatSim usa 779): Y_etanol = 0.866.
            Líquido a 298 K: entalpía de gas ideal - calor de vaporización (NIST: 42.32 kJ/mol
            etanol, 35.14 kJ/mol isooctano).
"""
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

RU = 8.314462618          # J/(mol K)
P_REF = 1e5               # Pa, presión estándar de los polinomios NASA
PSI = 6894.757293168
AQUI = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(AQUI) not in sys.path:
    sys.path.insert(0, os.path.dirname(AQUI))
import entradas as E  # noqa: E402
_P = E.PROPELENTE

# ------------------------------------------------------------------ datos de especies
_d = json.load(open(os.path.join(AQUI, "termo_nasa7.json")))
ESPECIES = [e["name"] for e in _d["especies"]]
ELEMENTOS = ["C", "H", "O", "N"]
A = np.array([[e["composition"].get(el, 0) for e in _d["especies"]] for el in ELEMENTOS], float)  # (el, sp)
_C = np.array([e["coef"] for e in _d["especies"]])          # (sp, 2 rangos, 7)
_TMID = np.array([e["T_ranges"][1] for e in _d["especies"]])
MW = A.T @ np.array([12.011, 1.008, 15.999, 14.007]) * 1e-3  # kg/mol
IDX = {n: i for i, n in enumerate(ESPECIES)}
# vapores de propelentes que no hacen falta entre los productos: solo se usa su cp y su masa molar
VAPORES = json.load(open(os.path.join(AQUI, "propelentes.json")))["vapores"]


def _coef(T):
    """Coeficientes del rango que corresponde a T (rango bajo si T < T_mid)."""
    T = jnp.asarray(T, float)
    bajo = (T < _TMID)[..., None]
    return jnp.where(bajo, _C[:, 0, :], _C[:, 1, :])


def cp_R(T):
    a = _coef(T)
    return a[:, 0] + a[:, 1] * T + a[:, 2] * T**2 + a[:, 3] * T**3 + a[:, 4] * T**4


def h_RT(T):
    a = _coef(T)
    return (a[:, 0] + a[:, 1] * T / 2 + a[:, 2] * T**2 / 3 + a[:, 3] * T**3 / 4 + a[:, 4] * T**4 / 5
            + a[:, 5] / T)


def s_R(T):
    a = _coef(T)
    return (a[:, 0] * jnp.log(T) + a[:, 1] * T + a[:, 2] * T**2 / 2 + a[:, 3] * T**3 / 3
            + a[:, 4] * T**4 / 4 + a[:, 6])


# ------------------------------------------------------------------ reactivos
T_N2O = (_P["T_N2O_F"] - 32) / 1.8 + 273.15          # 48 °F, temperatura del tanque en HalfCatSim
HVAP_N2O = _P["hvap_N2O_J_kg"]                        # J/kg, H_g - H_l a 48 °F (hoja N2O de HalfCatSim)
HVAP_ETANOL = _P["hvap_etanol_J_mol"] / MW[IDX["C2H5OH"]]          # J/kg
HVAP_ISOOCT = _P["hvap_isooctano_J_mol"] / MW[IDX["C8H18,isooctane"]]
Y_ETANOL_E85 = (_P["E85_frac_vol_etanol"] * _P["rho_etanol"]
                / (_P["E85_frac_vol_etanol"] * _P["rho_etanol"] + _P["E85_frac_vol_isooctano"] * _P["rho_isooctano"]))


def reactivos(of):
    """Moles de cada elemento por kg de mezcla (b0) y entalpía de la mezcla líquida [J/kg]."""
    y_ox = of / (1 + of)
    y_eta = (1 - y_ox) * Y_ETANOL_E85
    y_iso = (1 - y_ox) * (1 - Y_ETANOL_E85)
    n = np.zeros(len(ESPECIES))
    n[IDX["N2O"]] = y_ox / MW[IDX["N2O"]]
    n[IDX["C2H5OH"]] = y_eta / MW[IDX["C2H5OH"]]
    n[IDX["C8H18,isooctane"]] = y_iso / MW[IDX["C8H18,isooctane"]]
    hgas = lambda sp, T: float(h_RT(T)[IDX[sp]] * RU * T / MW[IDX[sp]])  # J/kg de gas ideal
    h = (y_ox * (hgas("N2O", T_N2O) - HVAP_N2O)
         + y_eta * (hgas("C2H5OH", 298.15) - HVAP_ETANOL)
         + y_iso * (hgas("C8H18,isooctane", 298.15) - HVAP_ISOOCT))
    return A @ n, h, n


# ------------------------------------------------------------------ equilibrio a T y p dadas
N_ITER = 80


@jax.jit
def equilibrio_TP(T, p, b0, n0):
    """Composición de equilibrio (mol/kg) a T y p, partiendo de n0. Newton de Gordon-McBride."""
    g = h_RT(T) - s_R(T)                       # g°/RT de cada especie
    lnp = jnp.log(p / P_REF)
    nel = A.shape[0]

    def paso(_, n):
        N = n.sum()
        mu = g + jnp.log(n / N) + lnp          # μ_j / RT
        An = A * n                             # a_ij n_j
        M = jnp.zeros((nel + 1, nel + 1))
        M = M.at[:nel, :nel].set(An @ A.T)     # Σ_j a_kj a_ij n_j
        b = An.sum(1)
        M = M.at[:nel, nel].set(b).at[nel, :nel].set(b)
        rhs = jnp.concatenate([b0 - b + An @ mu, jnp.array([(n * mu).sum()])])
        sol = jnp.linalg.solve(M, rhs)
        pi, dlnN = sol[:nel], sol[nel]
        dln = -mu + A.T @ pi + dlnN            # Δ ln n_j
        # amortiguación de CEA: limita el salto de las especies principales y de las trazas
        mayor = n / N > 1e-8
        l1 = 2.0 / jnp.maximum(5 * jnp.abs(dlnN), jnp.max(jnp.where(mayor, jnp.abs(dln), 0.0)))
        lnx = jnp.log(n / N)
        traza = (~mayor) & (dln - dlnN > 0)
        l2 = jnp.where(traza, jnp.abs((-lnx - 9.2103) / (dln - dlnN + 1e-300)), jnp.inf).min()
        lam = jnp.minimum(1.0, jnp.minimum(l1, l2))
        return jnp.maximum(n * jnp.exp(lam * dln), 1e-30 * N)

    return jax.lax.fori_loop(0, N_ITER, paso, n0)


def propiedades(T, p, n):
    """Entalpía, entropía [J/kg(K)], masa molar, cp congelado y γ congelado de la mezcla n (mol/kg).

    Escrita con NumPy, con las mismas fórmulas que cp_R, h_RT y s_R: se llama miles de veces con números sueltos (las
    bisecciones de T), y ahí cada operación de JAX sin compilar cuesta unas cien veces más. Coincide con ellas a 4e-16."""
    n = np.asarray(n, float)
    T, p = float(T), float(p)
    a = np.where((T < _TMID)[:, None], _C[:, 0, :], _C[:, 1, :])
    hrt = a[:, 0] + a[:, 1] * T / 2 + a[:, 2] * T**2 / 3 + a[:, 3] * T**3 / 4 + a[:, 4] * T**4 / 5 + a[:, 5] / T
    sr = a[:, 0] * np.log(T) + a[:, 1] * T + a[:, 2] * T**2 / 2 + a[:, 3] * T**3 / 3 + a[:, 4] * T**4 / 4 + a[:, 6]
    cpr = a[:, 0] + a[:, 1] * T + a[:, 2] * T**2 + a[:, 3] * T**3 + a[:, 4] * T**4
    N = n.sum()
    with np.errstate(divide="ignore", invalid="ignore"):        # vapores puros: las especies ausentes tienen n = 0
        s = RU * (n * (sr - np.log(n / N) - np.log(p / P_REF))).sum()
    cp = RU * (n * cpr).sum()                                   # composición congelada
    R = RU * N
    return dict(h=float(RU * T * (n * hrt).sum()), s=float(s), MW=1.0 / float(N), cp=float(cp), R=float(R),
                gamma=float(cp / (cp - R)))


def _n_inicial(b0):
    n = np.full(len(ESPECIES), 1e-3 * b0.sum() / len(ESPECIES))
    return jnp.asarray(n)


def _biseccion(f, a, b, it=60):
    fa = f(a)
    for _ in range(it):
        m = 0.5 * (a + b)
        fm = f(m)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


def equilibrio_HP(h0, p, b0, n0=None):
    """Combustión adiabática: T y composición con la misma entalpía que los reactivos."""
    n0 = _n_inicial(b0) if n0 is None else n0
    cache = {}

    def f(T):
        n = equilibrio_TP(T, p, b0, n0)
        cache[T] = n
        return propiedades(T, p, n)["h"] - h0

    T = _biseccion(f, 800.0, 4500.0)
    n = equilibrio_TP(T, p, b0, n0)
    return T, n


def equilibrio_SP(s0, p, b0, n0, T_lo=300.0, T_hi=4500.0, congelado=False):
    """Expansión isentrópica: T (y composición) con entropía s0 a la presión p."""
    if congelado:
        f = lambda T: propiedades(T, p, n0)["s"] - s0
        return _biseccion(f, T_lo, T_hi), n0
    f = lambda T: propiedades(T, p, equilibrio_TP(T, p, b0, n0))["s"] - s0
    T = _biseccion(f, T_lo, T_hi)
    return T, equilibrio_TP(T, p, b0, n0)


def reactivos_mezcla(oxidante, combustible, of):
    """Como `reactivos`, pero para cualquier par de propelentes (presets de entradas.REACCIONES).

    Cada componente es un dict con
      formula   átomos por molécula, p. ej. {"C": 12, "H": 23}
      frac_masa fracción en masa dentro de su lado (oxidante o combustible)
      h_J_mol   entalpía absoluta del reactivo tal como entra (escala NASA: elementos a 298 K = 0), o
      nasa7     [especie, T, h_vap J/mol]: gas ideal de termo_nasa7.json a T menos el calor latente
    Los reactivos no necesitan estar en la lista de especies: el equilibrio solo usa los átomos (b0) y
    la entalpía total (h0), que es lo que conserva la combustión adiabática.
    """
    masa_el = np.array([12.011, 1.008, 15.999, 14.007]) * 1e-3
    b0, h0 = np.zeros(len(ELEMENTOS)), 0.0
    for lado, y_lado in ((oxidante, of / (1 + of)), (combustible, 1 / (1 + of))):
        for c in lado:
            v = np.array([c["formula"].get(el, 0) for el in ELEMENTOS], float)
            mol = y_lado * c["frac_masa"] / (v @ masa_el)           # mol por kg de mezcla
            if "h_J_mol" in c:
                hm = c["h_J_mol"]
            else:
                sp, T, hv = c["nasa7"]
                hm = float(h_RT(T)[IDX[sp]] * RU * T) - hv
            b0 += mol * v
            h0 += mol * hm
    return b0, h0


def vapor(lado):
    """Moles por kg de un lado de la reacción (oxidante o combustible) como vapor puro."""
    n = np.zeros(len(ESPECIES))
    for c in lado:
        i = IDX[c["nasa7"][0]]
        n[i] += c["frac_masa"] / MW[i]
    return n


def especie_vapor(c):
    """Especie cuyo cp usa el CFD para este componente, o None si no se conoce."""
    v = c.get("vapor") or (c["nasa7"][0] if "nasa7" in c else None)
    return v if v in IDX or v in VAPORES else None


def propiedades_vapor(lado, T, p):
    """cp y R de un lado de la reacción como vapor a T. Mezcla de gases ideales: cada kilo lleva y_i/M_i moles de i, y
    tanto cp como R son la suma de lo que aporta cada mol."""
    esp = [especie_vapor(c) for c in lado]
    if all("nasa7" in c for c in lado) and all(e in IDX for e in esp):
        return propiedades(T, p, vapor(lado))
    cp = N = 0.0
    for c, e in zip(lado, esp):
        if e in IDX:
            i = IDX[e]
            a, M = _C[i, 0 if T < _TMID[i] else 1], MW[i]
        else:
            V = VAPORES[e]
            a = V["coef"][0 if T < V["T_ranges"][1] else 1]
            M = sum(V["composition"].get(el, 0) * m for el, m in zip(ELEMENTOS, (12.011, 1.008, 15.999, 14.007))) * 1e-3
        n = c["frac_masa"] / M
        N += n
        cp += n * RU * sum(float(a[k]) * T ** k for k in range(5))
    R = RU * N
    return dict(cp=float(cp), R=float(R), MW=float(1 / N), gamma=float(cp / (cp - R)))


def sin_liquido(lado):
    """Componentes de un lado de la reacción que no están en entradas.LIQUIDOS: con ellos no se puede inyectar líquido."""
    return [c["nombre"] for c in lado if especie_vapor(c) not in E.LIQUIDOS]


def apto_cfd(P, liquidos=None):
    """(sí/no, motivo): si el CFD puede correr un preset de entradas.REACCIONES. Los reactivos entran como vapor o como gotas que se
    evaporan: en los dos casos hace falta el cp(T) de su vapor (NASA-7); el equilibrio solo necesita sus átomos y su entalpía.
    liquidos: (oxidante, combustible) que entran líquidos en esta corrida; None = todavía no se sabe."""
    falta = [c["nombre"] for c in P["oxidante"] + P["combustible"] if especie_vapor(c) is None]
    if falta:
        return False, (f"Solo equilibrio: al CFD le falta el cp del vapor de {', '.join(falta)}. Edita la "
                       "reacción y elige a qué vapor conocido se parece.")
    if P.get("criogenico"):
        T = sorted({round(c["T_K"]) for c in P["oxidante"] + P["combustible"]})
        if liquidos is not None and not any(liquidos):
            return False, "sus propelentes son criogénicos: marca al menos una de sus entradas como líquida (Contornos → la entrada → Fase)"
        sin = sin_liquido(P["oxidante"] + P["combustible"])
        return not sin, ("Criogénico: el CFD no tiene los datos del líquido de " + ", ".join(sin) if sin else
                         f"Criogénico: el CFD lo corre con las entradas en fase líquida ({' / '.join(map(str, T))} K).")
    return True, "Lista para el CFD: sus entradas pueden ser de gas o líquidas."


def rendimiento(of, pc, eps=4.0, p_amb=None, reac=None):
    """Cámara (HP) + tobera ideal 1D isentrópica, congelada y en equilibrio.

    Energía en un tubo de corriente estacionario sin calor ni trabajo: h + u²/2 = h_c, así que
    u = sqrt(2 (h_c - h)).  Masa: G = ρu = m_dot/A.  La garganta es donde G es máximo (allí M = 1),
    y c* = p_c A_t / m_dot = p_c / G_max.  Para la salida se busca la presión cuyo G da A_e/A_t = eps.
    """
    b0, h0 = reactivos(of)[:2] if reac is None else reac
    Tc, nc = equilibrio_HP(h0, pc, b0)
    pr = propiedades(Tc, pc, nc)
    out = dict(of=of, pc=pc, Tc=Tc, MW=pr["MW"], gamma_f=pr["gamma"], cp_f=pr["cp"], R=pr["R"],
               h0=h0, n=np.asarray(nc))
    for modo in ("congelado", "equilibrio"):
        cong = modo == "congelado"
        n_prev = nc

        def estado(p):
            nonlocal n_prev
            T, n = equilibrio_SP(pr["s"], p, b0, n_prev if not cong else nc, congelado=cong)
            if not cong:
                n_prev = n
            q = propiedades(T, p, n)
            u = np.sqrt(max(2 * (pr["h"] - q["h"]), 0.0))
            return T, u, p / (q["R"] * T) * u

        ps = pc * np.geomspace(1.0, 0.01, 160)[1:]
        tab = [estado(p) for p in ps]
        G = np.array([t[2] for t in tab])
        k = int(np.argmax(G))
        # refinar la garganta con una parábola alrededor del máximo
        lp = np.log(ps[k - 1:k + 2]); c2 = np.polyfit(lp, G[k - 1:k + 2], 2)
        pt = float(np.exp(-c2[1] / (2 * c2[0])))
        n_prev = nc
        Tt, ut, Gt = estado(pt)
        cstar = pc / Gt
        # salida: A/At = Gt/G, en la rama supersónica (p < pt)
        sup = ps < pt
        lnr = np.log(Gt / G[sup])
        pe = float(np.exp(np.interp(np.log(eps), lnr, np.log(ps[sup]))))
        n_prev = nc
        Te, ue, Ge = estado(pe)
        cf_vac = ue / cstar + pe * eps / pc
        res = dict(cstar=cstar, Tt=Tt, pt=pt, Te=Te, pe=pe, ue=ue, Isp_vac=(ue + pe * eps / Gt) / 9.80665)
        if p_amb is not None:
            res["Isp_amb"] = (ue + (pe - p_amb) * eps / Gt) / 9.80665
            res["Cf_amb"] = res["Isp_amb"] * 9.80665 / cstar
        out[modo] = res
    return out


if __name__ == "__main__":
    import time
    PC = 255.46068154902824 * PSI         # HalfCatSim, celda O3 (Pc inicial)
    P_AMB = 13.664425946842902 * PSI      # HalfCatSim, celda C10 (2000 ft)
    t0 = time.time()
    r = rendimiento(2.0, PC, 4.0, P_AMB)
    print(f"Equilibrio E85/N2O, O/F = 2, Pc = {PC / PSI:.1f} psi  ({time.time() - t0:.1f} s)")
    print(f"  T cámara = {r['Tc']:.0f} K, MW = {r['MW'] * 1e3:.2f} g/mol, γ congelado = {r['gamma_f']:.4f}")
    x = r["n"] / r["n"].sum()
    print("  fracciones molares:", ", ".join(f"{ESPECIES[i]} {x[i]:.4f}" for i in np.argsort(-x)[:9]))
    for m in ("congelado", "equilibrio"):
        q = r[m]
        print(f"  [{m:10s}] c* = {q['cstar']:.0f} m/s, T garganta = {q['Tt']:.0f} K, "
              f"p salida = {q['pe'] / PSI:.2f} psi, Isp(2000 ft) = {q['Isp_amb']:.1f} s, "
              f"Isp(vacío) = {q['Isp_vac']:.1f} s")
    # comprobación de conservación de átomos
    b0, _, _ = reactivos(2.0)
    print("  error de conservación de átomos:", float(np.abs(A @ r["n"] - b0).max() / b0.max()))
