"""Radiación del gas de combustión hacia la pared: bandas de H2O y CO2 (correlación de Leckner).

------------------------------------------------------------------------------------------------
POR QUÉ RADIA EL GAS Y QUÉ ESPECIES IMPORTAN
  Una molécula radia (y absorbe) infrarrojo cuando sus vibraciones cambian su momento dipolar. Las
  diatómicas simétricas (N2, H2, O2) no tienen dipolo y casi no radian; el CO sí, pero poco. H2O y CO2
  son las que dominan: radian en BANDAS (H2O: 1.4, 1.9, 2.7, 6.3 µm y rotacional > 10 µm; CO2: 2.7,
  4.3 y 15 µm). Entre bandas el gas es transparente, así que no es un cuerpo gris.

EMISIVIDAD TOTAL DE UNA CAPA DE GAS
  En una banda, la radiación que sale de una capa de espesor L es I = I_b·(1 − e^(−κ·L)), con κ ∝ p_a
  (presión parcial de la especie que absorbe). Por eso la emisividad depende de p_a·L, "cuántas
  moléculas hay en el camino". Sumando todas las bandas pesadas con el espectro de Planck a T:
      ε(T, p_a·L) = Σ_bandas f_banda(T)·(1 − e^(−κ_banda·p_a·L))
  Leckner (1972) hizo esa suma con datos espectroscópicos y la ajustó a
      ε0 = exp( Σ_j a_j·[log10(p_a·L)]^j ),   a_j = Σ_i c_ij·(T/1000)^i      (p_a·L en bar·cm)
  ε0 vale para gas "diluido" a 1 bar total. Coeficientes: Howell, Thermal Radiation Heat Transfer,
  apéndice en línea, tabla A.1 (concuerda con cálculos espectrales dentro del 5 % para T > 400 K).

CORRECCIÓN POR PRESIÓN (importante aquí: la cámara está a ~17.6 bar)
  Las líneas espectrales se ensanchan con los choques moleculares: a más presión total, las líneas se
  solapan menos los huecos y el gas absorbe más con el mismo p_a·L. La presión "efectiva" pesa más los
  choques con la propia especie (para H2O, 4.9·(273/T)^½ veces más eficaces que con N2):
      P_E,H2O = P_t + 4.9·p_H2O·(273/T)^½      P_E,CO2 = P_t + 0.28·p_CO2
      ε/ε0 = 1 + (Λ − 1)·Ξ,   Λ = (a·P_E + b)/(P_E + a + b − 1),   Ξ = exp(−c·[log10((p_aL)_m/(p_aL))]²)
  Λ es el límite de presión alta (va de 1 en P_E = 1 a "a" cuando P_E → ∞); Ξ dice que la corrección
  pesa más en p_a·L intermedios (en el límite delgado y en el grueso las líneas ya no importan).

SOLAPAMIENTO H2O–CO2
  Las dos especies comparten bandas (2.7 µm y parte de la de 15 µm): sumar ε_H2O + ε_CO2 cuenta dos
  veces lo que ya absorbió la otra. Leckner: Δε = [ζ/(10.7 + 101ζ) − 0.0089·ζ^10.4]·[log10((p_H2O+p_CO2)L)]^2.76
  con ζ = p_H2O/(p_H2O + p_CO2).

LONGITUD MEDIA DE HAZ L_m
  Un volumen de forma cualquiera no tiene "un" espesor. En el límite ópticamente delgado la emisión a
  la pared es κ·V·4σT⁴ repartida en el área A, o sea ε = κ·(4V/A): 4V/A es la cuerda media del volumen
  (resultado de geometría integral). Para gas no tan delgado conviene un poco menos: L_m ≈ 0.9·4V/A =
  3.6·V/A. En un cilindro largo V/A = D/4, así que L_m = 0.9·D. Aquí se usa por tramo, con el D local.

ABSORTIVIDAD Y FLUJO NETO
  El gas absorbe la radiación de la pared, que viene con el espectro de Planck de T_pared, no de T_gas.
  Regla de Hottel: α_g ≈ (T_g/T_w)^½ · ε(T_w, p_a·L·T_w/T_g).
  La pared es gris con ε_w; lo que refleja cruza el gas casi sin absorberse y termina en otra parte de
  la pared, que vuelve a absorber ε_w. El factor efectivo queda entre ε_w (sin reflexiones) y 1 (todo
  lo reflejado se absorbe al final); Hottel usa el promedio ε_w' = (1 + ε_w)/2 para ε_w > 0.7.
      q_rad = ε_w'·σ·(ε_g·T_g⁴ − α_g·T_w⁴)

  Para el solver de pared se escribe como un borde de Robin: con T* = (ε_g/α_g)^¼·T_g,
      ε_g·T_g⁴ − α_g·T_w⁴ = α_g·(T*⁴ − T_w⁴) = α_g·(T*² + T_w²)(T* + T_w)·(T* − T_w)
  así que q_rad = h_r·(T* − T_w) con h_r = ε_w'·σ·α_g·(T*² + T_w²)(T* + T_w). Es la misma forma que la
  radiación exterior que ya tenía el modelo.
------------------------------------------------------------------------------------------------
"""
import numpy as np

SIGMA = 5.670374419e-8

# Howell, tabla A.1. Filas: j (potencia de log10(p_a L)); columnas: i (potencia de T/1000).
_C_H2O = np.array([[-2.2118, -1.1987, 0.035596],
                   [0.85667, 0.93048, -0.14391],
                   [-0.10838, -0.17156, 0.045915]])
_C_CO2 = np.array([[-3.9781, 2.7353, -1.9822, 0.31054, 0.015719],
                   [1.9326, -3.5932, 3.7247, -1.4535, 0.20132],
                   [-0.35366, 0.61766, -0.84207, 0.39859, -0.063356],
                   [-0.080181, 0.31466, -0.19973, 0.046532, -0.0033086]])
T_MIN, T_MAX = 400.0, 2500.0     # rango de la correlación; fuera de él se evalúa en el borde


def _eps0(c, T, pL):
    t = np.clip(T, T_MIN, T_MAX) / 1000.0
    x = np.log10(np.maximum(pL, 1e-4))
    a = [np.polyval(fila[::-1], t) for fila in c]
    e = np.exp(sum(a[j] * x ** j for j in range(len(a))))
    return np.where(pL > 1e-4, e, 0.0)


def eps_h2o(T, p_a, P_t, L_cm):
    """Emisividad del vapor de agua con corrección de presión (p en bar, L en cm)."""
    pL = p_a * L_cm
    t = np.clip(T, T_MIN, T_MAX) / 1000.0
    tl = np.maximum(T, 750.0) / 1000.0                       # Leckner: T ≥ 750 K dentro de Λ
    PE = P_t + 4.9 * p_a * np.sqrt(0.273 / t)
    a = 1.888 - 2.053 * np.log10(tl)
    b = 1.10 * tl ** -1.4
    Lam = (a * PE + b) / (PE + a + b - 1.0)
    Xi = np.exp(-0.5 * (np.log10(13.2 * t ** 2) - np.log10(np.maximum(pL, 1e-4))) ** 2)
    return _eps0(_C_H2O, T, pL) * (1.0 + (Lam - 1.0) * Xi)


def eps_co2(T, p_a, P_t, L_cm):
    """Emisividad del CO2 con corrección de presión (p en bar, L en cm)."""
    pL = p_a * L_cm
    t = np.clip(T, T_MIN, T_MAX) / 1000.0
    PE = P_t + 0.28 * p_a
    a = 1.0 + 0.10 * t ** -1.45
    Lam = (a * PE + 0.23) / (PE + a - 0.77)
    mu = np.where(T > 700.0, np.log10(0.225 * t ** 2), np.log10(0.054 * t ** -2))
    Xi = np.exp(-1.47 * (mu - np.log10(np.maximum(pL, 1e-4))) ** 2)
    return _eps0(_C_CO2, T, pL) * (1.0 + (Lam - 1.0) * Xi)


def solape(p_h2o, p_co2, L_cm):
    s = p_h2o + p_co2
    z = p_h2o / np.maximum(s, 1e-30)
    x = np.log10(np.maximum(s * L_cm, 1.0))                  # Δε = 0 para (p L) ≤ 1 bar·cm
    return np.where(s > 0, (z / (10.7 + 101 * z) - 0.0089 * z ** 10.4) * x ** 2.76, 0.0)


def eps_gas(T, p_h2o, p_co2, P_t, L_cm):
    """ε de la mezcla H2O + CO2 (+ especies transparentes). Devuelve (ε, ε_H2O, ε_CO2, Δε)."""
    eh = eps_h2o(T, p_h2o, P_t, L_cm)
    ec = eps_co2(T, p_co2, P_t, L_cm)
    de = solape(p_h2o, p_co2, L_cm)
    return np.maximum(eh + ec - de, 0.0), eh, ec, de


def alfa_gas(Tg, Tw, p_h2o, p_co2, P_t, L_cm):
    """Absortividad del gas (a Tg) para la radiación que emite una pared a Tw (regla de Hottel)."""
    r = Tw / Tg
    e, *_ = eps_gas(Tw, p_h2o, p_co2, P_t, L_cm * r)
    return np.sqrt(1.0 / r) * e


def robin(Tg, eps_g, Tw, alfa_g, eps_w):
    """Coeficiente h_r [W/m²K] y temperatura de referencia T* [K] tales que q_rad = h_r·(T* − Tw)."""
    ew = 0.5 * (1.0 + eps_w)
    Ts = (eps_g / np.maximum(alfa_g, 1e-12)) ** 0.25 * Tg
    h = ew * SIGMA * alfa_g * (Ts ** 2 + Tw ** 2) * (Ts + Tw)
    return h, Ts


def q_rad(Tg, Tw, p_h2o, p_co2, P_t, L_cm, eps_w):
    e, *_ = eps_gas(Tg, p_h2o, p_co2, P_t, L_cm)
    a = alfa_gas(Tg, Tw, p_h2o, p_co2, P_t, L_cm)
    return 0.5 * (1 + eps_w) * SIGMA * (e * Tg ** 4 - a * Tw ** 4)


def pruebas():
    """Comprobaciones contra las cartas de Hottel y el ejemplo A.1 de Howell."""
    out = {}
    # Ejemplo A.1 de Howell: L = 2.4 m, 15 % CO2, 20 % H2O, 1 atm, 1200 K -> ε_CO2 = 0.155, Δε = 0.051
    atm = 1.01325
    out["ej_A1_eps0_CO2 (Howell 0.155)"] = float(_eps0(_C_CO2, 1200.0, 0.15 * atm * 240))
    out["ej_A1_solape (Howell 0.051)"] = float(solape(0.20 * atm, 0.15 * atm, 240.0))
    out["ej_A1_eps0_H2O (Howell 0.313; carta de Hottel ~0.25)"] = float(_eps0(_C_H2O, 1200.0, 0.20 * atm * 240))
    # límites: sin presión parcial no radia; p_t = 1 bar y p_a → 0 no corrige
    out["sin_especies"] = float(eps_gas(2000.0, 0.0, 0.0, 17.0, 5.0)[0])
    out["corr_presion_1bar_diluido"] = float(eps_h2o(1500.0, 1e-6 * 1, 1.0, 1e6) / _eps0(_C_H2O, 1500.0, 1.0))
    # absortividad = emisividad cuando Tw = Tg
    out["alfa_igual_eps_si_Tw=Tg"] = float(alfa_gas(1500.0, 1500.0, 1.0, 0.3, 10.0, 4.0)
                                           / eps_gas(1500.0, 1.0, 0.3, 10.0, 4.0)[0])
    # Robin reproduce el flujo exacto
    Tg, Tw, ph, pc, Pt, L, ew = 2200.0, 700.0, 2.6, 0.5, 17.6, 4.57, 0.8
    e = eps_gas(Tg, ph, pc, Pt, L)[0]
    a = alfa_gas(Tg, Tw, ph, pc, Pt, L)
    h, Ts = robin(Tg, e, Tw, a, ew)
    out["robin_vs_q_exacto"] = float(h * (Ts - Tw) / q_rad(Tg, Tw, ph, pc, Pt, L, ew))
    return out


if __name__ == "__main__":
    for k, v in pruebas().items():
        print(f"  {k:55s} {v:.4f}")
    # cámara a 2200 K: E85/N2O O/F 2.6, 17.6 bar, D = 50.8 mm
    for nom, xh, xc in (("O/F 2.0 (1677 K)", 0.087, 0.021), ("O/F 2.6 (2200 K)", 0.149, 0.029)):
        Tg = 1677.0 if "2.0" in nom else 2200.0
        Pt, L = 17.6, 0.9 * 5.08
        e, eh, ec, de = eps_gas(Tg, xh * Pt, xc * Pt, Pt, L)
        print(f"  {nom}: ε_H2O {float(eh):.3f}  ε_CO2 {float(ec):.3f}  Δε {float(de):.3f}  ε_g {float(e):.3f}  "
              f"q_rad(Tw=600 K) {q_rad(Tg, 600.0, xh * Pt, xc * Pt, Pt, L, 0.8) / 1e6:.3f} MW/m²")
