"""Tablas de los líquidos con los que se puede refrigerar → src/combustion/refrigerantes.npz.

Solo hace falta correrlo para añadir un fluido (necesita CoolProp: pip install CoolProp). El programa lee el .npz y no usa CoolProp.

Todo va en función de la ENTALPÍA y no de la temperatura: el balance del canal suma julios, dh = dQ/ṁ, y al hervir la temperatura se queda
quieta mientras la entalpía sigue subiendo; con h(T) ese tramo no existiría. Para cada presión:
  T, ρ     de la ecuación de estado (con vapor, ρ es la de la mezcla de las dos fases a la misma velocidad)
  cp, μ, k del fluido; mientras hierve, los del líquido saturado
  T_sat, h_l, h_v   donde empieza y termina de hervir (NaN por encima de la presión crítica: ahí no hierve, se vuelve gas poco a poco)
"""
import pathlib
import sys

import numpy as np

FLUIDOS = {  # clave del programa: (nombre en CoolProp, nombre a mostrar)
    "C2H5OH": ("Ethanol", "Etanol (E85 ≈ etanol)"), "CH3OH": ("Methanol", "Metanol"), "H2O": ("Water", "Agua"),
    "RP1": ("n-Dodecane", "RP-1 / Jet-A (como n-dodecano)"), "C7H8": ("Toluene", "Tolueno"), "C3H8": ("n-Propane", "Propano"),
    "C4H10,n-butane": ("n-Butane", "n-Butano"), "C2H6": ("Ethane", "Etano"), "NH3": ("Ammonia", "Amoníaco"),
    "CH4": ("Methane", "Metano (LCH₄)"), "O2": ("Oxygen", "Oxígeno (LOX)"), "H2": ("ParaHydrogen", "Hidrógeno (LH₂)")}
P_BAR = np.array([5.0, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200])
NH = 160
T_MAX = 900.0                                   # K; o la que admita la ecuación de cada fluido


def main():
    import CoolProp.CoolProp as C
    sal = {}
    for k, (f, _) in FLUIDOS.items():
        T0 = C.PropsSI("Tmin", f) + 1.0
        T1 = min(C.PropsSI("Tmax", f) - 1.0, T_MAX)
        pc = C.PropsSI("pcrit", f)
        A = np.full((len(P_BAR), 6, NH), np.nan)                      # h, T, rho, cp, mu, k
        S = np.full((len(P_BAR), 3), np.nan)                          # T_sat, h_l, h_v
        for i, p in enumerate(P_BAR * 1e5):
            Ta = T0
            while True:                                              # a presión alta el sólido funde un poco más arriba
                try:
                    ha = C.PropsSI("H", "T", Ta, "P", p, f); C.PropsSI("V", "T", Ta, "P", p, f); break
                except ValueError:
                    Ta += 1.0
            h = np.linspace(ha, C.PropsSI("H", "T", T1, "P", p, f), NH)
            if p < pc:
                S[i] = [C.PropsSI("T", "P", p, "Q", 0, f), C.PropsSI("H", "P", p, "Q", 0, f), C.PropsSI("H", "P", p, "Q", 1, f)]
            for j, x in enumerate(h):
                hierve = p < pc and S[i, 1] <= x <= S[i, 2]
                en = ("P", p, "Q", 0) if hierve else ("P", p, "T", float(np.clip(C.PropsSI("T", "P", p, "H", x, f), Ta, T1)))
                A[i, :, j] = [x, S[i, 0] if hierve else C.PropsSI("T", "P", p, "H", x, f), C.PropsSI("D", "P", p, "H", x, f)] + [C.PropsSI(q, *en, f) for q in ("C", "V", "L")]
        assert np.isfinite(A).all(), k
        sal[k + "|tabla"], sal[k + "|sat"] = A.astype(np.float32), S
        sal[k + "|pc"] = pc
        print(f"{k:16s} T {A[:, 1].min():.0f}–{A[:, 1].max():.0f} K · pc {pc / 1e5:.1f} bar", flush=True)
    dest = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("refrigerantes.npz"))
    np.savez_compressed(dest, p_bar=P_BAR, fluidos=np.array(list(FLUIDOS)), nombres=np.array([n for _, n in FLUIDOS.values()]), fuente="CoolProp " + C.get_global_param_string("version"), **sal)
    print("escrito", dest, dest.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
