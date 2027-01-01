"""Resumen de cada preset de reacción (entradas.REACCIONES) con el mismo equilibrio que usa el CFD.

Para cada par de propelentes calcula:
  - la reacción estequiométrica balanceada (combustión completa a CO2, H2O y N2) y su O/F;
  - a la O/F del preset: T de cámara (equilibrio HP), masa molar, γ y cp congelados, c* e Isp
    (tobera ideal 1D en equilibrio), las especies principales;
  - las presiones parciales de H2O y CO2 en la cámara y la emisividad del gas (Leckner) con la
    longitud de haz de la cámara: es el enlace entre la química y la radiación del térmico;
  - un barrido de T de cámara contra O/F.
Escribe results/reacciones.json, que lee el generador de la UI (ui/mockup/generar_hud.py).

DE DÓNDE SALE LA O/F ESTEQUIOMÉTRICA
  Combustión completa: cada C termina en CO2 (pide 2 O), cada par de H en H2O (pide 1 O), y el O que ya
  trae el combustible se descuenta. Con b = moles de átomos por kg de cada lado:
      O/F_est = (2·C_f + H_f/2 − O_f) / (O_ox − 2·C_ox − H_ox/2)
  φ = O/F_est / O/F > 1 es mezcla rica (sobra combustible: aparecen CO y H2 en los productos).

CALOR DE REACCIÓN
  Δh_R = h(reactivos tal como entran) − h(CO2 + H2O gas + N2 a 298 K), por kg de mezcla estequiométrica.
  Es la energía química disponible; la T de cámara sale menor porque a 2000–3500 K parte de los
  productos se disocia (CO, H2, OH, H, O), y disociar absorbe energía.
"""
import json
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "sim"))
import entradas as E  # noqa: E402
import equilibrio as eq  # noqa: E402
import radiacion_gas as rg  # noqa: E402

MASA_EL = np.array([12.011, 1.008, 15.999, 14.007]) * 1e-3
SUB = str.maketrans("0123456789.", "₀₁₂₃₄₅₆₇₈₉.")


def formula_txt(f):
    return "".join(f"{el}{('' if n == 1 else str(n)).translate(SUB)}" for el, n in f.items())


def atomos_por_kg(lado):
    b = np.zeros(4)
    for c in lado:
        v = np.array([c["formula"].get(el, 0) for el in "CHON"], float)
        b += c["frac_masa"] / (v @ MASA_EL) * v
    return b


def coef(x):
    return f"{x:g}" if abs(x - round(x)) < 1e-9 else f"{x:.2f}".rstrip("0")


def ecuacion(comb, ox):
    """Reacción completa de 1 molécula de combustible con el oxidante (primer componente del lado ox)."""
    C, H, O, N = (comb["formula"].get(el, 0) for el in "CHON")
    oxf = ox["formula"]
    # O que le sobra a cada molécula de oxidante después de cerrar su propio C y su propio H
    o_por_ox = oxf.get("O", 0) - 2 * oxf.get("C", 0) - oxf.get("H", 0) / 2
    nu = (2 * C + H / 2 - O) / o_por_ox
    n2 = (N + nu * oxf.get("N", 0)) / 2
    H = H + nu * oxf.get("H", 0)
    C = C + nu * oxf.get("C", 0)
    t = lambda n, sp: sp if abs(n - 1) < 1e-9 else f"{coef(n)} {sp}"
    izq = f"{formula_txt(comb['formula'])} + {t(nu, formula_txt(oxf))}"
    der = " + ".join(x for x in (t(C, "CO₂") if C else "", t(H / 2, "H₂O") if H else "", t(n2, "N₂") if n2 else "") if x)
    return f"{izq} → {der}"


def h_productos_298(b):
    """Entalpía de CO2 + H2O(g) + N2 a 298 K para los átomos b (combustión completa), J por kg."""
    hm = lambda sp: float(eq.h_RT(298.15)[eq.IDX[sp]] * eq.RU * 298.15)
    C, H, O, N = b
    return C * hm("CO2") + H / 2 * hm("H2O") + N / 2 * hm("N2")


def resumir(clave, P, pc, p_amb, D_cam_cm):
    ox, cb = P["oxidante"], P["combustible"]
    bo, bf = atomos_por_kg(ox), atomos_por_kg(cb)
    of_st = (2 * bf[0] + bf[1] / 2 - bf[2]) / (bo[2] - 2 * bo[0] - bo[1] / 2)
    of = P["OF"]
    b0, h0 = eq.reactivos_mezcla(ox, cb, of)
    t0 = time.time()
    r = eq.rendimiento(of, pc, E.REACCIONES["eps_tobera"], p_amb, reac=(b0, h0))
    x = r["n"] / r["n"].sum()
    top = [(eq.ESPECIES[i], float(x[i])) for i in np.argsort(-x)[:8] if x[i] > 1e-3]
    xh, xc = float(x[eq.IDX["H2O"]]), float(x[eq.IDX["CO2"]])
    Pb = pc / 1e5
    L = E.RADIACION["C_Lm"] * D_cam_cm
    eg, eh, ec, de = (float(v) for v in rg.eps_gas(r["Tc"], xh * Pb, xc * Pb, Pb, L))
    b_st, h_st = eq.reactivos_mezcla(ox, cb, of_st)
    dhR = (h_st - h_productos_298(b_st)) / 1e6
    barrido = []
    for o in P["OF_barrido"]:
        bb, hh = eq.reactivos_mezcla(ox, cb, o)
        Tc, _ = eq.equilibrio_HP(hh, pc, bb)
        barrido.append([o, float(Tc)])
    comp = lambda c: dict(nombre=c["nombre"], formula=formula_txt(c["formula"]), frac_masa=c["frac_masa"],
                          fase=c["fase"], T_K=c["T_K"], fuente=c.get("fuente", ""),
                          h_kJ_mol=(c["h_J_mol"] if "h_J_mol" in c else
                                    float(eq.h_RT(c["nasa7"][1])[eq.IDX[c["nasa7"][0]]] * eq.RU * c["nasa7"][1]) - c["nasa7"][2]) / 1e3,
                          hvap_kJ_mol=(c["nasa7"][2] / 1e3 if "nasa7" in c else None))
    out = dict(
        clave=clave, nombre=P["nombre"], etiqueta=P["etiqueta"], criogenico=P.get("criogenico", False),
        oxidante=[comp(c) for c in ox], combustible=[comp(c) for c in cb],
        ecuaciones=[ecuacion(c, ox[0]) for c in cb if atomos_por_kg([dict(c, frac_masa=1.0)]) @ [2, 0.5, -1, 0] > 1e-6],
        OF=of, OF_est=float(of_st), phi=float(of_st / of), Pc_bar=Pb,
        h_reactivos_kJ_kg=h0 / 1e3, dhR_MJ_kg=float(dhR),
        Tc=float(r["Tc"]), MW=float(r["MW"] * 1e3), gamma=float(r["gamma_f"]), cp=float(r["cp_f"]),
        cstar=float(r["equilibrio"]["cstar"]), Isp_amb=float(r["equilibrio"]["Isp_amb"]),
        Isp_vac=float(r["equilibrio"]["Isp_vac"]), Te=float(r["equilibrio"]["Te"]),
        productos=top, x_H2O=xh, x_CO2=xc, p_H2O_bar=xh * Pb, p_CO2_bar=xc * Pb,
        L_m_cm=L, eps_g=eg, eps_H2O=eh, eps_CO2=ec, solape=de,
        q_rad_MW_m2=float(rg.q_rad(r["Tc"], 600.0, xh * Pb, xc * Pb, Pb, L, E.RADIACION["eps_pared"]) / 1e6),
        fuera_de_rango_rad=bool(r["Tc"] > rg.T_MAX), barrido_OF_Tc=barrido)
    print(f"{P['nombre']:18s} O/F {of:4.2f} (est. {of_st:5.2f}, φ {of_st / of:4.2f}): Tc {r['Tc']:6.0f} K, MW {r['MW'] * 1e3:5.2f}, "
          f"γ {r['gamma_f']:.3f}, c* {out['cstar']:6.0f} m/s, Isp {out['Isp_amb']:5.1f} s | x_H2O {xh:.3f}, x_CO2 {xc:.3f}, "
          f"ε_g {eg:.3f} | Δh_R {dhR:5.2f} MJ/kg  ({time.time() - t0:.0f} s)")
    return out


def main():
    R = E.REACCIONES
    PSI = eq.PSI
    pc = R["Pc_psi"] * PSI
    p_amb = E.OPERACION["p_amb_psi"] * PSI
    D_cam_cm = 2 * E.MOTOR["r_camara"] / 10
    res = dict(Pc_psi=R["Pc_psi"], activa=R["activa"], presets={})
    for k, P in R["presets"].items():
        res["presets"][k] = resumir(k, P, pc, p_amb, D_cam_cm)
    # casos extra a otra O/F, p. ej. "E85_N2O:2.6" (la corrida de Tc = 2200 K)
    for arg in sys.argv[1:]:
        k, of = arg.split(":")
        res["presets"][f"{k}@{of}"] = resumir(k, dict(R["presets"][k], OF=float(of)), pc, p_amb, D_cam_cm)
    # comprobación: el preset E85 + N2O debe dar lo mismo que la función original del CFD
    b_a, h_a, _ = eq.reactivos(R["presets"]["E85_N2O"]["OF"])
    b_b, h_b = eq.reactivos_mezcla(R["presets"]["E85_N2O"]["oxidante"], R["presets"]["E85_N2O"]["combustible"],
                                   R["presets"]["E85_N2O"]["OF"])
    print(f"comprobación E85/N2O contra reactivos(): Δb {np.abs(b_a - b_b).max():.1e}, Δh {abs(h_a - h_b):.1e} J/kg")
    ruta = os.path.join(RAIZ, "results", "reacciones.json")
    json.dump(res, open(ruta, "w"), ensure_ascii=False, indent=1)
    print("Guardado", ruta)


if __name__ == "__main__":
    main()
