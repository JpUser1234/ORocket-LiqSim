"""Barrido de sensibilidad del caso C (pared calentada por el gas simulado) y duración máxima del encendido.

Uso:  python src/sim/sensibilidad_termica.py        (~20–40 min; results/sensibilidad_C.json y docs/images/study/sensibilidad_C.png)

QUÉ SE VARÍA Y DE DÓNDE SALE CADA FACTOR
1) h de Bartz × 0.7 / × 1.3. Es la dispersión típica de la correlación frente a ensayos (±30 %).

2) Gas más caliente junto a la pared: O/F local 2.5 o 3.0 en lugar de 2.0 (veta del inyector más oxidante).
   - Temperatura. T_aw = T + r·V²/(2c_p) y T = T_0·(T/T_0)(M, γ). Con el mismo campo de Mach, T_aw, T_0 y T
     escalan con la T de llama: f_T = Tc(O/F) / Tc(2.0), con Tc del equilibrio químico (equilibrio.py).
   - h, con el mismo G y el mismo D: h ∝ μ_0^0.2 · c_p / Pr^0.6, con μ_0 ∝ MW^0.5·T_0^0.6 y Pr = 4γ/(9γ−5).
     Entonces f_h = (MW/MW₂)^0.1 · (Tc/Tc₂)^0.12 · (c_p/c_p₂) · (Pr₂/Pr)^0.6, un efecto de ~1 %.

3) Radiación del gas. Al H₂O y el CO₂ los ve la pared como un cuerpo gris de emisividad ε_g ≈ 0.15–0.2,
   según Hottel con p_H2O·L ≈ 0.24 atm·ft y la corrección por presión (L ≈ 0.95·D, p = 17.4 atm).
   Es la cota gris con la que se hizo el barrido. El cálculo por bandas (radiacion_gas.py, Leckner) da ε_g ≈ 0.11 en la
   cámara: la radiación real queda por debajo de estos casos.
   q_rad = ε·σ·(T_g⁴ − T_w⁴), linealizado como un Robin con h_r = ε·σ·(T_g² + T_w²)(T_g + T_w).

Umbrales:
- 1670 K, solidus del 304: empieza a fundirse.
- 1273 K (1000 °C): referencia orientativa a partir de la cual el 304 conserva poca resistencia mecánica.
"""
import json
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from rutas import COMB, fig as ruta_fig, res  # noqa: E402
import entradas as E  # noqa: E402
import termico_acoplado as tc  # noqa: E402
import camara_tobera_2d as m2d  # noqa: E402

T_SOLIDUS, T_RESIST = E.MATERIAL["T_solidus"], E.MATERIAL["T_resistencia"]
T_FIN = E.SENSIBILIDAD["t_fin_s"]
T_ENC = E.TERMICO["t_encendido_s"]


def factores_of(lista_of, of_cfd, pc_psi=E.OPERACION["Pc_psi"]):
    """f_T y f_h para cada O/F, relativos a la O/F con que se corrió el CFD (ver docstring)."""
    sys.path.insert(0, COMB)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import equilibrio as eq
    pc = pc_psi * 6894.757
    props = {}
    for of in sorted(set([of_cfd] + list(lista_of))):
        b0, h0, _ = eq.reactivos(of)
        T, n = eq.equilibrio_HP(h0, pc, b0)
        pr = eq.propiedades(T, pc, n)
        g = pr["gamma"]
        props[of] = dict(Tc=float(T), MW=float(pr["MW"]), cp=float(pr["cp"]), Pr=4 * g / (9 * g - 5))
    b = props[of_cfd]
    out = {}
    for of, p in props.items():
        fT = p["Tc"] / b["Tc"]
        fh = (p["MW"] / b["MW"]) ** 0.1 * fT ** 0.12 * (p["cp"] / b["cp"]) * (b["Pr"] / p["Pr"]) ** 0.6
        out[of] = dict(f_T=fT, f_h=fh, Tc=p["Tc"])
    return out


def main():
    casos = E.SENSIBILIDAD["casos"]   # nombre, h×, O/F junto a la pared, ε_g
    of_cfd = float(json.loads(str(np.load(res("cfd_pluma.npz"))["gas"]))["of"])
    fo = factores_of([c[2] for c in casos], of_cfd)
    for of, f in sorted(fo.items()):
        print(f"O/F {of}: Tc = {f['Tc']:.0f} K, f_T = {f['f_T']:.3f}, f_h(propiedades) = {f['f_h']:.3f}")
    pared, info = tc.datos_pared("2d")
    mesh = m2d.malla_acero()
    ext_nodes = np.unique(mesh.facets[:, mesh.boundaries["ext"]])
    puntos = {k: ext_nodes[np.abs(mesh.p[0, ext_nodes] / m2d.MM - zz) < 1.0]
              for k, zz in (("camara_media", 55.0), ("brida", -12.0), ("ranura", -31.0), ("salida", -50.0))}
    resultados = []
    for nombre, fh, of, eps in casos:
        t0 = time.time()
        f = fo[of]
        tiempos, campos, bal, _ = tc.simular_C(mesh, pared, t_fin=T_FIN, f_h=fh * f["f_h"], f_T=f["f_T"],
                                                eps_g=eps, T_parar=T_SOLIDUS)
        th = bal["Tmax_hist"]
        cruce = lambda Tu: float(th[np.argmax(th[:, 1] >= Tu), 0]) if (th[:, 1] >= Tu).any() else None
        k75 = np.argmin(np.abs(tiempos - T_ENC))
        llego_75 = th[-1, 0] >= T_ENC - 1e-9
        r = dict(nombre=nombre, f_h=fh, of=of, eps=eps, Taw_max=float(f["f_T"] * pared["Taw"].max()),
                 t_1000C=cruce(T_RESIST), t_solidus=cruce(T_SOLIDUS),
                 Tgas_75=float(np.interp(T_ENC, th[:, 0], th[:, 1])) if llego_75 else None,
                 ext_75={k: float(campos[k75][v].max()) for k, v in puntos.items()} if llego_75 else None,
                 Tgas_fin=float(th[-1, 1]), t_fin=float(th[-1, 0]),
                 err_balance=float((bal["Q_gas"] - bal["Q_ext"] - bal["E_alm"]) / bal["Q_gas"]),
                 hist=th[::5].tolist())
        resultados.append(r)
        fmt = lambda x: "—" if x is None else f"{x:5.1f} s"
        t75 = "fundido" if r["Tgas_75"] is None else f"{r['Tgas_75']:5.0f} K"
        print(f"{nombre:36s} T_aw,máx {r['Taw_max']:5.0f} K | T gas a {T_ENC:g} s {t75} | "
              f"1000 °C en {fmt(r['t_1000C'])} | solidus en {fmt(r['t_solidus'])} | "
              f"balance {100 * r['err_balance']:+.2f} % ({time.time() - t0:.0f} s)", flush=True)
    json.dump(dict(info=info, factores_of={str(k): v for k, v in fo.items()}, casos=resultados),
              open(res("sensibilidad_C.json"), "w"), indent=1)
    figura(resultados)


def figura(resultados):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    for r in resultados:
        h = np.array(r["hist"])
        estilo = "-" if r["nombre"] in ("nominal",) or r["nombre"].startswith(("pesimista", "peor")) else "--"
        ax.plot(h[:, 0], h[:, 1], estilo, lw=2 if estilo == "-" else 1.3, label=r["nombre"])
    ax.axhline(T_SOLIDUS, color="k", lw=0.8)
    ax.text(0.2, T_SOLIDUS + 15, f"solidus del 304 ({T_SOLIDUS:.0f} K)", fontsize=9)
    ax.axhline(T_RESIST, color="gray", lw=0.8, ls=":")
    ax.text(0.2, T_RESIST + 15, "1000 °C: el 304 conserva poca resistencia", fontsize=9, color="gray")
    ax.axvline(T_ENC, color="gray", lw=0.8)
    ax.text(T_ENC + 0.1, 420, f"{T_ENC:g} s (encendido de diseño)", fontsize=9, color="gray")
    ax.set_xlabel("tiempo de encendido [s]")
    ax.set_ylabel("T máxima del acero, lado gas [K]")
    ax.set_title("Sensibilidad del caso C: temperatura máxima de la garganta")
    ax.set_xlim(0, T_FIN); ax.set_ylim(300, 1800); ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(ruta_fig("sensibilidad_C.png"), dpi=120)
    print("figura:", ruta_fig("sensibilidad_C.png"))


if __name__ == "__main__":
    main()
