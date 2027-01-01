"""Puertas de la inyección líquida (python src/combustion/gotas.py --pruebas). Cada una compara con algo calculado por otro camino."""
import math
import sys

import numpy as np
import jax
import jax.numpy as jnp

import cfd_general as G2
import cfd_general_3d as G3
import equilibrio as eq
import compilado as CP  # noqa: E402
import gotas as GO
import entradas as E

PSI = GO.PSI


def _gas(clave="E85_N2O", of=2.5, p=1.7e6, liquidos=(True, True)):
    return G2.modelo_gas(of, p, 300.0, clave, liquidos), E.REACCIONES["presets"][clave]


def _montar(n, h, tipos, gas, P, p_ini, tau=3e-4, Dt=0.01, cfl=0.4):
    M = G3._caja(n, h, tipos)
    liq = GO.preparar(M, gas, P, p_ini, verbo=lambda *a, **k: None)
    S = G3.construir(M, gas, cfl, tau, Dt, jnp.float64, liq)
    return M, liq, S


def _suelta(D, X, v, d, T, m=None, g=0, N=1):
    """Estado con N paquetes puestos a mano (una gota por paquete si no se da la masa)."""
    P = D["iniciar"]()
    rl = D["grupos"][g]["rl"]
    X, v = np.broadcast_to(np.array(X, float), (N, 3)).T, np.broadcast_to(np.array(v, float), (N, 3)).T
    m1 = rl * math.pi / 6 * np.broadcast_to(d, (N,)) ** 3
    mp = m1 if m is None else np.broadcast_to(m, (N,))
    P = dict(P, X=P["X"].at[:, :N].set(X), v=P["v"].at[:, :N].set(v), m=P["m"].at[:N].set(mp), n=P["n"].at[:N].set(mp / m1), T=P["T"].at[:N].set(T),
             g=P["g"].at[:N].set(g), t=jnp.asarray(-1e9))
    return dict(P, c=P["c"].at[:N].set(jnp.maximum(D["celda"](D["a_q"](P["X"]))[:N], 0)))


def main():
    malas = 0
    E.GOTAS.update(parcelas=6000)                     # aquí basta con menos paquetes

    def dice(ok, txt):
        nonlocal malas
        malas += not ok
        print(("  ok    " if ok else "  FALLA ") + txt, flush=True)

    # 1 · presión de vapor y calor total contra lo que dicen las tablas (puntos que no se usaron para ajustar las constantes)
    f = GO.liquido(E.REACCIONES["presets"]["E85_N2O"]["oxidante"])
    dice(abs(GO.p_sat(f, 282.04) / 38.96e5 - 1) < 0.03, f"N₂O a 282 K: presión de vapor {GO.p_sat(f, 282.04) / 1e5:.2f} bar (tabla 38.96)")
    mez = GO.liquido(E.REACCIONES["presets"]["E85_N2O"]["combustible"])
    p1 = 1e6
    x = np.array([c["frac_masa"] / M for c, M in zip(E.REACCIONES["presets"]["E85_N2O"]["combustible"], (46.069, 114.23))]); x /= x.sum()
    raoult = lambda T: sum(a * GO.p_sat(dict(zip("AB", GO._antoine(E.LIQUIDOS[e])), C=E.LIQUIDOS[e]["C"]), T) for a, e in zip(x, ("C2H5OH", "C8H18,isooctane")))
    dice(abs(raoult(GO.T_sat(mez, p1)) / p1 - 1) < 0.01, f"E85 hierve a {GO.T_sat(mez, p1):.1f} K con 10 bar: la suma de Raoult ahí da {raoult(GO.T_sat(mez, p1)) / 1e5:.3f} bar")

    # 2 · arrastre: una gota lanzada en gas quieto, contra la ecuación integrada aparte (scipy)
    from scipy.integrate import solve_ivp
    gas, P = _gas()
    n, h = (24, 6, 6), 1e-3
    M, liq, S = _montar(n, h, {(0, 0): ("in_m", dict(m="0.01", T="298", prop=1, fase=1, d32="50"))}, gas, P, 1.7e6)
    D = S["gotas"]
    gr = D["grupos"][0]
    pr = {k: float(gr[k]) for k in ("A", "B", "C", "pc", "TL", "L", "cl", "rl", "cpv", "Rv")}
    W = np.zeros((8, M["N"])); W[0], W[4] = 1.7e6 / (gas["R"][3] * 200.0), 1.7e6
    W = jnp.asarray(W)
    d0, v0 = 40e-6, 12.0
    Q = _suelta(D, (0.002, 0.003, 0.003), (v0, 0, 0), d0, 200.0)      # tan fría como el gas: ni se calienta ni evapora, solo se frena

    def pasos(D, W, dt):
        z = jnp.zeros((8, W.shape[1]))
        return jax.jit(lambda Q, n: jax.lax.fori_loop(0, n, lambda _, Q: D["paso"](z, Q, W, jnp.asarray(dt))[1], Q))
    dt, N = 2e-7, 1500
    Q = pasos(D, W, dt)(Q, N)
    rg = float(W[0, 0])
    Rm = float(gas["R"][3])
    mu = 46.6e-10 * 17.857967 * math.sqrt(8314.462618 / Rm) * (1.8 * 200.0) ** 0.6

    def der(t, y):
        Re = max(rg * y[0] * d0 / mu, 1e-12)
        return [-y[0] * 18 * mu / (gr["rl"] * d0 * d0) * (1 + 0.15 * Re ** 0.687), y[0]]
    r = solve_ivp(der, (0, N * dt), [v0, 0.002], rtol=1e-9, atol=1e-12)
    ev, ex = float(Q["v"][0, 0]) / r.y[0, -1] - 1, (float(Q["X"][0, 0]) - 0.002) / (r.y[1, -1] - 0.002) - 1
    dice(abs(ev) < 5e-3 and abs(ex) < 5e-3, f"arrastre: {v0} → {r.y[0, -1]:.2f} m/s en {N * dt * 1e3:.1f} ms; error {100 * ev:+.2f} % en velocidad, {100 * ex:+.2f} % en distancia")

    # 3 · ley d²: gota en gas caliente y quieto. La temperatura de bulbo húmedo y la pendiente se resuelven aparte (bisección, NumPy)
    from scipy.optimize import brentq
    Tg, p = 2000.0, 1.0e6
    W = np.zeros((8, M["N"])); W[0], W[4] = p / (Rm * Tg), p
    W = jnp.asarray(W)
    cg = float(gas["cp"][3])

    def leyes(T):
        X = GO.p_sat(gr, T) / p
        Ys = X / gr["Rv"] / (X / gr["Rv"] + (1 - X) / Rm)
        Yf, Tf = 2 / 3 * Ys, T + (Tg - T) / 3
        cf, Rf = Yf * gr["cpv"] + (1 - Yf) * cg, Yf * gr["Rv"] + (1 - Yf) * Rm
        g = cf / (cf - Rf)
        muPr = 46.6e-10 * 17.857967 * math.sqrt(8314.462618 / Rf) * (1.8 * Tf) ** 0.6 * (9 * g - 5) / (4 * g)
        lnB = -math.log(1 - Ys)
        L = gr["L"] + (gr["cpv"] - gr["cl"]) * (T - gr["TL"])
        return lnB, muPr, gr["cpv"] * (Tg - T) / math.expm1(gr["cpv"] / cf * lnB) - L
    Tw = brentq(lambda T: leyes(T)[2], 300, GO.T_sat(gr, p) - 1e-3)
    lnB, muPr, _ = leyes(Tw)
    K = 8 * muPr / gr["rl"] * lnB
    d0 = 20e-6
    Q = _suelta(D, (0.012, 0.003, 0.003), (0, 0, 0), d0, 298.0)
    d2, tt, t = [], [], 0.0
    dt, corre = 1e-7, pasos(D, W, 1e-7)
    while t < 5e-3:
        Q = corre(Q, 50); t += 50 * dt
        if not float(Q["m"][0]) > 0:
            break
        d2.append((6 * float(Q["m"][0]) / (math.pi * gr["rl"])) ** (2 / 3)); tt.append(t)
        Tq = float(Q["T"][0])
    d2, tt = np.array(d2), np.array(tt)
    q = d2 < 0.5 * d0 ** 2
    pend = -np.polyfit(tt[q], d2[q], 1)[0]
    dice(abs(pend / K - 1) < 0.01 and abs(Tq - Tw) < 1.0, f"ley d²: baja {pend * 1e6:.4f} mm²/s contra {K * 1e6:.4f} resuelto aparte; bulbo húmedo {Tq:.1f} K contra {Tw:.1f}")

    # 4 · caja cerrada con el gas acoplado: entre gotas y gas no se pierde masa ni energía, y lo que sale del vapor es lo que gana el gas
    M, liq, S = _montar((12, 12, 12), 1e-3, {(0, 0): ("in_m", dict(m="0.02", T="298", prop=1, fase=1, d32="30")), (0, 1): ("in_m", dict(m="0.05", T="282", prop=0, fase=1, d32="30"))}, gas, P, 1.7e6)
    D = S["gotas"]
    rng = np.random.default_rng(1)
    N = 3000
    W = np.zeros((8, M["N"])); W[0], W[4] = 1.7e6 / (Rm * gas["Tc"]), 1.7e6
    U = U0 = S["cons"](jnp.asarray(W))
    Q = _suelta(D, rng.uniform(1e-4, 0.0119, (N, 3)), rng.normal(0, 40, (N, 3)), 20e-6 * rng.uniform(0.3, 1.5, N), 298.0, m=2.0e-9, N=N)
    k = np.arange(N) % 2                                                     # la mitad son N₂O a 282 K: hierven de golpe
    Q["g"] = Q["g"].at[:N].set(jnp.asarray(k, jnp.int32)); Q["T"] = Q["T"].at[:N].set(np.where(k, 282.0, 298.0))
    vc = M["h"] ** 3
    tot = lambda U, Q: np.array([float(U[0].sum()) * vc + float(Q["m"].sum()), float(U[4].sum()) * vc + float(D["medir"](Q, S["prim"](U))["energia"])])
    q0, E0 = Q, tot(U, Q)
    for _ in range(20):
        U, Q, t, _ = S["avanzar_g"](U, Q, 100, S["B"])
    E1 = tot(U, Q)
    dice(np.abs(E1 / E0 - 1).max() < 1e-11, f"caja cerrada con {N} paquetes: masa y energía de gotas + gas cambian {abs(E1[0] / E0[0] - 1):.1e} y {abs(E1[1] / E0[1] - 1):.1e}; quedó en gotas el {100 * float(Q['m'].sum() / q0['m'].sum()):.0f} %")
    dk = [float((q0["m"] * (q0["g"] == j)).sum() - (Q["m"] * (Q["g"] == j)).sum()) for j in (0, 1)]
    quem = [dk[1] - float(U[5].sum()) * vc, dk[0] - float(U[6].sum()) * vc]
    dice(abs(quem[0] / gas["so"] / (quem[1] / gas["sf"]) - 1) < 1e-9, f"lo evaporado que ya no está como vapor se quemó en proporción O/F: {quem[0] / quem[1]:.6f} (O/F {gas['of']})")
    if CP.sirve():                                                           # el gas compilado (compilado.py) y las gotas en JAX, contra todo en JAX
        ug, qg, tg, _ = CP.con_gotas(CP.de_3d(M, gas, 0.4, 3e-4, 0.01, G3.salida_blanda(M)), S)(U0, q0, 20)
        uj, qj, tj, _ = S["avanzar_g"](U0, q0, 20, S["B"])
        e = max(float((jnp.abs(ug - uj).max(1) / jnp.maximum(jnp.abs(uj).max(1), 1.0)).max()), float(jnp.abs(qg["m"] - qj["m"]).max() / qj["m"].max()), abs(tg / float(tj) - 1))
        dice(e < 1e-9, f"compilado contra JAX, con gotas: diferencia {e:.1e}")
    # cantidad de movimiento: en un solo paso, lejos de las paredes, gotas + gas
    U1, Q1 = D["paso"](U0, q0, S["prim"](U0), jnp.asarray(1e-8))
    pm = [np.asarray((U_[1:4]).sum(1)) * vc + np.asarray((Q_["m"] * Q_["v"]).sum(1)) for U_, Q_ in ((U0, q0), (U1, Q1))]
    esc = float((q0["m"] * jnp.abs(q0["v"][0])).sum())
    dentro = np.abs(np.asarray(q0["X"])[:, :N] - 0.006).max() < 0.006
    dice(dentro and np.abs(pm[1] - pm[0]).max() / esc < 1e-10, f"cantidad de movimiento de gotas + gas en un paso: cambia {np.abs(pm[1] - pm[0]).max() / esc:.1e}")

    # 5 · quemar los líquidos da la Tc del equilibrio. Por kilo que entra líquido a la temperatura de su ficha y sale quemado:
    #     Σ s·h_líq = cp_p·Tc. Se llena una caja cerrada desde casi vacío: el gas además recibe el trabajo de empujar, y T → γ·Tc
    for clave, of in (("E85_N2O", 2.5), ("LH2_LOX", 6.0)):
        gas2, P2 = _gas(clave, of)
        lo, lf = GO.liquido(P2["oxidante"]), GO.liquido(P2["combustible"])
        hm = gas2["so"] * GO.h_liq(lo, gas2["cp"][0], lo["T_K"], gas2["q"]) + gas2["sf"] * GO.h_liq(lf, gas2["cp"][1], lf["T_K"], gas2["q"])
        dice(abs(hm / (gas2["cp"][3] * gas2["Tc"]) - 1) < 1e-12, f"{P2['nombre']}: los líquidos a {lo['T_K']:.0f} y {lf['T_K']:.0f} K traen justo la entalpía de los productos a Tc = {gas2['Tc']:.0f} K")
    M, liq, S = _montar((8, 8, 8), 1e-3, {(0, 0): ("in_m", dict(m="0.01", T="298.15", prop=1, fase=1, d32="10")), (0, 1): ("in_m", dict(m="0.025", T="282", prop=0, fase=1, d32="10"))},
                        gas, P, 1.7e6, tau=1e-5, Dt=0.05)
    D = S["gotas"]
    N, vol = 4000, M["N"] * vc
    W = np.zeros((8, M["N"])); W[0], W[4] = 1.7e6 / (Rm * gas["Tc"]), 1.7e6
    U = S["cons"](jnp.asarray(W))
    m0 = float(U[0].sum()) * vc
    k = np.arange(N) % 2
    Q = _suelta(D, rng.uniform(1e-4, 0.0079, (N, 3)), (0, 0, 0), 5e-6, np.where(k, P["oxidante"][0]["T_K"], 298.15), m=2 / N * m0 * np.where(k, gas["so"], gas["sf"]), N=N)
    Q["g"] = Q["g"].at[:N].set(jnp.asarray(k, jnp.int32))
    # la misma masa de gota pero con la densidad de su líquido
    rl = np.array([g["rl"] for g in D["grupos"]])[k]
    Q["n"] = Q["n"].at[:N].set(Q["m"][:N] / (rl * math.pi / 6 * 5e-6 ** 3))
    t = 0.0
    for _ in range(14):
        U, Q, dt, _ = S["avanzar_g"](U, Q, 150, S["B"]); t += float(dt)
    Wf = S["prim"](U)
    T_media = float((Wf[4] / S["mezcla"](Wf[5], Wf[6], Wf[7])[1]).sum() / Wf[0].sum())
    g_ = gas["cp"][3] / (gas["cp"][3] - Rm)
    esp = 0.5 * (gas["Tc"] + g_ * gas["Tc"])
    sin_q = float((U[5] + U[6]).sum() / U[0].sum())
    dice(abs(T_media / esp - 1) < 0.01 and sin_q < 0.01, f"caja cerrada: a los productos a Tc se les añade su misma masa en gotas y se queman: {T_media:.0f} K contra {esp:.0f} esperados, la media de Tc y γ·Tc (sin quemar {100 * sin_q:.2f} %, {t * 1e3:.2f} ms)")

    # 5b · lo que se pide que entre es lo que entra
    M, liq, S = _montar((10, 10, 10), 1e-3, {(0, 0): ("in_m", dict(m="0.02", T="298.15", prop=1, fase=1, d32="20", cono=60)), (0, 1): ("in_p", dict(p0="600", T0="282", prop=0, fase=1, d32="20", A_or="0.4"))}, gas, P, 1.7e6)
    D = S["gotas"]
    W = np.zeros((8, M["N"])); W[0], W[4] = 1.7e6 / (Rm * gas["Tc"]), 1.7e6
    U, Q = S["cons"](jnp.asarray(W)), D["iniciar"]()
    m0, md0 = float(U[0].sum()) * vc, np.asarray(D["medir"](Q, S["prim"](U))["md"])
    U, Q, t, _ = S["avanzar_g"](U, Q, 1000, S["B"]); t = float(t)
    g2 = D["grupos"][1]
    bern = g2["Cd"] * 0.4e-6 * math.sqrt(2 * g2["rl"] * (600 * PSI - 1.7e6))
    gana = float(U[0].sum()) * vc - m0 + float(Q["m"].sum() + Q["acum"].sum())
    dice(abs(md0[1] / bern - 1) < 1e-9 and abs(float(Q["iny"][0]) / (0.02 * t) - 1) < 1e-9 and abs(gana / float(Q["iny"].sum()) - 1) < 1e-9,
         f"inyección: {0.02 * t * 1e6:.4f} mg pedidos, {float(Q['iny'][0]) * 1e6:.4f} dentro; por presión, Cd·A·√(2ρΔp) = {bern:.5f} kg/s y entra {md0[1]:.5f}; gas + gotas ganan lo inyectado a {abs(gana / float(Q['iny'].sum()) - 1):.0e}")

    # 6 · ebullición súbita: N₂O a 282 K en gas a 1.7 MPa que está a su temperatura de ebullición: no hay de dónde sacar calor salvo de la gota
    Tb = GO.T_sat(f, 1.7e6)
    W = np.zeros((8, M["N"])); W[0], W[4], W[5] = 1.7e6 / (gas["R"][0] * Tb), 1.7e6, 1.0
    W = jnp.asarray(W)
    Q = _suelta(D, (0.005, 0.005, 0.005), (0, 0, 0), 400e-6, 282.04, g=1); mi = float(Q["m"][0])
    Q = pasos(D, W, 5e-5)(Q, 10000)
    c = f["cl"]
    # lo que se enfría paga lo que evapora: m·c·dT = L(T)·dm, integrado de 282 K a la ebullición
    TT = np.linspace(282.04, Tb, 20001); LL = f["L"] + (gas["cp"][0] - c) * (TT - f["TL"])
    x_ex = 1 - math.exp(np.trapezoid(c / LL, TT))
    x_ = 1 - float(Q["m"][0]) / mi
    dice(abs(x_ - x_ex) < 0.01, f"ebullición súbita del N₂O (282 → {Tb:.0f} K a 1.7 MPa): se evapora el {100 * x_:.1f} %, balance de energía {100 * x_ex:.1f} %")

    # 7 · paredes y salida: las gotas no atraviesan paredes, y por la salida se cuenta lo que se va
    M, liq, S = _montar((20, 8, 8), 1e-3, {(0, 0): ("in_m", dict(m="0.02", T="298", prop=1, fase=1, d32="60", A_or="0.5", cono=45)), (0, 1): ("out", dict(p="200", T="284"))}, gas, P, 200 * PSI)
    D = S["gotas"]
    W = np.zeros((8, M["N"])); W[0], W[4], W[7] = 200 * PSI / (gas["R"][2] * 284), 200 * PSI, 1.0
    U, Q, t = S["cons"](jnp.asarray(W)), D["iniciar"](), 0.0
    malo = 0
    for _ in range(12):
        U, Q, dt, _ = S["avanzar_g"](U, Q, 200, S["B"]); t += float(dt)
        X = np.asarray(Q["X"])[:, np.asarray(Q["m"]) > 0]
        malo += int(((X < 0) | (X > np.array([[0.02], [0.008], [0.008]]))).any(0).sum())
    fu = float(Q["fuera"])
    cta = float(Q["m"].sum() + Q["acum"].sum() + Q["ev"]) + fu
    dice(malo == 0 and fu > 0 and abs(cta / (0.02 * t) - 1) < 1e-9, f"paredes y salida: 0 gotas fuera de la caja; inyectado = en vuelo + evaporado + salido ({0.02 * t * 1e6:.3f} mg; salió el {100 * fu / (0.02 * t):.0f} %)")
    #     guardar en disco, volver a leer y seguir da lo mismo, bit a bit, que no haber parado
    import io
    caja = io.BytesIO(); np.savez(caja, U=np.asarray(U), **GO.a_disco(Q)); caja.seek(0)
    Z = np.load(caja)
    a_, b_ = S["avanzar_g"](U, Q, 100, S["B"]), S["avanzar_g"](jnp.asarray(Z["U"]), GO.de_disco(Z, D["iniciar"]()), 100, S["B"])
    dice(np.array_equal(a_[0], b_[0]) and all(np.array_equal(a_[1][k], b_[1][k]) for k in a_[1]), "guardar, leer y seguir da los mismos números que no parar, bit a bit")

    # 8 · resbalar por un cono: en la cuña, una pared a 45° hecha de escalones. La gota tiene que avanzar pegada a ella, a V·cos²45° (la velocidad del gas
    #     a lo largo del eje, proyectada en la pared y otra vez en el eje), y no quedarse en el primer escalón
    h, nx, nr = 0.5e-3, 40, 34
    R = np.clip(30 - np.arange(nx), 6, None)
    fl = np.arange(nr)[None] < R[:, None]
    bx, br = np.zeros((nx + 1, nr), int), np.zeros((nx, nr + 1), int)
    fx = np.pad(fl, ((1, 1), (0, 0))); bx[fx[1:] != fx[:-1]] = 1; bx[0][bx[0] > 0], bx[-1][bx[-1] > 0] = 2, 3
    fr = np.pad(fl, ((0, 0), (1, 1))); br[(fr[:, 1:] != fr[:, :-1])] = 1; br[:, 0] = 4
    cont = [dict(n="pared", t="wall", p={}), dict(n="entra", t="in_m", p=dict(m="0.01", T="298", prop=1, fase=1, d32="20", A_or="1")), dict(n="sale", t="out", p=dict(p="60", T="284")), dict(n="eje", t="eje", p={})]
    M = G3._cuna_de(fl, bx, br, cont, 4, h)
    c45 = math.sqrt(0.5)
    for D_ in M["dirs"]:                                                      # la normal del CAD: la del cono
        i = (D_["tag"] == 1) & (D_["pos"][:, 0] < 24 * h) & (D_["pos"][:, 0] > 0)
        D_["n_in"][i] = [-c45, -c45, 0.0]
    liq = GO.preparar(M, gas, P, 1.7e6, verbo=lambda *a, **k: None)
    S = G3.construir(M, gas, 0.4, 3e-4, 0.01, jnp.float64, liq)
    D = S["gotas"]
    W = np.zeros((8, M["N"])); W[0], W[4], W[1] = 25.0, 1.7e6, 40.0                                          # gas frío todo hacia la salida
    Q = _suelta(D, (0.0005, 14.2e-3 * math.cos(0.5), 14.2e-3 * math.sin(0.5)), (40.0, 0, 0), 8e-6, 200.0)
    corre = pasos(D, jnp.asarray(W), 1e-7)
    Q = corre(Q, 1500); x0 = float(Q["X"][0, 0]); r0 = float(np.hypot(*Q["X"][1:, 0]))
    Q = corre(Q, 1500); x1 = float(Q["X"][0, 0]); r1 = float(np.hypot(*Q["X"][1:, 0]))
    va, vr = (x1 - x0) / 1.5e-4, (r1 - r0) / 1.5e-4
    dice(14 < va < 22 and abs(vr / va + 1) < 0.25, f"una gota resbala por un cono de 45° hecho de escalones: avanza a {va:.1f} m/s y se cierra a {-vr:.1f} (gas a 40; V·cos²45° = 20)")
    print("todas las puertas de las gotas pasan" if not malas else f"{malas} puerta(s) de las gotas fallan", flush=True)
    return 1 if malas else 0


if __name__ == "__main__":
    sys.exit(main())
