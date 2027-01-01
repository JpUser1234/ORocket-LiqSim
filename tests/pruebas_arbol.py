"""Puertas de la malla adaptativa: python tests/pruebas_arbol.py [nombre …]. Hay que pasarlas antes de una corrida larga."""
import json
import math
import pathlib
import sys

import numpy as np
import jax.numpy as jnp

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC), str(SRC / "combustion")]
import cfd_general_3d as G3
import arbol as A
import cfd_arbol as CA

GAS = dict(cp=[900.0, 1700.0, 1004.5, 1900.0], R=[189.0, 190.0, 287.0, 330.0], q=3e6, so=2 / 3, sf=1 / 3, Tc=2200.0)
PSI = G3.PSI
malas = 0


def dice(ok, txt):
    global malas
    malas += not ok
    print(("  ok    " if ok else "  FALLA ") + txt, flush=True)


def caja(n0, H0, parte=lambda x, s: np.zeros(len(x), bool), L=2, tipos=None, h=None, eje=None, dentro=None):
    """Caja de n0 cubos de lado H0; parte(x, s) dice qué celdas (centro x, lado s) se parten, hasta el nivel L. dentro(x): qué celdas son gas."""
    base = np.stack(np.meshgrid(*[np.arange(n) for n in n0], indexing="ij"), -1).reshape(-1, 3).astype(np.int64)
    p, q = {}, base
    for l in range(L):
        p[l] = q[parte((q + 0.5) * H0 / 2 ** l, H0 / 2 ** l)]
        q = A.hijas(p[l])
    p = A.equilibrar({l: v for l, v in p.items() if len(v)} or {0: base[:0]})
    niv, ijk = [], []
    for l in range(L + 1):
        q = base if l == 0 else A.hijas(p[l - 1]) if len(p.get(l - 1, ())) else base[:0]
        q = q[(q >= 0).all(1) & (q < np.array(n0) * 2 ** l).all(1)]
        if len(p.get(l, ())):
            q = q[~np.isin(A.clave(q), A.clave(p[l]))]
        if dentro is not None:
            caja.lado = H0 / 2 ** l
            q = q[dentro((q + 0.5) * H0 / 2 ** l)]
        niv.append(np.full(len(q), l)); ijk.append(q)
    niv, ijk = np.concatenate(niv), np.concatenate(ijk)
    o = A.morton(niv, ijk)
    niv, ijk = niv[o], ijk[o]
    cont, tag, dc = [dict(n="pared", t="wall", p={}, id="g0")], [], []
    cual = {}
    for (d, ex), (t, pp) in (tipos or {}).items():
        cont.append(dict(n=f"{t}{len(cont)}", t=t, p=pp, id=f"g{len(cont)}")); cual[d, ex] = len(cont)
    for d, C in enumerate(A.caras(niv, ijk)):
        b = np.flatnonzero((C["L"] < 0) | (C["R"] < 0))
        x = C["pos"][b, d] / 2.0 ** C["lf"][b]
        t = np.ones(len(b), int)
        for ex in (0, 1):
            t[np.abs(x - ex * n0[d]) < 1e-9] = cual.get((d, ex), 1)
        tag.append(t); dc.append(t - 1)
    nb = sum(map(len, tag))
    M = CA.armar(niv, ijk, np.zeros(3), h or H0, H0, np.array(n0) * int(round(H0 / (h or H0))), np.concatenate(tag), np.zeros((nb, 3), np.float32), np.concatenate(dc), cont, 2.0, eje)
    M["disco"] = dict(nombres=np.array([c["id"] for c in cont]), eje=np.zeros((0, 3)), contornos=json.dumps(cont))
    return M


def tubo_cortado(nd, R=5e-3, largo=3, parte=None, L=0, inclinado=0.0, cortar=True, Lx=0):
    """Tubo redondo cerrado, de nd celdas de diámetro, con las celdas recortadas por la pared (o en escalera). El eje no cae en ningún punto especial
    de la rejilla y puede ir inclinado. Devuelve la malla y el eje (o, a)."""
    from app import cortes as CO, mallador_arbol as MA
    H0 = 2 * R / nd * 2 ** L
    a = np.array([math.cos(inclinado), math.sin(inclinado), 0.0])
    lar = Lx or largo * H0
    m = int(math.ceil(2 * R / H0)) + 5
    n0 = (int(math.ceil((lar * a[0] + 2 * R * a[1]) / H0)) + 5, m + int(math.ceil(lar * a[1] / H0)), m)
    o = np.array([2.31 * H0 + R * a[1], (m / 2 + 0.13) * H0, (m / 2 + 0.13) * H0])
    e1, e2 = np.array([-a[1], a[0], 0.0]), np.array([0.0, 0.0, 1.0])
    k, th = 240, None
    th = 2 * np.pi * np.arange(k + 1) / k
    c = R * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    A0, A1 = o + c, o + c + lar * a
    P = np.concatenate([np.stack([A0[:-1], A0[1:], A1[1:]], 1), np.stack([A0[:-1], A1[1:], A1[:-1]], 1),
                        np.stack([A0[:-1], A0[1:], np.broadcast_to(o, (k, 3))], 1), np.stack([A1[:-1], A1[1:], np.broadcast_to(o + lar * a, (k, 3))], 1)])
    f = lambda x, s=None: ((x - o) @ a > 0) & ((x - o) @ a < lar) & (np.linalg.norm(x - o - ((x - o) @ a)[:, None] * a, axis=1) < R)
    if not cortar:
        M = caja(n0, H0, parte or (lambda x, s: np.zeros(len(x), bool)), max(L, 1), dentro=f)
        return M, (o, a)
    Q, de = MA.trocear(P, np.full(len(P), H0 / 2 ** L))
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]
    cen = P.mean(1)
    n = n * np.where(f(cen + 1e-3 * R * n), 1.0, -1.0)[:, None]
    pared = CO.Pared(Q, n[de], None, CO.muestreador(P, np.zeros(3), H0))
    vf = lambda x, s: np.where(f(x), np.maximum(pared.volumen(x, s, f(x))[0], 0.02), pared.volumen(x, s, f(x))[0])
    M = caja(n0, H0, parte or (lambda x, s: np.zeros(len(x), bool)), max(L, 1), dentro=lambda x: pared.volumen(x, np.full(len(x), caja.lado), f(x))[0] > 0.02)
    F = A.caras(M["nivel"], M["ijk"])
    ap = []
    for d, C in enumerate(F):
        s = H0 / 2.0 ** C["lf"]
        x = C["pos"] + 0.5; x[:, d] = C["pos"][:, d]
        ap.append(np.where((C["L"] >= 0) & (C["R"] >= 0), pared.area(x * s[:, None], s, d), 0.0))
    v = vf(M["x"], M["hc"])
    raiz, sobra = CO.fundir(v, M["hc"], F, ap)
    assert not sobra.any(), "rebanadas sueltas"
    S = A.cierre(F, [p * (H0 / 2.0 ** C["lf"]) ** 2 for C, p in zip(F, ap)], M["N"])
    pc = np.flatnonzero(np.linalg.norm(S, axis=0) > 1e-9 * M["hc"] ** 2)
    nb = sum(len(D["borde"]) for D in M["dirs"])
    M2 = CA.armar(M["nivel"], M["ijk"], np.zeros(3), H0, H0, M["n"], np.ones(nb, int), np.concatenate([D["n_in"] for D in M["dirs"]]).astype(np.float32), np.zeros(nb, int),
                  M["cont"], 2.0, (o, a), corte=dict(vf=v, ap=np.concatenate(ap), raiz=raiz, pc=pc, ptag=np.ones(len(pc), int), pcad=np.zeros(len(pc), int)))
    M2["disco"] = M["disco"]
    return M2, (o, a)


def al_azar(semilla, frac=0.25):
    rng = np.random.default_rng(semilla)
    return lambda x, s: rng.random(len(x)) < frac


def ondas(M, amp=0.3):
    """Un estado con todo variando suave."""
    x = M["x"] / (M["n"] * M["h"])
    W = np.zeros((8, M["N"]))
    f = lambda a, b, c, d: np.sin(2 * np.pi * (a * x[:, 0] + b * x[:, 1] + c * x[:, 2]) + d)
    W[0], W[4] = 4 * (1 + amp * f(1, 1, 0, 0.3)), 1e6 * (1 + amp * f(0, 1, 1, 1.0))
    W[1], W[2], W[3] = 200 * f(1, 0, 1, 0.0), 150 * f(0, 1, 1, 2.0), 100 * f(1, 1, 1, 1.0)
    W[5], W[6], W[7] = 0.3 + 0.2 * f(1, 0, 0, 0.0), 0.25 + 0.2 * f(0, 1, 0, 0.5), 0.1 + 0.1 * f(0, 0, 1, 0.2)
    return W


def igual():
    """Con todas las celdas iguales tiene que dar lo mismo que el solver uniforme."""
    n = (12, 10, 8)
    tipos = {(0, 0): ("in_m", dict(m="0.05", T="300", prop=2)), (0, 1): ("out", dict(p="60", T="284")), (1, 0): ("in_p", dict(p0="200", T0="300", prop=0))}
    M = caja(n, 1e-3, tipos=tipos)
    Mu = G3._caja(n, 1e-3, tipos)
    k = Mu["num"][tuple(M["ijk"].T)]
    W = ondas(M)
    Wu = np.zeros_like(W); Wu[:, k] = W
    S, Su = CA.construir(M, GAS, 0.4, 3e-5, 0.01, jnp.float64), G3.construir(Mu, GAS, 0.4, 3e-5, 0.01, jnp.float64)
    a, wa = S["rhs"](S["cons"](jnp.asarray(W)), S["B"])
    b, wb = Su["rhs"](Su["cons"](jnp.asarray(Wu)), Su["B"])
    a, b = np.asarray(a), np.asarray(b)[:, k]
    e = float((np.abs(a - b).max(1) / np.abs(b).max(1)).max())
    dice(e < 1e-11, f"celdas iguales: dU/dt igual que en el solver uniforme ({e:.1e}), con entradas, salida, reacción y difusión")
    e = abs(float(S["dt_de"](wa)) / float(Su["dt_de"](wb)) - 1)
    dice(e < 1e-12, f"y el mismo Δt ({e:.1e})")


def cerrada():
    """Masa, energía y proporción de lo quemado en una caja cerrada con celdas de tres tamaños puestas al azar."""
    M = caja((8, 6, 6), 2e-3, al_azar(1), 2)
    S = CA.construir(M, GAS, 0.4, 3e-5, 0.01, jnp.float64)
    x = M["x"] / (M["n"] * M["h"])
    W = ondas(M)
    W[0], W[4] = np.where(x[:, 0] < 0.4, 8.0, 1.0), np.where(x[:, 1] < 0.5, 2e6, 2e5)
    W[5], W[6], W[7] = np.where(x[:, 2] < 0.5, 0.8, 0.1), np.where(x[:, 2] < 0.5, 0.05, 0.6), 0.0
    U0 = S["cons"](jnp.asarray(W))
    U, t, _ = S["avanzar"](U0, 200, S["B"])
    s0, s1 = (np.asarray(U0) * M["V"]).sum(1), (np.asarray(U) * M["V"]).sum(1)
    e = max(abs(s1[0] / s0[0] - 1), abs(s1[4] / s0[4] - 1))
    dice(e < 1e-12, f"caja cerrada con celdas de {', '.join(f'{v * 1e3:g}' for v in np.unique(M['hc']))} mm, 200 pasos: masa y energía cambian {e:.1e}")
    dif = (s0[5] - s1[5]) / GAS["so"] - (s0[6] - s1[6]) / GAS["sf"]
    dice(abs(dif) / s0[0] < 1e-12 and s1[5] < s0[5], f"se quema en proporción O/F: desajuste {abs(dif) / s0[0]:.1e}")
    W = np.zeros((8, M["N"])); W[0], W[4] = 1.5, 1e6
    r = float(jnp.max(jnp.abs(S["rhs"](S["cons"](jnp.asarray(W)), S["B"])[0][1:4])) * M["hc"].min() / 1e6)
    dice(r < 1e-12, f"presión uniforme y gas quieto: residuo {r:.1e}")


def lineal():
    """Un campo lineal se reconstruye exacto en las caras donde cambia el tamaño."""
    M = caja((8, 8, 8), 2e-3, lambda x, s: np.linalg.norm(x - 8e-3, axis=1) < 5e-3 * (1 if s > 1.5e-3 else 0.55), 2)
    S = CA.construir(M, GAS, 0.4, 1.0, 0.0, jnp.float64)
    g = np.array([30.0, -45.0, 60.0])
    W = np.tile((1.0 + M["x"] @ g)[None], (8, 1))
    s = [np.asarray(q)[0] for q in S["pendientes"](jnp.asarray(W), S["B"]["G"])]
    orilla = np.zeros(M["N"], bool)
    for D in M["dirs"]:
        orilla[np.maximum(D["L"], D["R"])[D["borde"]]] = True
    e = max(float(np.abs(s[d] - g[d] * M["hc"] / 2)[~orilla].max()) for d in range(3)) / (np.abs(g).max() * M["hc"].max())
    cambio = sum(int((M["nivel"][D["L"]] != M["nivel"][D["R"]])[(D["L"] >= 0) & (D["R"] >= 0)].sum()) for D in M["dirs"])
    dice(e < 1e-12 and cambio > 200, f"campo lineal: pendiente exacta en todas las celdas interiores ({e:.1e}), con {cambio} caras donde cambia el tamaño")


def sod():
    """Tubo de choque que cruza una zona fina en el medio: contra la solución exacta, en las tres direcciones."""
    L1 = {}
    for nom, d, parte, L in (("gruesa", 0, None, 0), ("x", 0, 1, 1), ("y", 1, 1, 1), ("z", 2, 1, 1), ("fina", 0, 2, 1)):
        n = [2, 2, 2]; n[d] = 100
        f = (lambda x, s: np.zeros(len(x), bool)) if parte is None else (lambda x, s: np.ones(len(x), bool)) if parte == 2 else (lambda x, s: (x[:, d] > 0.35) & (x[:, d] < 0.7))
        M = caja(tuple(n), 1e-2, f, max(L, 1))
        S = CA.construir(M, dict(GAS, q=0.0), 0.4, 1.0, 0.0, jnp.float64)
        xc = M["x"][:, d] - 0.5
        W = np.zeros((8, M["N"])); W[7] = 1.0
        W[0], W[4] = np.where(xc < 0, 1.0, 0.125), np.where(xc < 0, 1e5, 1e4)
        U, t = S["cons"](jnp.asarray(W)), 0.0
        while t < 6e-4:
            U, dt, _ = S["avanzar"](U, 5, S["B"]); t += float(dt)
        r = np.asarray(U[0])
        L1[nom] = float((np.abs(r - G3._sod_exacto(xc, t, 1004.5 / (1004.5 - 287.0))) * M["V"]).sum() / M["V"].sum())
    iso = max(abs(L1["y"] / L1["x"] - 1), abs(L1["z"] / L1["x"] - 1))
    dice(L1["fina"] < L1["x"] < L1["gruesa"], f"tubo de Sod, error medio en ρ: {L1['gruesa']:.4f} con todo grueso, {L1['x']:.4f} con el centro fino, {L1['fina']:.4f} con todo fino")
    dice(iso < 1e-9, f"y es igual en x, y, z ({iso:.1e})")


def onda():
    """Una onda de sonido que entra y sale de una zona fina: casi nada rebota, y el error baja con h²."""
    c = math.sqrt(1004.5 / (1004.5 - 287.0) * 1e5 / 1.2)
    err, reb = [], []
    for m in (1, 2):
        M = caja((100 * m, 1, 1), 1e-2 / m, lambda x, s: (x[:, 0] > 0.5) & (x[:, 0] < 0.75), 1)
        S = CA.construir(M, dict(GAS, q=0.0), 0.4, 1.0, 0.0, jnp.float64)
        x = M["x"][:, 0]
        a = lambda z: 1e-4 * np.exp(-((z - 0.25) / 0.05) ** 2)
        W = np.zeros((8, M["N"])); W[7] = 1.0
        W[0], W[4], W[1] = 1.2 * (1 + a(x)), 1e5 * (1 + 1.4 * a(x)), c * a(x)
        U, t = S["cons"](jnp.asarray(W)), 0.0
        while t < 0.4 / c:                                   # la onda queda a la mitad de la zona fina
            U, dt, _ = S["avanzar"](U, 5, S["B"]); t += float(dt)
        r = np.asarray(U[0]) / 1.2 - 1
        err.append(float((np.abs(r - a(x - c * t)) * M["V"]).sum() / (a(x) * M["V"]).sum()))
        reb.append(float(np.abs(r[x < 0.42]).max() / 1e-4))
    dice(reb[1] < 0.004, f"onda de sonido hacia una zona fina: rebota {100 * reb[0]:.1e} % con 5 celdas en la onda y {100 * reb[1]:.1e} % con 10")
    dice(err[0] / err[1] > 2.8, f"error {err[0]:.4f} → {err[1]:.4f} al partir h a la mitad (÷{err[0] / err[1]:.1f}; segundo orden da ÷4, y el limitador recorta la cresta)")


def entrada():
    """Una entrada con celdas de distinto tamaño mete justo ṁ, y la masa que gana el gas es la que cruza los contornos."""
    M = caja((6, 6, 10), 2e-3, lambda x, s: (x[:, 2] < 6e-3) & (x[:, 0] < 6e-3), 2,
             {(2, 0): ("in_m", dict(m="0.05", T="300", prop=0)), (2, 1): ("out", dict(p="100", T="284"))}, eje=(np.array([6e-3, 6e-3, 0.0]), np.array([0.0, 0.0, 1.0])))
    S = CA.construir(M, GAS, 0.4, 1.0, 0.0, jnp.float64)
    W = np.zeros((8, M["N"])); W[4] = 100 * PSI; W[0] = W[4] / (330.0 * 2200)
    U = S["cons"](jnp.asarray(W))
    dg = G3.construir_diag(M, S)
    md = np.asarray(dg(U, S["B"])["mdot"])
    dice(abs(md[2] / 0.05 - 1) < 1e-12, f"entrada de caudal con celdas de {len(np.unique(M['nivel']))} tamaños: {md[2]:.8f} kg/s pedidos 0.05")
    m0, ac = float((np.asarray(U[0]) * M["V"]).sum()), 0.0
    for _ in range(20):
        a = np.asarray(dg(U, S["B"])["mdot"]).sum()
        U, dt, _ = S["avanzar"](U, 1, S["B"]); ac += a * float(dt)
    d = dg(U, S["B"])
    dm = float((np.asarray(U[0]) * M["V"]).sum()) - m0
    dice(abs(dm / ac - 1) < 0.05 and abs(float(d["masa"]) - dm - m0) < 1e-12 * m0, f"la masa que gana el gas es la que cruza los contornos: {dm:.3e} kg contra {ac:.3e}")


def sigue():
    """Partir y juntar no cambia masa, momento ni energía; juntar lo partido devuelve lo que había; los bordes conservan su área."""
    M = caja((8, 6, 6), 2e-3, al_azar(3), 1, {(0, 0): ("in_m", dict(m="0.05", T="300", prop=2)), (0, 1): ("out", dict(p="60", T="284"))})
    S = CA.construir(M, GAS, 0.4, 3e-5, 0.01, jnp.float64)
    U0 = np.asarray(S["cons"](jnp.asarray(ondas(M))))
    AD = CA.Adaptador(M, None, 0.25e-3, 0.1, 0.02, 1, 10 ** 6)
    M1, U1 = M, U0
    rng = np.random.default_rng(5)
    for v in range(3):
        s = np.where(rng.random(M1["N"]) < 0.08, 1.0, 0.05)      # con 0.05 ni se parten ni se juntan
        pa, gr = AD.decidir(M1, s)
        S1 = CA.construir(M1, GAS, 0.4, 3e-5, 0.01, jnp.float64)
        pe = [np.asarray(q) for q in S1["pendientes"](jnp.asarray(U1), S1["B"]["G"])]
        M1, U1 = AD.aplicar(M1, U1, pa, gr, pe)
    suma = lambda M, U: np.array([math.fsum(u * M["V"]) for u in U])       # suma exacta: con 50 000 celdas, la normal ya se equivoca en 1e-13
    e = float((np.abs(suma(M1, U1) - suma(M, U0)) / suma(M, np.abs(U0))).max())
    dif = max(int(np.abs(M1["nivel"][D["L"]].astype(int) - M1["nivel"][D["R"]])[(D["L"] >= 0) & (D["R"] >= 0)].max()) for D in M1["dirs"])
    dice(e < 1e-15 and dif == 1, f"partir de {M['N']} a {M1['N']} celdas ({len(np.unique(M1['nivel']))} tamaños): masa, momento y energía cambian {e:.1e}; vecinas a lo más a un nivel")
    e = float(np.abs(M1["area"] - M["area"]).max() / M["area"].max())
    S1 = CA.construir(M1, GAS, 0.4, 3e-5, 0.01, jnp.float64)
    md = np.asarray(G3.construir_diag(M1, S1)(jnp.asarray(U1), S1["B"])["mdot"])
    dice(e < 1e-13 and abs(md[2] / 0.05 - 1) < 1e-12, f"cada contorno conserva su área ({e:.1e}) y la entrada sigue metiendo {md[2]:.8f} kg/s")
    while M1["N"] > M["N"]:
        n = M1["N"]
        M1, U1 = AD.aplicar(M1, U1, *AD.decidir(M1, np.zeros(n)))
        if M1["N"] == n:
            break
    e = float(np.abs(U1 - U0).max() / np.abs(U0).max()) if M1["N"] == M["N"] and np.array_equal(M1["ijk"], M["ijk"]) else np.inf
    dice(e < 1e-14, f"al juntar todo vuelve la malla de antes con el mismo estado ({e:.1e})")


def choque():
    """El tubo de Sod con la malla siguiendo al choque: el error de la malla fina con menos celdas, sin volver a compilar."""
    ga = 1004.5 / (1004.5 - 287.0)

    def corre(ini, din):
        M = caja((100, 2, 2), 1e-2, (lambda x, s: np.ones(len(x), bool)) if ini else (lambda x, s: np.zeros(len(x), bool)), 1)
        AD = CA.Adaptador(M, None, 5e-3, 0.02, 0.005, 2, 10 ** 6)
        tam = CA.reservar(M, 4.0, 512) if din else None
        S = CA.construir(M, dict(GAS, q=0.0), 0.4, 1.0, 0.0, jnp.float64, tam=tam)
        xc = M["x"][:, 0] - 0.5
        W = np.zeros((8, M["N"])); W[7] = 1.0
        W[0], W[4] = np.where(xc < 0, 1.0, 0.125), np.where(xc < 0, 1e5, 1e4)
        U, t, nmax, m0 = np.asarray(S["cons"](jnp.asarray(W))), 0.0, M["N"], None
        U = jnp.asarray(CA.rellenar(U, tam["N"])) if din else jnp.asarray(U)
        while t < 6e-4:
            if din:
                M, V, *_ = AD(S, M, U)
                assert CA.cabe(M, tam)
                S["B"] = dict(zip(("G", "b"), CA.arreglos(M, jnp.float64, tam)))
                U, nmax = jnp.asarray(CA.rellenar(V, tam["N"])), max(nmax, M["N"])
            m0 = m0 or float((np.asarray(U[0])[:M["N"]] * M["V"]).sum())
            U, dt, _ = S["avanzar"](U, 5, S["B"]); t += float(dt)
        r = np.asarray(U[0])[:M["N"]]
        e = float((np.abs(r - G3._sod_exacto(M["x"][:, 0] - 0.5, t, ga)) * M["V"]).sum() / M["V"].sum())
        return e, nmax, abs((r * M["V"]).sum() / m0 - 1), S["avanzar"]._cache_size()
    g, f, d = corre(False, False), corre(True, False), corre(False, True)
    dice(d[0] < 1.15 * f[0] and d[1] < 0.75 * f[1], f"tubo de Sod: error {g[0]:.4f} con todo grueso, {f[0]:.4f} con todo fino ({f[1]} celdas) y {d[0]:.4f} siguiendo al choque (a lo más {d[1]})")
    dice(d[2] < 1e-12 and d[3] == 1, f"la masa cambia {d[2]:.1e} y se compiló {d[3]} vez")


def giro():
    """Gas girando en un tubo de pared lisa: nada le quita el giro. Sin celdas cortadas la escalera lo frena."""
    R, V0, T, Rg = 5e-3, 250.0, 300.0, 287.0
    casos = [("escalera", dict(nd=8, cortar=False)), ("8", dict(nd=8, largo=6)), ("16", dict(nd=16, largo=4)), ("dos tamaños", dict(nd=8, L=1, parte="fuera")), ("inclinado", dict(nd=8, inclinado=0.5, largo=6))]
    q, area = {}, []
    for nom, kw in casos:
        if kw.get("parte"):
            kw["nd"], kw["L"] = 16, 1
            kw["parte"] = lambda x, s: np.hypot(x[:, 1] - x[:, 1].mean(), x[:, 2] - x[:, 2].mean()) > 0.55 * R
        M, (o, a) = tubo_cortado(**kw)
        S = CA.construir(M, GAS, 0.4, 1.0, 0.0, jnp.float64)
        x = M["x"] - o; x = x - (x @ a)[:, None] * a
        r = np.linalg.norm(x, axis=1)
        W = np.zeros((8, M["N"])); W[7] = 1.0
        W[4] = 60 * PSI * np.exp((V0 / R) ** 2 * r ** 2 / 2 / (Rg * T)); W[0] = W[4] / (Rg * T)
        W[1:4] = (np.cross(a, x) * V0 / R).T
        U = jnp.asarray(CA.fundir(M, S["cons"](jnp.asarray(W))))
        H = lambda U: float(((np.cross(x, np.asarray(U[1:4]).T) @ a) * M["V"]).sum())
        s = lambda U: (np.asarray(U) * M["V"]).sum(1)
        H0, s0, t, tf = H(U), s(U), 0.0, 2 * math.pi * R / V0
        while t < tf:
            U, dt, _ = S["avanzar"](U, 20, S["B"]); t += float(dt)
        q[nom] = H(U) / H0
        if nom != "escalera":
            Wq = np.zeros((8, M["N"])); Wq[0], Wq[4], Wq[7] = 1.2, 1e6, 1.0
            k = S["rhs"](S["cons"](jnp.asarray(Wq)), S["B"])[0]
            largo = kw.get("largo", 3) * 2 * R / kw["nd"] * 2 ** kw.get("L", 0)
            area.append((max(abs(s(U)[i] / s0[i] - 1) for i in (0, 4)), float(jnp.abs(k[1:4]).max()) * M["hc"].min() / 1e6, abs(M["V"].sum() / (math.pi * R * R * largo) - 1),
                         abs(M["area"][1] / (2 * math.pi * R * (largo + R)) - 1)))
    e = np.max(area, 0)
    dice(q["8"] > 0.5 and q["16"] > 0.78 and q["8"] > 5 * q["escalera"],
         f"giro que queda tras una vuelta en un tubo liso: {100 * q['8']:.0f} % con 8 celdas de diámetro y {100 * q['16']:.0f} % con 16 (en escalera, {100 * q['escalera']:.0f} %)")
    dice(q["dos tamaños"] > 0.55 and q["inclinado"] > 0.5, f"con celdas de dos tamaños, {100 * q['dos tamaños']:.0f} %; con el tubo inclinado 29°, {100 * q['inclinado']:.0f} %")
    dice(e[0] < 1e-12 and e[1] < 1e-12, f"la masa y la energía cambian {e[0]:.1e}; gas quieto a presión uniforme: residuo {e[1]:.1e}")
    dice(e[2] < 0.03, f"volumen contra el exacto, con los filos de las tapas incluidos: {100 * e[2]:.1f} %")


def cortada_sigue():
    """Con celdas cortadas, partir y juntar durante la corrida tampoco cambia nada, y las de la pared no se tocan."""
    M, (o, a) = tubo_cortado(16, largo=8)
    S = CA.construir(M, GAS, 0.4, 3e-5, 0.0, jnp.float64)
    U0 = CA.fundir(M, S["cons"](jnp.asarray(ondas(M))))
    AD = CA.Adaptador(M, None, float(M["hc"].min()) / 4, 0.1, 0.02, 1, 10 ** 6)
    M1, U1, rng = M, U0, np.random.default_rng(5)
    for v in range(2):
        S1 = CA.construir(M1, GAS, 0.4, 3e-5, 0.0, jnp.float64)
        pa, gr = AD.decidir(M1, np.where(rng.random(M1["N"]) < 0.05, 1.0, 0.05))
        M1, U1 = AD.aplicar(M1, U1, pa, gr, [np.asarray(q) for q in S1["pendientes"](jnp.asarray(U1), S1["B"]["G"])])
    suma = lambda M, U: np.array([math.fsum(u * M["V"]) for u in np.asarray(U)])
    e = float((np.abs(suma(M1, U1) - suma(M, U0)) / suma(M, np.abs(U0))).max())
    c = abs(M1["V"].sum() / M["V"].sum() - 1) + abs(M1["corte"]["Am"].sum() / M["corte"]["Am"].sum() - 1)
    S1 = CA.construir(M1, GAS, 0.4, 3e-5, 0.0, jnp.float64)
    U2, _, _ = S1["avanzar"](jnp.asarray(U1), 40, S1["B"])
    m = abs(suma(M1, U2)[0] / suma(M1, U1)[0] - 1)
    dice(M1["N"] > 1.2 * M["N"] and e < 1e-15 and c < 1e-12 and m < 1e-13,
         f"celdas cortadas, de {M['N']} a {M1['N']} sin tocar la pared: el estado cambia {e:.1e}, el volumen y la pared {c:.1e}, y 40 pasos después la masa {m:.1e}")


PUERTAS = dict(giro=giro, cortada_sigue=cortada_sigue, sigue=sigue, choque=choque, igual=igual, cerrada=cerrada, lineal=lineal, sod=sod, onda=onda, entrada=entrada)


def main(quiero=None):
    for k in quiero or PUERTAS:
        PUERTAS[k]()
    print("todas las puertas pasan" if not malas else f"{malas} puerta(s) fallan", flush=True)
    return malas


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
