"""El mismo paso de tiempo de cfd_general.py y cfd_general_3d.py, compilado para el procesador (numba). Sin GPU es de 10 a 20 veces más rápido.

JAX calcula la malla entera operación por operación: cada resultado intermedio se escribe en la memoria y se vuelve a leer, y en un procesador
eso cuesta más que las cuentas. Aquí cada cara se resuelve de una vez, con sus números en los registros. Las celdas se reordenan en ladrillos de
16×16×16 (64×64 en 2D) que caben en la caché de un núcleo; cada núcleo toma un ladrillo, resuelve todas sus caras y solo escribe en sus propias
celdas. Las caras entre dos ladrillos se calculan dos veces: un 6 % más de cuentas a cambio de que nadie espere a nadie.

La física es la de JAX, término por término, y cfd_general.py / cfd_general_3d.py --pruebas comprueban que las dos dan lo mismo. Si se cambia una,
hay que cambiar la otra. Lo que no está aquí (las gotas, la malla adaptativa, la GPU) lo sigue haciendo JAX.
"""
import os

import numpy as np

try:
    import numba as nb
except ImportError:                                            # es opcional: sin numba, todo lo hace JAX
    nb = None

if nb is not None:
    _f = dict(error_model="numpy", fastmath={"contract", "nsz"}, cache=True)
    rapido = nb.njit(forceinline=True, **_f)
    compila = nb.njit(**_f)
    paralelo = nb.njit(parallel=True, **_f)
else:
    rapido = compila = paralelo = lambda f: f


# --------------------------------------------------------------------------------------------- la física (ver cfd_general_3d.fisica)
@rapido
def _mezcla(Yo, Yf, Ya, G):
    Yp = 1 - Yo - Yf - Ya
    return Yo * G[0] + Yf * G[1] + Ya * G[2] + Yp * G[3], Yo * G[4] + Yf * G[5] + Ya * G[6] + Yp * G[7]


@rapido
def _hllc(l0, l1, l2, l3, l4, l5, l6, l7, r0, r1, r2, r3, r4, r5, r6, r7, G):
    """Estados a cada lado: ρ, velocidad normal, dos tangenciales, p, Y_ox, Y_comb, Y_aire. Flujo de masa, cantidad de movimiento, energía y especies."""
    q = G[8]
    cp, R = _mezcla(l5, l6, l7, G)
    cv = cp - R
    cL = np.sqrt(cp * l4 / (cv * l0))
    EL = l4 * cv / R + l0 * ((l5 + l6) * q + 0.5 * (l1 * l1 + l2 * l2 + l3 * l3))
    cp, R = _mezcla(r5, r6, r7, G)
    cv = cp - R
    cR = np.sqrt(cp * r4 / (cv * r0))
    ER = r4 * cv / R + r0 * ((r5 + r6) * q + 0.5 * (r1 * r1 + r2 * r2 + r3 * r3))
    a, b, c, d = l1 - cL, r1 - cR, l1 + cL, r1 + cR
    SL, SR = a if a < b else b, c if c > d else d
    a, b = l0 * (SL - l1), r0 * (SR - r1)
    Ss = (r4 - l4 + l1 * a - r1 * b) / (a - b)
    z = Ss >= 0                                                # de qué lado viene el gas. Todo son selecciones, sin ramas: se hace de cuatro en cuatro
    r, un, p = l0 if z else r0, l1 if z else r1, l4 if z else r4
    S, En, va = SL if z else SR, EL if z else ER, -SL if z else SR
    d = r * (S - un)
    fac = d / (S - Ss)
    Eest = fac * (En / r + (Ss - un) * (Ss + p / d))
    m = r * un
    S = S if va > 0 else 0.0                                   # supersónico: nada vuelve, y queda el flujo del lado de donde viene
    Fn, FE = m * un + p + S * (fac * Ss - m), (En + p) * un + S * (Eest - En)
    m = m + S * (fac - r)
    return m, Fn, m * (l2 if z else r2), m * (l3 if z else r3), FE, m * (l5 if z else r5), m * (l6 if z else r6), m * (l7 if z else r7)


@rapido
def _borde(w0, w1, w2, w3, w4, w5, w6, w7, tipo, C, b, kap, G):
    """Flujo en una cara de contorno. b: lado, P1, P2, Yo, Yf, peso, dirección (3), fracción abierta."""
    lado, P1, P2, Yo, Yf, peso, d0, d1, d2, abierta = b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]
    q, un = G[8], -lado * w1
    g0, g1, g2, g3, g4, g5, g6, g7 = w0, -w1, w2, w3, w4, w5, w6, w7          # pared: el mismo gas con la velocidad normal al revés
    if tipo == 3:                                                          # presión total
        cp, R = _mezcla(Yo, Yf, 0.0, G)
        g = cp / (cp - R)
        p0 = max(P1, 1e3)
        pe = min(max(w4, p0 * (2 / (g + 1)) ** (g / (g - 1))), p0 * (1 - 1e-6))
        M2 = 2 / (g - 1) * ((p0 / pe) ** ((g - 1) / g) - 1)
        Te = P2 / (1 + 0.5 * (g - 1) * M2)
        V = np.sqrt(M2 * g * R * Te)
        g0, g1, g2, g3, g4, g5, g6, g7 = pe / (R * max(Te, 1.0)), V * d0, V * d1, V * d2, pe, Yo, Yf, 0.0
    elif tipo == 4:                                                        # borde abierto
        pa = max(P1, 1e2)
        pn = w4 - kap * (w4 - pa)
        if un >= 0:
            cp, R = _mezcla(w5, w6, w7, G)
            g1, g4 = w1, w4
            if un < np.sqrt(cp / (cp - R) * w4 / w0) and C != 2:
                g4 = pn if C == 1 else pa
        elif C == 1:
            g0, g1, g4, g5, g6, g7 = pn / (G[6] * max(P2, 1.0)), w1, pn, 0.0, 0.0, 1.0
        else:
            g = G[2] / (G[2] - G[6])
            pi = min(w4, pa)
            M2 = 2 / (g - 1) * ((pa / pi) ** ((g - 1) / g) - 1)
            Ta = max(P2, 1.0) / (1 + 0.5 * (g - 1) * M2)
            g0, g1, g2, g3, g4, g5, g6, g7 = pi / (G[6] * Ta), lado * np.sqrt(M2 * g * G[6] * Ta), 0.0, 0.0, pi, 0.0, 0.0, 1.0
    if tipo == 2:                                                          # caudal impuesto
        cp, R = _mezcla(Yo, Yf, 0.0, G)
        rm = w4 / (R * max(P2, 1.0))
        V0, V1, V2, m = P1 / rm * d0, P1 / rm * d1, P1 / rm * d2, P1 * peso * lado
        F = (m, m * V0 + w4, m * V1, m * V2, m * (w4 / rm * cp / R + (Yo + Yf) * q + 0.5 * (V0 * V0 + V1 * V1 + V2 * V2)), m * Yo, m * Yf, 0.0)
    elif lado > 0:
        F = _hllc(g0, g1, g2, g3, g4, g5, g6, g7, w0, w1, w2, w3, w4, w5, w6, w7, G)
    else:
        F = _hllc(w0, w1, w2, w3, w4, w5, w6, w7, g0, g1, g2, g3, g4, g5, g6, g7, G)
    if abierta < 1:                                                        # el resto de la cara es pared
        if lado > 0:
            P = _hllc(w0, -w1, w2, w3, w4, w5, w6, w7, w0, w1, w2, w3, w4, w5, w6, w7, G)
        else:
            P = _hllc(w0, w1, w2, w3, w4, w5, w6, w7, w0, -w1, w2, w3, w4, w5, w6, w7, G)
        a, c = abierta, 1 - abierta
        F = (a * F[0] + c * P[0], a * F[1] + c * P[1], a * F[2] + c * P[2], a * F[3] + c * P[3], a * F[4] + c * P[4], a * F[5] + c * P[5],
             a * F[6] + c * P[6], a * F[7] + c * P[7])
    return F


@rapido
def _pared(W, c, m, x, G):
    """Roce y calor de una cara de pared (ver cfd_general.fuente_pared). x: normal (3), área, diámetro, T_pared, lleva calor, lleva roce."""
    r, p = W[m, 0], W[m, 4]
    cp, R = _mezcla(W[m, 5], W[m, 6], W[m, 7], G)
    g, T = cp / (cp - R), p / (r * R)
    vn = W[m, 1] * x[0] + W[m, 2] * x[1] + W[m, 3] * x[2]
    v0, v1, v2 = W[m, 1] - vn * x[0], W[m, 2] - vn * x[1], W[m, 3] - vn * x[2]
    V2 = v0 * v0 + v1 * v1 + v2 * v2
    si = min(max((W[c, 1] * v0 + W[c, 2] * v1 + W[c, 3] * v2) / max(0.2 * V2, 1e-6), 0.0), 1.0)
    Pr = 4 * g / (9 * g - 5)
    T0, Taw = T + V2 / (2 * cp), T + Pr ** (1 / 3) * V2 / (2 * cp)
    tw = x[5] if x[6] > 0 else Taw
    mu = 46.6e-10 * 17.857967 * np.sqrt(8314.462618 / R) * (1.8 * T0) ** 0.6
    F = 1 + 0.5 * V2 / (g * R * T) * (g - 1)
    sig = (0.5 * tw / T0 * F + 0.5) ** -0.68 * F ** -0.12
    h = 0.026 / x[4] ** 0.2 * mu ** 0.2 * cp / Pr ** 0.6 * (r * np.sqrt(V2 + 1e-12)) ** 0.8 * sig
    f = -h * Pr ** (2 / 3) / cp * si * x[3] if x[7] > 0 else 0.0
    return f * v0, f * v1, f * v2, -h * (Taw - tw) * x[3] if x[6] > 0 else 0.0


# --------------------------------------------------------------------------------------------- las caras, por lotes
# Un lote son 256 caras, copiadas a un solo vector Q con cada variable en su fila: así el compilador ve filas que no se pisan y hace cuatro caras a
# la vez. Q[256·(8·s + v) + j] es la variable v de la cara j, y s dice cuál: 0 la celda de la izquierda (L), 1 la de la derecha (R), 2 la de atrás
# de L, 3 la de adelante de R, 4 la de adelante de L, 5 la de atrás de R (estas dos solo en la cuña), 6 y 7 los estados a cada lado de la cara, 8 el flujo.
# La fila 72 y la 73 son las temperaturas; la 74, D_t/distancia; la 75, el área.
LOTE = 256
FILAS = 76


@rapido
def _pon(Q, W, i, c, n, t1, t2):
    Q[i] = W[c, 0]; Q[i + 256] = W[c, n]; Q[i + 512] = W[c, t1]; Q[i + 768] = W[c, t2]
    Q[i + 1024] = W[c, 4]; Q[i + 1280] = W[c, 5]; Q[i + 1536] = W[c, 6]; Q[i + 1792] = W[c, 7]


@rapido
def _pon_media(Q, W, i, c, e, n, t1, t2):
    """La media de dos celdas: donde la cuña parte en dos la vuelta, una celda tiene dos vecinas."""
    Q[i] = 0.5 * (W[c, 0] + W[e, 0]); Q[i + 256] = 0.5 * (W[c, n] + W[e, n]); Q[i + 512] = 0.5 * (W[c, t1] + W[e, t1])
    Q[i + 768] = 0.5 * (W[c, t2] + W[e, t2]); Q[i + 1024] = 0.5 * (W[c, 4] + W[e, 4]); Q[i + 1280] = 0.5 * (W[c, 5] + W[e, 5])
    Q[i + 1536] = 0.5 * (W[c, 6] + W[e, 6]); Q[i + 1792] = 0.5 * (W[c, 7] + W[e, 7])


@compila
def _juntar(Q, W, Tc, I, X, f0, m, d, geo, Dt, h):
    n, t1, t2 = 1 + d, 1 + (d + 1) % 3, 1 + (d + 2) % 3
    for e in range(4):
        z = e * 2048
        for j in range(m):
            _pon(Q, W, z + j, np.uint32(I[f0 + j, e]), n, t1, t2)
    for j in range(m):
        Q[18432 + j], Q[18688 + j] = Tc[np.uint32(I[f0 + j, 0])], Tc[np.uint32(I[f0 + j, 1])]
    if geo == 0:
        for j in range(m):
            Q[18944 + j] = Dt / h
        return
    if geo == 2:
        for j in range(m):
            _pon_media(Q, W, 6144 + j, np.uint32(I[f0 + j, 3]), np.uint32(I[f0 + j, 4]), n, t1, t2)
            _pon_media(Q, W, 8192 + j, np.uint32(I[f0 + j, 5]), np.uint32(I[f0 + j, 6]), n, t1, t2)
            _pon(Q, W, 10240 + j, np.uint32(I[f0 + j, 7]), n, t1, t2)
    for j in range(m):
        Q[18944 + j], Q[19200 + j] = Dt / X[f0 + j, 1], X[f0 + j, 0]
        if d == 1:                                             # al otro lado del eje, la velocidad radial y el giro apuntan al revés
            Q[4352 + j] *= X[f0 + j, 2]; Q[4608 + j] *= X[f0 + j, 2]
            Q[10496 + j] *= X[f0 + j, 3]; Q[10752 + j] *= X[f0 + j, 3]


@compila
def _reconstruir(Q, m, geo):
    """El valor a cada lado de la cara: la celda más media pendiente (minmod: la menor de las dos diferencias, o cero si no tienen el mismo signo)."""
    if geo == 2:
        for k in range(0, 2048, 256):
            for j in range(m):
                i = k + j
                a, b = Q[i], Q[2048 + i]
                s, e, g, t = a - Q[4096 + i], Q[8192 + i] - a, b - Q[10240 + i], Q[6144 + i] - b
                x, y = s if abs(s) < abs(e) else e, g if abs(g) < abs(t) else t
                Q[12288 + i], Q[14336 + i] = a + (0.5 * x if s * e > 0 else 0.0), b - (0.5 * y if g * t > 0 else 0.0)
        return
    for k in range(0, 2048, 256):
        for j in range(m):
            i = k + j
            a, b = Q[i], Q[2048 + i]
            e, s, t = b - a, a - Q[4096 + i], Q[6144 + i] - b
            x, y = s if abs(s) < abs(e) else e, e if abs(e) < abs(t) else t
            Q[12288 + i], Q[14336 + i] = a + (0.5 * x if s * e > 0 else 0.0), b - (0.5 * y if e * t > 0 else 0.0)


@compila
def _flujos(Q, m, G):
    """HLLC más la mezcla turbulenta (Fick con Le = 1: cada especie lleva su entalpía)."""
    q = G[8]
    for j in range(m):
        F = _hllc(Q[12288 + j], Q[12544 + j], Q[12800 + j], Q[13056 + j], Q[13312 + j], Q[13568 + j], Q[13824 + j], Q[14080 + j],
                  Q[14336 + j], Q[14592 + j], Q[14848 + j], Q[15104 + j], Q[15360 + j], Q[15616 + j], Q[15872 + j], Q[16128 + j], G)
        o0, f0, a0, o1, f1, a1, tL, tR = Q[1280 + j], Q[1536 + j], Q[1792 + j], Q[3328 + j], Q[3584 + j], Q[3840 + j], Q[18432 + j], Q[18688 + j]
        kf = 0.5 * (Q[j] + Q[2048 + j]) * Q[18944 + j]
        J0, J1, J2, J3 = kf * (tL - tR), kf * (o0 - o1), kf * (f0 - f1), kf * (a0 - a1)
        cp, _ = _mezcla(0.5 * (o0 + o1), 0.5 * (f0 + f1), 0.5 * (a0 + a1), G)
        Q[16384 + j], Q[16640 + j], Q[16896 + j], Q[17152 + j] = F[0], F[1], F[2], F[3]
        Q[17408 + j] = F[4] + (J1 * G[0] + J2 * G[1] + J3 * G[2] - (J1 + J2 + J3) * G[3]) * 0.5 * (tL + tR) + (J1 + J2) * q + cp * J0
        Q[17664 + j], Q[17920 + j], Q[18176 + j] = F[5] + J1, F[6] + J2, F[7] + J3


@compila
def _repartir(Q, k, I, f0, m, d, geo, c0, c1):
    """Lo que sale de L entra en R. Solo se escribe en las celdas del ladrillo: la otra copia de la cara se encarga de las demás."""
    n, t1, t2, N = 1 + d, 1 + (d + 1) % 3, 1 + (d + 2) % 3, c1 - c0
    if geo:
        for i in range(16384, 18432, 256):
            for j in range(m):
                Q[i + j] *= Q[19200 + j]
    for j in range(m):
        i = 16384 + j
        F0, F1, F2, F3, F4, F5, F6, F7 = Q[i], Q[i + 256], Q[i + 512], Q[i + 768], Q[i + 1024], Q[i + 1280], Q[i + 1536], Q[i + 1792]
        L, R = I[f0 + j, 0] - c0, I[f0 + j, 1] - c0
        if 0 <= L < N:
            k[L, 0] -= F0; k[L, n] -= F1; k[L, t1] -= F2; k[L, t2] -= F3; k[L, 4] -= F4; k[L, 5] -= F5; k[L, 6] -= F6; k[L, 7] -= F7
        if 0 <= R < N:
            k[R, 0] += F0; k[R, n] += F1; k[R, t1] += F2; k[R, t2] += F3; k[R, 4] += F4; k[R, 5] += F5; k[R, 6] += F6; k[R, 7] += F7


# --------------------------------------------------------------------------------------------- el paso
@paralelo
def _primitivas(U, W, Tc, cel, G, ih, i3):
    """U → W y temperatura. Devuelve el máximo de Σ(|v|+c)/h, que fija el paso de tiempo; NaN si algo dejó de ser un número, para que la corrida pare."""
    nb_ = len(cel) - 1
    lam = np.zeros(nb_)
    for b in nb.prange(nb_):
        mx, mal = 0.0, 0.0
        for c in range(cel[b], cel[b + 1]):
            rho = max(U[c, 0], 1e-6)
            ir = 1 / rho
            u, v, w = U[c, 1] * ir, U[c, 2] * ir, U[c, 3] * ir
            Yo = min(max(U[c, 5] * ir, 0.0), 1.0)
            Yf = min(max(U[c, 6] * ir, 0.0), 1.0 - Yo)
            Ya = min(max(U[c, 7] * ir, 0.0), 1.0 - Yo - Yf)
            cp, R = _mezcla(Yo, Yf, Ya, G)
            icv = 1 / (cp - R)
            p = max(R * icv * (U[c, 4] - rho * (0.5 * (u * u + v * v + w * w) + (Yo + Yf) * G[8])), 1e2)
            W[c, 0], W[c, 1], W[c, 2], W[c, 3], W[c, 4], W[c, 5], W[c, 6], W[c, 7] = rho, u, v, w, p, Yo, Yf, Ya
            a = np.sqrt(cp * icv * p * ir)
            Tc[c] = p * ir / R
            mal += 0 * (U[c, 0] + U[c, 1] + U[c, 2] + U[c, 3] + U[c, 4] + U[c, 5] + U[c, 6] + U[c, 7])      # 0·∞ y 0·NaN son NaN
            mx = max(mx, (abs(u) + abs(v) + 2 * a) * ih + (abs(w) + a) * (i3[c] if len(i3) > 1 else i3[0]))
        lam[b] = mx + mal
    return lam.sum() * 0 + lam.max()


@paralelo
def _medio_paso(etapa, U, U1, W, Tc, dt, cel, G, tq, Dt, h, kap, sI, I, X, sB, Bc, Bt, Bx, sP, Pc, Px, geo, iv, ivp, ir):
    """Etapa 0: U1 = U + dt·k. Etapa 1: U = ½(U + U1 + dt·k), con k = (lo que entra − lo que sale)/volumen + fuentes."""
    so, sf, tau = tq[0], tq[1], tq[2]
    for b in nb.prange(len(cel) - 1):
        c0, c1 = cel[b], cel[b + 1]
        k, Q = np.zeros((c1 - c0, 8)), np.empty(FILAS * LOTE)
        for d in range(3):
            n, t1, t2 = 1 + d, 1 + (d + 1) % 3, 1 + (d + 2) % 3
            for f in range(sI[b, d], sI[b, d + 1], LOTE):                  # caras con gas a los dos lados
                m = min(LOTE, sI[b, d + 1] - f)
                _juntar(Q, W, Tc, I, X, f, m, d, geo, Dt, h)
                _reconstruir(Q, m, geo)
                _flujos(Q, m, G)
                _repartir(Q, k, I, f, m, d, geo, c0, c1)
            for f in range(sB[b, d], sB[b, d + 1]):                        # caras de contorno
                c = Bc[f]
                B = Bx[f]
                F = _borde(W[c, 0], W[c, n], W[c, t1], W[c, t2], W[c, 4], W[c, 5], W[c, 6], W[c, 7], Bt[f, 0], Bt[f, 1], B, kap, G)
                s, i = B[0] * B[10], c - c0                                # lado > 0: el gas está a la derecha de la cara, y el flujo le entra
                k[i, 0] += s * F[0]; k[i, n] += s * F[1]; k[i, t1] += s * F[2]; k[i, t2] += s * F[3]
                k[i, 4] += s * F[4]; k[i, 5] += s * F[5]; k[i, 6] += s * F[6]; k[i, 7] += s * F[7]
        for i in range(c1 - c0):
            c = i + c0
            z = iv[c] if len(iv) > 1 else iv[0]
            for j in range(8):
                k[i, j] *= z
            om = W[c, 0] * min(W[c, 5] / so, W[c, 6] / sf) / tau
            k[i, 5] -= so * om
            k[i, 6] -= sf * om
            if len(ir) > 1:                                                # coordenadas cilíndricas: centrífuga y Coriolis
                k[i, 2] += (W[c, 4] + W[c, 0] * W[c, 3] * W[c, 3]) * ir[c]
                k[i, 3] -= W[c, 0] * W[c, 2] * W[c, 3] * ir[c]
        for f in range(sP[b], sP[b + 1]):
            c = Pc[f, 0]
            z = ivp[c] if len(ivp) > 1 else ivp[0]
            f0, f1, f2, qw = _pared(W, c, Pc[f, 1], Px[f], G)
            i = c - c0
            k[i, 1] += f0 * z; k[i, 2] += f1 * z; k[i, 3] += f2 * z; k[i, 4] += qw * z
        if etapa == 0:
            for i in range(c1 - c0):
                for j in range(8):
                    U1[c0 + i, j] = U[c0 + i, j] + dt * k[i, j]
        else:
            for i in range(c1 - c0):
                for j in range(8):
                    U[c0 + i, j] = 0.5 * (U[c0 + i, j] + U1[c0 + i, j] + dt * k[i, j])


@paralelo
def _entrar(U, S, orden):
    for i in nb.prange(len(orden)):
        for v in range(8):
            S[i, v] = U[v, orden[i]]


@paralelo
def _salir(S, U, orden):
    for i in nb.prange(len(orden)):
        for v in range(8):
            U[v, orden[i]] = S[i, v]


# --------------------------------------------------------------------------------------------- de la malla a los ladrillos
class Paso:
    """El paso de tiempo de una malla. Las direcciones, como en cfd_general_3d (M["dirs"]); C: áreas, volúmenes y lo que cambia de un caso a otro.
    avanzar(U, n) → (U, tiempo, último Δt), con U en el orden de siempre: (8, N)."""

    def __init__(s, dirs, ijk, C, gas, pared=None):
        N, D3 = len(ijk), ijk.shape[1] == 3
        lado = int(np.clip(round((N / 48) ** (1 / ijk.shape[1])), 8 if D3 else 12, 16 if D3 else 64))      # una malla chica, en ladrillos chicos: que haya para todos los núcleos
        lad = ijk // lado
        s.orden = np.lexsort((*ijk.T[::-1], *lad.T[::-1]))                     # por ladrillo, y dentro de él como siempre
        nuevo = np.empty(N, np.int64)
        nuevo[s.orden] = np.arange(N)
        lo = lad[s.orden]
        cambia = np.flatnonzero((np.diff(lo, axis=0) != 0).any(1)) + 1
        s.cel = np.concatenate([[0], cambia, [N]]).astype(np.int64)
        # los ladrillos del borde salen chicos: se juntan con el siguiente hasta tener un tamaño razonable
        junta, tope = [0], lado ** 3 if D3 else lado ** 2
        for a, b in zip(s.cel[1:-1], s.cel[2:]):
            if b - junta[-1] > tope:
                junta.append(int(a))
        s.cel = np.array([*junta, N], np.int64)
        nb_ = len(s.cel) - 1
        duenio = np.repeat(np.arange(nb_), np.diff(s.cel))
        s.geo = C.get("geo", 0)                                                # 0: cubos iguales · 1: con áreas y volúmenes (2D) · 2: la cuña
        I, X, Bc, Bt, Bx = [], [], [], [], []
        dI, dB = [], []                                                        # (ladrillo, dirección) de cada cara
        for d, D in enumerate(dirs):
            L, R = np.asarray(D["L"]), np.asarray(D["R"])
            q = np.flatnonzero((L >= 0) & (R >= 0))
            l, r = L[q], R[q]
            propia = np.arange(N)
            ok = (D["vlo"] >= 0) & (D["vhi"] >= 0)
            if "vhi2" in D:
                ok &= D["vhi2"] >= 0
            vlo, vhi = np.where(ok, D["vlo"], propia), np.where(ok, D["vhi"], propia)
            if s.geo:
                vh2 = np.where(ok, D["vhi2"], propia) if s.geo == 2 else vhi
                esp = np.asarray(D["espejo"], float) if "espejo" in D else np.ones(N)
                col = np.stack([l, r, vlo[l], vhi[r], vh2[r], vhi[l], vh2[l], vlo[r]], 1)[:, :8 if s.geo == 2 else 4]
                x = np.stack([D["A"][q], D["dist"][q] if "dist" in D else np.full(len(q), C["h"]), esp[l], esp[r]], 1)
            else:
                col, x = np.stack([l, r, vlo[l], vhi[r]], 1), np.zeros((len(q), 0))
            col = nuevo[col]
            bl, br = duenio[col[:, 0]], duenio[col[:, 1]]
            dos = np.flatnonzero(bl != br)                                     # entre dos ladrillos: una copia para cada uno
            b = np.concatenate([bl, br[dos]])
            col, x = np.concatenate([col, col[dos]]), np.concatenate([x, x[dos]])
            o = np.lexsort((col[:, 0], b))
            I.append(col[o]); X.append(x[o]); dI.append(b[o] * 3 + d)
            i = np.asarray(D["borde"])
            c = nuevo[np.where(L[i] < 0, R[i], L[i])]
            A = D["A"][i] if s.geo else np.ones(len(i))
            v = np.roll(D["dirv"], -d, axis=1)
            Y = np.stack([D["lado"], D["P1"], D["P2"], D["Yo"], D["Yf"], D["peso"], v[:, 0], v[:, 1], v[:, 2], D.get("abierta", np.ones(len(i))), A], 1)
            o = np.argsort(c, kind="stable")
            Bc.append(c[o]); Bt.append(np.stack([D["tipo"], D["C"]], 1)[o]); Bx.append(Y[o]); dB.append(duenio[c[o]] * 3 + d)
        junto = lambda A, k: np.concatenate(A)[np.argsort(np.concatenate(k), kind="stable")]
        # las caras del ladrillo b en la dirección d están entre s[b, d] y s[b, d+1]
        def cortes(k):
            n = np.concatenate([[0], np.cumsum(np.bincount(np.concatenate(k), minlength=3 * nb_))])
            return n[np.arange(nb_)[:, None] * 3 + np.arange(4)].astype(np.int64)
        s.I, s.X, s.sI = junto(I, dI).astype(np.int32), junto(X, dI).astype(float), cortes(dI)
        s.Bc, s.Bt, s.Bx, s.sB = junto(Bc, dB).astype(np.int32), junto(Bt, dB).astype(np.int32), junto(Bx, dB).astype(float), cortes(dB)
        if pared is not None:
            c = nuevo[np.asarray(pared["c"])]
            o = np.argsort(c, kind="stable")
            s.Pc = np.stack([c, nuevo[np.asarray(pared["m"])]], 1)[o].astype(np.int32)
            s.Px = np.column_stack([pared["n"], *(np.broadcast_to(np.asarray(pared[k], float), len(c)) for k in ("A", "D", "Tw", "q", "roz"))])[o]
            s.sP = np.concatenate([[0], np.cumsum(np.bincount(duenio[c], minlength=nb_))]).astype(np.int64)
        else:
            s.Pc, s.Px, s.sP = np.zeros((0, 2), np.int32), np.zeros((0, 8)), np.zeros(nb_ + 1, np.int64)
        por = lambda a: np.asarray(a, float)[s.orden] if np.ndim(a) else np.array([float(a)])
        s.iv, s.ivp, s.i3, s.ir = por(C["iv"]), por(C["ivp"]), por(C["i3"]), por(C.get("ir", 0.0))
        s.G = tuple(float(v) for v in (*gas["cp"], *gas["R"], gas["q"]))
        s.tq = (float(gas["so"]), float(gas["sf"]), float(C["tau"]))
        s.C, s.N = C, N
        s.U, s.conserva = None, False                                          # si se quedan en memoria los arreglos de trabajo entre una tanda y otra

    def _medio(s, etapa, dt):
        C = s.C
        _medio_paso(etapa, s.U, s.U1, s.W, s.T, dt, s.cel, s.G, s.tq, float(C["Dt"]), float(C["h"]), float(C["kap"]), s.sI, s.I, s.X, s.sB, s.Bc, s.Bt, s.Bx,
                    s.sP, s.Pc, s.Px, s.geo, s.iv, s.ivp, s.ir)

    def avanzar(s, U, n):
        if s.U is None:
            s.T = np.empty(s.N)
            s.U, s.U1, s.W = (np.empty((s.N, 8)) for _ in range(3))
        _entrar(np.array(U, float, copy=None, order="C"), s.U, s.orden)
        C, t, dt = s.C, 0.0, 0.0
        for _ in range(int(n)):
            dt = min(C["cfl"] / _primitivas(s.U, s.W, s.T, s.cel, s.G, 1 / C["h"], s.i3), C["dt_dif"])
            s._medio(0, dt)
            _primitivas(s.U1, s.W, s.T, s.cel, s.G, 1 / C["h"], s.i3)
            s._medio(1, dt)
            t += dt
        S = np.empty((8, s.N))
        _salir(s.U, S, s.orden)
        if not s.conserva:                                                     # entre tandas trabaja JAX (diagnóstico, cuadros) y necesita esa memoria
            s.U = s.U1 = s.W = s.T = None
        return S, t, dt


def de_3d(M, gas, cfl, tau, Dt, kap):
    """La malla uniforme de cfd_general_3d.cargar, o la cuña de cargar_cuna."""
    h, cil = M["h"], M.get("cil")
    C = dict(h=h, cfl=cfl, tau=tau, Dt=Dt, kap=kap)
    if cil:
        varias = cil["nth"][M["ijk"][:, 1]] > 1
        arco = cil["r"] * cil["dth"]
        C.update(geo=2, iv=1 / cil["V"], ivp=1 / cil["V"], ir=1 / cil["r"], i3=np.where(varias, 1 / arco, 0.0),
                 dt_dif=0.12 * min(h, float(arco[varias].min(initial=h))) ** 2 / Dt if Dt > 0 else np.inf)
    else:
        C.update(iv=1 / h, ivp=1 / h ** 3, i3=1 / h, dt_dif=0.12 * h * h / Dt if Dt > 0 else np.inf)
    return Paso(M["dirs"], M["ijk"], C, gas, M.get("pared"))


class Paso2D:
    """La malla de cfd_general.cargar (nx × nr, con hueco donde no hay gas), como lista de celdas. Allá el estado es ρ, ρu, ρv, E, especies, ρw."""
    ORDEN = [0, 1, 2, 7, 3, 4, 5, 6]                           # de ese orden al de aquí: ρ, ρu, ρv, ρw, E, especies

    def __init__(s, M, gas, cfl, tau, Dt, kap):
        fl, h, nx, nr, pl = M["fl"], M["h"], M["nx"], M["nr"], M.get("plano")
        N = int(fl.sum())
        s.fl, s.forma = fl, (8, nx, nr)
        n = np.full((nx + 2, nr + 2), -1)
        n[1:-1, 1:-1][fl] = np.arange(N)
        ijk = np.argwhere(fl)
        i, j = ijk.T
        rc = (j + 0.5) * h
        if pl:                                                 # prismas de profundidad L
            L = pl["prof"] * 1e-3
            Ax, Ar, V, ir = np.full((nx + 1, nr), h * L), np.full((nx, nr + 1), h * L), np.full(N, h * h * L), 0.0
        else:                                                  # anillos, por radián: el área de una cara es h·r, el volumen h²·r
            Ax, Ar = np.broadcast_to((np.arange(nr) + 0.5) * h * h, (nx + 1, nr)), np.broadcast_to(np.arange(nr + 1) * h * h, (nx, nr + 1))
            V, ir = h * h * rc, 1 / rc
        dirs = []
        for d, (A, k, IZ, DE) in enumerate(((Ax, "x", n[:-1, 1:-1], n[1:, 1:-1]), (Ar, "r", n[1:-1, :-1], n[1:-1, 1:]))):
            L, R, b = IZ.ravel(), DE.ravel(), M["Bc"][k]
            q = b["idx"]
            q_ = (L[q] >= 0) ^ (R[q] >= 0)                     # las que tocan gas por un lado
            nadie = np.zeros(len(L), bool)
            nadie[q[q_]] = True
            usa = np.flatnonzero(nadie | ((L >= 0) & (R >= 0)))
            pos = np.full(len(L), -1)
            pos[usa] = np.arange(len(usa))
            B = {c: np.asarray(b[c], float)[q_] for c in ("lado", "P1", "P2", "Yo", "Yf", "C", "Tw", "Ab")}
            cero = np.zeros(len(B["lado"]))
            mas = 1.0 if d == 0 else 0.0                       # el giro es la dirección 2: con la cara en x es la segunda tangencial; en r, la primera
            tw = np.where(b["tipo"][q_] == 2, B["Tw"], 0.0)    # solo el caudal impuesto entra girando
            dirv = np.stack([mas * B["lado"], (1 - mas) * B["lado"], tw], 1)
            D = dict(L=L[usa], R=R[usa], A=A.ravel()[usa], borde=pos[q[q_]], tipo=b["tipo"][q_], lado=B["lado"], P1=B["P1"], P2=B["P2"], Yo=B["Yo"], Yf=B["Yf"],
                     C=B["C"].astype(int), peso=cero + 1, dirv=dirv, abierta=B["Ab"],
                     vlo=n[i, j + 1] if d == 0 else n[i + 1, j], vhi=n[i + 2, j + 1] if d == 0 else n[i + 1, j + 2])
            if d == 1:                                         # debajo de la fila del eje está ella misma, con v y w al revés
                eje = j == 0
                D["vlo"] = np.where(eje, np.arange(N), D["vlo"])
                D["espejo"] = np.where(eje, -1.0, 1.0)
            dirs.append(D)
        dirs.append(dict(L=np.zeros(0, int), R=np.zeros(0, int), A=np.zeros(0), borde=np.zeros(0, int), tipo=np.zeros(0, int), C=np.zeros(0, int), dirv=np.zeros((0, 3)),
                         vlo=np.full(N, -1), vhi=np.full(N, -1), **{c: np.zeros(0) for c in ("lado", "P1", "P2", "Yo", "Yf", "peso", "abierta")}))
        P = M.get("pared")
        if P is not None:
            c = n[1:-1, 1:-1].ravel()
            P = dict(P, c=c[P["c"]], m=c[P["m"]])
        s.paso = Paso(dirs, ijk, dict(geo=1, h=h, cfl=cfl, tau=tau, Dt=Dt, kap=kap, iv=1 / V, ivp=1 / V, i3=0.0, ir=ir, dt_dif=0.2 * h * h / Dt if Dt > 0 else np.inf), gas, P)

    def avanzar(s, U, n):
        U = np.array(U, float)
        V, t, dt = s.paso.avanzar(U[s.ORDEN][:, s.fl], n)
        for k, o in enumerate(s.ORDEN):
            U[o][s.fl] = V[k]
        return U, t, dt


def con_gotas(p, S):
    """El gas da su paso aquí y las gotas el suyo en JAX, con el gas del principio del paso (como avanzar_g). (U, P, n) → (U, P, tiempo, último Δt)."""
    import jax
    import jax.numpy as jnp
    getattr(p, "paso", p).conserva = True                      # aquí cada tanda es de un paso
    gotas = jax.jit(lambda U, V, P, dt: S["gotas"]["paso"](V, P, S["prim"](U), dt))

    def avanzar(U, P, n):
        t = 0.0
        for _ in range(int(n)):
            V, dt, _ = p.avanzar(U, 1)
            U, P = gotas(U, jnp.asarray(V), P, jnp.asarray(dt))
            t += dt
        return U, P, t, dt
    return avanzar


def sirve():
    """Si hay numba y nadie pidió JAX con MOTOR_JAX=1."""
    return nb is not None and not os.environ.get("MOTOR_JAX")
