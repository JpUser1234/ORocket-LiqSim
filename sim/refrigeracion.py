"""Refrigeración: balance de energía a lo largo de un canal de cualquier forma, acoplado al térmico de la pared.

El canal es otro volumen del mismo STEP: el hueco que queda entre dos tapas (por una entra el líquido y por la otra sale). El metal es la
barrera entre ese volumen y la recámara: el calor cruza gas → metal → líquido, y aquí se calcula el último tramo.

DE DÓNDE SALE CADA COSA

1. El recorrido. Un canal real no viene con una coordenada «a lo largo»: hay que sacarla de la geometría. Se llena de celdas y se resuelve
   ∇²φ = 0 con φ = 0 en la entrada, 1 en la salida y sin flujo por las paredes. Es el reparto de un líquido sin fricción: cruza toda sección
   el mismo caudal Q = ∫|∇φ| dA. Entre dos superficies de φ constante separadas dφ hay una distancia dφ/|∇φ|, así que dV = dA·dφ/|∇φ|, o sea
       |∇φ| dV = dA dφ
   Sumando |∇φ|·dV de las celdas ordenadas por φ sale todo:
       área de la sección     A(φ) = Σ|∇φ|·V / Δφ
       camino recorrido       Δs   = Δφ·A/Q       (porque |∇φ| medio = Q/A)     →   s(φ) = Σ|∇φ|·V / Q
   En un rincón sin salida ∇φ = 0: no suma área ni camino, que es lo correcto porque por ahí no pasa líquido.
2. El tamaño que importa. En un tramo de largo L el empuje de la presión, Δp·A, se equilibra con el roce en la pared, τ·P·L. Lo único de la
   forma que aparece es A/P; para que un tubo redondo (A/P = D/4) dé su diámetro se define D_h = 4A/P. P = superficie mojada / Δs.
3. La temperatura del líquido. Lo que entra por la pared se lo lleva la corriente: ṁ·dh = q·P·ds. Con la pared a T_w en el tramo,
   ṁc·dT = U·(T_w − T)·dA integra a T_sale = T_w − (T_w − T_entra)·e^(−UA/ṁc). Se usa esa solución en cada tramo, no una diferencia, y por eso
   el líquido nunca puede pasar de la temperatura de la pared por más corto o largo que sea el tramo.
   Se suma en ENTALPÍA: si llega a hervir, la temperatura se detiene en T_sat y el calor sigue entrando como vapor.
4. La película h_c. Pegada a la pared hay una capa quieta que el calor cruza por conducción; la turbulencia la adelgaza. Reynolds notó que el
   mismo remolino que lleva cantidad de movimiento a la pared (el roce f) lleva el calor. Gnielinski (1976) lo deja en
       Nu = (f/8)(Re − 1000)Pr / (1 + 12.7·√(f/8)·(Pr^⅔ − 1)),   h_c = Nu·k/D_h
   con f de Haaland, que incluye la rugosidad. Para Re < 2300 el flujo es laminar y Nu = 4.36 (flujo de calor parejo).
   Correcciones: cerca de la entrada la capa aún es delgada, ×(1 + (D_h/s)^⅔); y las propiedades cambian entre el centro y la pared:
   líquido, ×(μ/μ_w)^0.11; por encima de la presión crítica, ×(ρ_w/ρ)^0.3·(c̄p/cp)^0.4 (Jackson y Hall).
5. La presión. Fricción, dp = −f·(ds/D_h)·G²/2ρ, y lo que cuesta acelerar, −ρu·du, con G = ṁ/A.

LO QUE NO HACE: no resuelve el flujo dentro del canal. No ve remolinos, zonas muertas calientes ni el reparto entre canales por fricción (los
trata a todos con la misma temperatura en cada tramo). Si la pared pasa de T_sat empieza a hervir en la superficie: eso al principio ayuda y no
se cuenta, pero si el vapor cubre la pared (crisis de ebullición) h_c se desploma y este cálculo ya no vale. El programa avisa.
"""
import math
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import entradas as E  # noqa: E402

PSI = 6894.757293168
TABLAS = RAIZ / "combustion" / "refrigerantes.npz"


# =============================================================================================== el canal
def canal(P, es_tapa, entrada, salida, vol=None, celdas_paso=None, max_celdas=None, estaciones=None):
    """Recorrido y sección de un canal. Longitudes en mm.
    P: triángulos (T, 3, 3) de su superficie cerrada; es_tapa: cuáles son de una tapa; entrada, salida: {centro, normal, radio}."""
    from scipy import ndimage, sparse
    from scipy.sparse.linalg import cg
    from scipy.spatial import cKDTree
    from programa.mallador import dentro_de, puntos_superficie
    R = E.REFRIGERACION
    celdas_paso, max_celdas, estaciones = celdas_paso or R["celdas_paso"], max_celdas or R["max_celdas"], estaciones or R["estaciones"]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    Sw = float(area[~es_tapa].sum())
    if vol is None:
        vol = abs(float(np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum()) / 6)
    h = max(4 * vol / Sw / celdas_paso, (vol / max_celdas) ** (1 / 3))
    lo, hi = P.reshape(-1, 3).min(0) - 1.37 * h, P.reshape(-1, 3).max(0) + 1.5 * h
    n = np.ceil((hi - lo) / h).astype(int)
    if np.prod(n.astype(float)) > 1.2e8:
        raise SystemExit("el canal es demasiado fino para la caja que ocupa: baja las celdas a través del canal")
    den = dentro_de(P, lo, h, n)
    lab, _ = ndimage.label(den)
    ijk = np.argwhere(den)
    x = lo + (ijk + 0.5) * h

    def junto(t):
        c, nn = np.asarray(t["centro"], float), np.asarray(t["normal"], float)
        d = x - c
        z = d @ (nn / np.linalg.norm(nn))
        # la capa de celdas pegada al plano: en la dirección que más se le parece a la normal, los centros están a h·|n| unos de otros
        z, capa = np.abs(z), h * np.abs(nn / np.linalg.norm(nn)).max()
        return np.where((z <= capa * (1 + 1e-9)) & (np.linalg.norm(d - (d @ nn / (nn @ nn))[:, None] * nn, axis=1) < float(t["radio"]) + 0.5 * h), 1 / np.maximum(z / capa, 0.1), 0.0)
    ge, gs = junto(entrada), junto(salida)                          # conductancia hasta la tapa: 1/distancia (en celdas)
    ei, es = ge > 0, gs > 0
    li, ls = (set(np.unique(lab[tuple(ijk[q].T)])) for q in (ei, es))
    comun = li & ls
    if not li or not ls:
        raise SystemExit("la entrada o la salida del refrigerante no toca su volumen: revisa qué tapas elegiste")
    if not comun:
        raise SystemExit(f"con celdas de {h:.2g} mm el canal queda cortado entre la entrada y la salida: sube las celdas a través del canal")
    q = np.isin(lab[tuple(ijk.T)], list(comun))
    ijk, x, ei, es = ijk[q], x[q], ei[q], es[q] & ~ei[q]
    ge, gs = ge[q] * ei, gs[q] * es
    N = len(ijk)
    idx = np.full(n + 2, -1, np.int64); idx[tuple((ijk + 1).T)] = np.arange(N)
    I, J = [], []
    for d in range(3):
        v = idx[tuple((ijk + 1 + np.eye(3, dtype=int)[d]).T)]
        a = np.flatnonzero(v >= 0)
        I.append(a); J.append(v[a])
    i, j = np.concatenate(I), np.concatenate(J)
    dg = np.bincount(i, minlength=N) + np.bincount(j, minlength=N) + ge + gs
    A = sparse.csr_matrix((np.concatenate([dg, -np.ones(2 * len(i))]), (np.concatenate([np.arange(N), i, j]), np.concatenate([np.arange(N), j, i]))), (N, N))
    fi, info = cg(A, gs, rtol=1e-8, maxiter=20000, M=sparse.diags(1 / dg))
    if info:
        raise SystemExit("no se pudo resolver el recorrido del canal")
    Q = float(h * (ge * fi).sum())                                  # mm (φ sin unidades): caudal de φ que entra
    # ∇φ de cada celda: el promedio de lo que cruza sus dos caras (en la pared no cruza nada)
    g = np.zeros((N, 3))
    k = 0
    for d in range(3):
        a, b = I[d], J[d]
        f = (fi[b] - fi[a]) / h
        np.add.at(g[:, d], a, 0.5 * f); np.add.at(g[:, d], b, 0.5 * f)
        k += len(a)
    for t, q, f in ((entrada, ei, ge * fi), (salida, es, gs * (1 - fi))):          # por la tapa sí cruza
        d = int(np.abs(np.asarray(t["normal"])).argmax())
        g[q, d] += 0.5 * f[q] / h * np.where(g[q, d] < 0, -1, 1)
    G = np.linalg.norm(g, axis=1)
    # cada celda ocupa un intervalo de φ (lo que φ cambia de un lado al otro del cubo): su |∇φ|·V se reparte en él
    an = np.maximum(h * np.abs(g).sum(1), 1e-12)
    fb = np.concatenate([fi - 0.5 * an, fi + 0.5 * an])
    den_ = G * h ** 3 / an
    o = np.argsort(fb)
    fb = fb[o]
    W = np.concatenate([[0.0], np.cumsum(np.cumsum(np.concatenate([den_, -den_])[o])[:-1] * np.diff(fb))])
    L = W[-1] / Q
    dh0 = 4 * vol / Sw
    ne = int(np.clip(round(L / max(1.5 * dh0, 3 * h)), *estaciones))
    ds = L / ne
    cor = np.interp(np.arange(ne + 1) * ds * Q, W, fb)
    Ai = Q * ds / np.maximum(np.diff(cor), 1e-30)                      # mm², con las celdas; luego se ajusta al volumen del CAD
    # superficie: cada punto del CAD toma el tramo y la velocidad del líquido que tiene al lado
    pts, de, nor, at = puntos_superficie(P[~es_tapa], h)
    ap = at[de] / np.bincount(de, minlength=len(at))[de]
    dd, ii = cKDTree(x).query(pts, k=8, workers=-1, distance_upper_bound=2.5 * h)
    hay = np.isfinite(dd)
    ii = np.where(hay, ii, 0)
    fp = fi[ii[:, 0]] + ((pts - x[ii[:, 0]]) * g[ii[:, 0]]).sum(1)       # φ en el punto, no en el centro de la celda
    est = np.clip(np.searchsorted(cor, fp, side="right") - 1, 0, ne - 1)
    v = np.where(hay, G[ii], 0).max(1) * Ai[est] / Q                     # velocidad local / media de la sección
    ok = hay[:, 0]
    moj = np.bincount(est, weights=ap * (ok & (v > 0.25)), minlength=ne)
    Ai = Ai * vol / (len(den.nonzero()[0]) * h ** 3)
    Pm = moj / ds                                                       # los puntos caen a saltos en los tramos: se promedia con los vecinos
    Pm = np.convolve(np.pad(Pm, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    Pm = np.maximum(Pm, 0.9 * 2 * np.sqrt(np.pi * Ai))                  # ninguna sección moja menos que un círculo de su área
    return dict(h=h, celdas=N, L=float(L), ds=float(ds), ne=ne, s=(np.arange(ne) + 0.5) * ds, A=Ai, P=Pm, Dh=4 * Ai / Pm, vol=float(vol), S=Sw,
                pts=pts[ok], nor=nor[de][ok], area=ap[ok], est=est[ok], v=np.clip(v[ok], 0, 2.5), quieto=float(ap[ok & (v <= 0.25)].sum()))


# =============================================================================================== propiedades
class Fluido:
    """Propiedades por entalpía y presión. `xp` = numpy o jax.numpy."""

    def __init__(s, clave, tablas=TABLAS):
        D = np.load(tablas)
        if clave not in D["fluidos"]:
            raise SystemExit(f"no hay tabla de «{clave}» como refrigerante (combustion/tablas_refrigerantes.py)")
        s.clave, s.nombre = clave, str(D["nombres"][list(D["fluidos"]).index(clave)])
        s.lp = np.log(D["p_bar"] * 1e5)
        s.t, s.sat, s.pc = D[clave + "|tabla"].astype(float), D[clave + "|sat"], float(D[clave + "|pc"])
        s.h0, s.dh = s.t[:, 0, 0], s.t[:, 0, 1] - s.t[:, 0, 0]
        s.T_rng = [float(s.t[:, 1].min()), float(s.t[:, 1].max())]
        sub = np.isfinite(s.sat[:, 0])
        # por encima de la crítica no hay T_sat: se guarda enorme y así ninguna comparación la encuentra
        s.Ts, s.hl, s.hv = (np.where(sub, s.sat[:, c], 1e9) for c in range(3))
        s.lps, s.Tss, s.hls, s.hvs = s.lp[sub], s.sat[sub, 0], s.sat[sub, 1], s.sat[sub, 2]

    def _p(s, p, xp):
        z = xp.interp(xp.log(p), xp.asarray(s.lp), xp.arange(len(s.lp), dtype=float))
        i = xp.clip(xp.floor(z).astype(int), 0, len(s.lp) - 2)
        return i, z - i

    def de_h(s, h, p, xp=np):
        """T, ρ, cp, μ, k"""
        i, w = s._p(p, xp)
        t, h0, dh = xp.asarray(s.t), xp.asarray(s.h0), xp.asarray(s.dh)

        def una(i):
            z = xp.clip((h - h0[i]) / dh[i], 0, t.shape[2] - 1.000001)
            j = z.astype(int)
            return t[i, 1:, j] * (1 - (z - j))[..., None] + t[i, 1:, j + 1] * (z - j)[..., None]
        r = una(i) * (1 - w)[..., None] + una(i + 1) * w[..., None]
        return tuple(r[..., c] for c in range(5))

    def satura(s, p, xp=np):
        """T_sat, h_l, h_v; 1e9 si p pasa de la crítica."""
        f = lambda y: xp.interp(xp.log(p), xp.asarray(s.lps), xp.asarray(y))
        sub = p < s.pc
        return tuple(xp.where(sub, f(y), 1e9) for y in (s.Tss, s.hls, s.hvs))

    def h_de_T(s, T, p):
        """Entalpía del líquido a T (numpy, un solo valor)."""
        lo, hi = float(s.h0.max()), float(s.satura(np.array(p))[1]) if p < s.pc else float((s.h0 + s.dh * (s.t.shape[2] - 1)).min())
        f = lambda h: float(s.de_h(np.array(h), np.array(p))[0]) - T
        if f(lo) > 0 or f(hi) < 0:
            raise SystemExit(f"{s.nombre} a {T:.0f} K y {p / 1e5:.1f} bar no es líquido (o está fuera de la tabla)")
        for _ in range(60):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if f(m) < 0 else (lo, m)
        return 0.5 * (lo + hi)


def friccion(Re, rug, xp=np):
    """f de Darcy. Laminar 64/Re (Poiseuille); turbulento, Haaland; entre 2300 y 4000 no hay ley y se pasa de una a otra en línea recta."""
    R = xp.maximum(Re, 1.0)
    tur = lambda r: (-1.8 * xp.log10((rug / 3.7) ** 1.11 + 6.9 / r)) ** -2
    w = xp.clip((R - 2300) / 1700, 0, 1)
    return xp.where(R < 2300, 64 / R, (1 - w) * 64 / 2300 + w * tur(xp.maximum(R, 4000.0)))


def nusselt(Re, Pr, f, xp=np):
    gn = lambda r, ff: ff / 8 * (r - 1000) * Pr / (1 + 12.7 * xp.sqrt(ff / 8) * (Pr ** (2 / 3) - 1))
    w = xp.clip((Re - 2300) / 1700, 0, 1)
    return xp.where(Re < 2300, 4.36, (1 - w) * 4.36 + w * xp.maximum(gn(xp.maximum(Re, 4000.0), f), 4.36))


# =============================================================================================== el balance
class Circuito:
    """Un canal con su líquido, pegado a las caras `f` de la malla del metal.
    f: índices de las caras; est: tramo de cada una; v: velocidad local/media; area: m² de cada cara."""

    def __init__(s, C, fluido, mdot, T_ent, p_ent, f, est, v, area, rug=None, h_fija=None):
        s.C, s.F, s.md, s.pe, s.Te = C, fluido, float(mdot), float(p_ent), float(T_ent)
        s.f, s.est, s.area = np.asarray(f), np.asarray(est), np.asarray(area, float)
        s.v8 = np.asarray(v, float) ** 0.8
        s.ne, s.ds = C["ne"], C["ds"] * 1e-3
        s.A, s.D, s.s = C["A"] * 1e-6, C["Dh"] * 1e-3, C["s"] * 1e-3
        s.G = s.md / s.A
        s.rug = (E.REFRIGERACION["rugosidad_um"] if rug is None else rug) * 1e-6 / s.D
        s.he = fluido.h_de_T(s.Te, s.pe)
        s.h_fija, s._est = h_fija, None
        s.At = np.bincount(s.est, weights=s.area, minlength=s.ne)

    def estado(s, Ts):
        """marcha(Ts, detalle) compilada una sola vez, para llamarla desde fuera del bucle."""
        import jax
        if s._est is None:
            s._est = jax.jit(lambda T: s.marcha(T, True))
        return s._est(Ts)

    def marcha(s, Ts, detalle=False):
        """Ts: temperatura de la superficie en cada cara. Devuelve h_c y T del líquido en cada cara, y el calor que recoge (W)."""
        import jax
        import jax.numpy as jnp
        F, md = s.F, s.md
        est, A = jnp.asarray(s.est), jnp.asarray(s.area)
        suma = lambda y: jnp.zeros(s.ne).at[est].add(y)
        Tw = suma(A * Ts) / jnp.maximum(jnp.asarray(s.At), 1e-30)
        X = [jnp.asarray(np.asarray(q, float)) for q in (s.D, s.A, s.G, s.s, s.rug, s.At)]
        w8 = suma(A * jnp.asarray(s.v8)) / jnp.maximum(X[5], 1e-30)

        def tramo(c, y):
            h, p, u0 = c
            D, Ar, G, sx, rug, At, Tw, w8 = y
            T, rho, cp, mu, k = F.de_h(h, p, jnp)
            Tsat, hl, hv = F.satura(p, jnp)
            Re, Pr = G * D / mu, cp * mu / k
            f = friccion(Re, rug, jnp)
            if s.h_fija is not None:
                hc = jnp.asarray(float(s.h_fija))
            else:
                # propiedades en la pared: por debajo de la crítica, sin pasar de T_sat (ahí el líquido deja de existir)
                hw = h + cp * (jnp.minimum(Tw, Tsat - 0.1) - T)
                hw = jnp.where(p < F.pc, hw, h + cp * (Tw - T))
                Tp, rw, _, mw, _ = F.de_h(hw, p, jnp)
                cor = jnp.where(p < F.pc, jnp.clip(mu / mw, 0.05, 20.0) ** 0.11,
                                jnp.clip(rw / rho, 0.02, 3.0) ** 0.3 * jnp.clip((hw - h) / jnp.where(jnp.abs(Tp - T) > 0.5, Tp - T, 1e9) / cp, 0.2, 5.0) ** 0.4)
                cor = jnp.where(jnp.abs(Tw - T) > 0.5, cor, 1.0)
                hc = nusselt(Re, Pr, f, jnp) * k / D * cor * (1 + (D / sx) ** (2 / 3))
            UA = hc * w8 * At
            hierve = (h >= hl) & (h <= hv)
            C_ = md * jnp.where(hierve, 1e9, cp)
            q = C_ * -jnp.expm1(-UA / C_) * (Tw - T)                   # la solución exacta del tramo con la pared a Tw
            Tb = Tw - q / jnp.maximum(UA, 1e-30)
            Tb = jnp.where(UA > 0, Tb, T)
            u = G / rho
            dp = f * s.ds / D * G * G / (2 * rho) + 0.5 * (rho * (u + u0)) * (u - u0)
            y = (hc, Tb, q, T, p, u, Re, Tsat, jnp.where(hv < 1e8, (h - hl) / (hv - hl), -1.0), rho)
            return (h + q / md, jnp.maximum(p - dp, 1e5), u), y
        u0 = X[2][0] / F.de_h(jnp.asarray(s.he), jnp.asarray(s.pe), jnp)[1]
        (h, p, _), r = jax.lax.scan(tramo, (jnp.asarray(s.he), jnp.asarray(s.pe), u0), (*X, Tw, w8))
        hc, Tb, q = r[0], r[1], r[2]
        out = (hc[est] * jnp.asarray(s.v8), Tb[est], q.sum())
        if not detalle:
            return out
        T_s, *_ = F.de_h(h, p, jnp)
        Tsal, hl, hv = F.satura(p, jnp)
        return out, dict(hc=hc * w8, Tb=r[3], q=q, p=r[4], u=r[5], Re=r[6], Tsat=r[7], x=r[8], Tw=Tw, T_sal=T_s, p_sal=p, h_sal=h, Q=q.sum(), x_sal=jnp.where(hv < 1e8, (h - hl) / (hv - hl), -1.0))


def caras_mojadas(M, C, libres):
    """Caras de la malla del metal que dan a este canal: su punto sobre la superficie está pegado a la del canal y mira igual.
    M: malla de termico_general.voxelizar (mm); libres: caras que se pueden tomar (las que no son del gas)."""
    from scipy.spatial import cKDTree
    h = float(M["h"])
    c = np.flatnonzero(libres)
    xc = M["lo"] + (M["ijk"][M["f_c"][c]] + 0.5) * h
    nn = np.asarray(M["f_n"][c], float)
    xs = xc + np.asarray(M["f_d"][c])[:, None] * nn
    d, i = cKDTree(C["pts"]).query(xs, k=6, workers=-1, distance_upper_bound=0.75 * h)
    hay = np.isfinite(d)
    i = np.where(hay, i, 0)
    hay &= np.abs((C["nor"][i] * nn[:, None]).sum(-1)) > 0.5
    ok = hay.any(1) & (np.asarray(M["f_a"])[c] > 0)
    j = i[np.arange(len(c)), hay.argmax(1)]
    return c[ok], C["est"][j[ok]], C["v"][j[ok]]


# =============================================================================================== pruebas
def pruebas():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    mal = 0

    def di(n, v, lim, txt=""):
        nonlocal mal
        ok = v <= lim
        mal += not ok
        print(f"  {'ok ' if ok else 'MAL'} {n}: {v:.3g} (límite {lim:g}) {txt}", flush=True)

    def tubo(r, L, n=96, x0=(0, 0, 0), m=60):
        """Superficie cerrada de un cilindro a lo largo de x; es_tapa en los extremos."""
        th = np.linspace(0, 2 * np.pi, n + 1)
        X = np.linspace(0, L, m + 1)
        p = lambda x, t: np.stack([np.full_like(t, x), r * np.cos(t), r * np.sin(t)], -1) + np.array(x0)
        T = []
        for a, b in zip(X[:-1], X[1:]):
            A, B, C_, D = p(a, th[:-1]), p(a, th[1:]), p(b, th[1:]), p(b, th[:-1])
            T += [np.stack([A, B, C_], 1), np.stack([A, C_, D], 1)]
        nl = sum(map(len, T))
        for x in (0, L):
            c = np.broadcast_to(np.array([x, 0, 0.0]) + x0, (n, 3))
            T.append(np.stack([c, p(x, th[:-1]), p(x, th[1:])], 1))
        P = np.vstack(T)
        return P, np.arange(len(P)) >= nl
    tapa = lambda x, r, y=0.0: dict(centro=[x, y, 0], normal=[1, 0, 0], radio=r)

    print("recorrido y sección")
    r, L = 2.0, 80.0
    P, t = tubo(r, L)
    C = canal(P, t, tapa(0, r), tapa(L, r), vol=np.pi * r * r * L)
    m = slice(2, -2)
    di("tubo recto, largo", abs(C["L"] / L - 1), 0.02, f"{C['L']:.2f} de {L} mm")
    di("tubo recto, área", float(np.abs(C["A"][m] / (np.pi * r * r) - 1).max()), 0.03)
    di("tubo recto, D_h", float(np.abs(C["Dh"][m] / (2 * r) - 1).max()), 0.03)
    # dos tubos iguales en paralelo, unidos por un cajón en cada punta: el doble de área y el mismo D_h
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)

    def cad(f, entrada, salida):
        gmsh.clear(); v = f(gmsh.model.occ); gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1.0); gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 40)
        gmsh.model.mesh.generate(2)
        tg, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
        ix = np.zeros(int(tg.max()) + 1, int); ix[tg.astype(int)] = np.arange(len(tg))
        T, tp = [], []
        for _, s in gmsh.model.getEntities(2):
            tr = ix[gmsh.model.mesh.getElementsByType(2, s)[1].astype(int)].reshape(-1, 3)
            c = xyz[tr].mean(1)
            es = any(np.all(np.abs((c - q["centro"]) @ np.array(q["normal"], float)) < 1e-6) and np.all(np.linalg.norm(c - q["centro"], axis=1) < q["radio"]) for q in (entrada, salida))
            T.append(xyz[tr]); tp.append(np.full(len(tr), es))
        return np.vstack(T), np.concatenate(tp), gmsh.model.occ.getMass(3, v)

    def paralelos(o):
        a = [(3, o.addCylinder(5, y, 0, 60, 0, 0, 1.5)) for y in (-5, 5)] + [(3, o.addBox(x, -8, -3, 5.0, 16, 6)) for x in (0, 65)]
        a += [(3, o.addCylinder(-6, 0, 0, 6, 0, 0, 2.0)), (3, o.addCylinder(70, 0, 0, 6, 0, 0, 2.0))]
        return o.fuse(a[:1], a[1:])[0][0][1]
    e, s_ = tapa(-6, 2.0), tapa(76, 2.0)
    P, t, vol = cad(paralelos, e, s_)
    C = canal(P, t, e, s_, vol=vol)
    m = (C["s"] > 0.35 * C["L"]) & (C["s"] < 0.65 * C["L"])
    di("dos tubos en paralelo, área", float(np.abs(C["A"][m] / (2 * np.pi * 1.5 ** 2) - 1).max()), 0.04)
    di("dos tubos en paralelo, D_h", float(np.abs(C["Dh"][m] / 3.0 - 1).max()), 0.05)

    def ciego(o):
        a = [(3, o.addCylinder(0, 0, 0, 80, 0, 0, 2.0)), (3, o.addCylinder(40, 0, 0, 0, 25, 0, 2.0))]
        return o.fuse(a[:1], a[1:])[0][0][1]
    P, t, vol = cad(ciego, tapa(0, 2.0), tapa(80, 2.0))
    C = canal(P, t, tapa(0, 2.0), tapa(80, 2.0), vol=vol)
    di("con una rama sin salida, el largo no cambia", abs(C["L"] / 80 - 1), 0.03, f"{C['quieto']:.0f} mm² de pared sin corriente")

    def codo(o):                                                     # tubo doblado 180°: el camino es el del eje, no la recta entre tapas
        a = [(3, o.addCylinder(0, y, 0, 30, 0, 0, 2.0)) for y in (0, 20)]
        c = o.addDisk(30, 0, 0, 2.0, 2.0, zAxis=[1, 0, 0])
        a += [q for q in o.revolve([(2, c)], 30, 10, 0, 0, 0, 1, math.pi) if q[0] == 3]
        return o.fuse(a[:1], a[1:])[0][0][1]
    e, s_ = tapa(0, 2.0), tapa(0, 2.0, 20.0)
    P, t, vol = cad(codo, e, s_)
    C = canal(P, t, e, s_, vol=vol)
    di("tubo en U, camino por el centro", abs(C["L"] / (60 + 10 * math.pi) - 1), 0.03, f"{C['L']:.1f} de {60 + 10 * math.pi:.1f} mm")
    gmsh.finalize()

    print("fluido y correlaciones")
    F = Fluido("H2O")
    h = F.h_de_T(350.0, 40e5)
    T, rho, cp, mu, k = (float(q) for q in F.de_h(np.array(h), np.array(40e5)))
    di("agua a 350 K y 40 bar contra CoolProp (IAPWS)", max(abs(rho / 975.459 - 1), abs(cp / 4186.04 - 1), abs(mu / 3.6951e-4 - 1), abs(k / 0.666954 - 1)), 0.005, f"ρ {rho:.1f} cp {cp:.0f} μ {mu:.3e} k {k:.3f}")
    di("T_sat del agua a 20 bar", abs(float(F.satura(np.array(20e5))[0]) - 485.5), 0.3)
    from scipy.optimize import brentq
    pe = 0.0
    for Re in (5e3, 5e4, 1e6):
        for r_ in (0.0, 1e-3, 1e-2):
            c = brentq(lambda q: 1 / math.sqrt(q) + 2 * math.log10(r_ / 3.7 + 2.51 / Re / math.sqrt(q)), 1e-3, 0.2)
            pe = max(pe, abs(float(friccion(np.array(Re), r_)) / c - 1))
    di("f de Haaland contra Colebrook", pe, 0.02)
    pe = max(abs(float(nusselt(np.array(Re), Pr, friccion(np.array(Re), 0.0))) / (0.023 * Re ** 0.8 * Pr ** 0.4) - 1) for Re in (1e4, 3e4, 1e5) for Pr in (1.0, 3.0, 7.0))
    di("Nu de Gnielinski contra Dittus-Boelter (que acierta a ±25 %) hasta Re 10⁵", pe, 0.25, "con Re y Pr mayores se separan más: Dittus-Boelter se queda corta")

    print("balance")
    ne = 40
    C = dict(ne=ne, ds=5.0, s=(np.arange(ne) + 0.5) * 5.0, A=np.full(ne, 12.0), P=np.full(ne, 14.0), Dh=np.full(ne, 48 / 14.0))
    mk = lambda **q: Circuito(C, F, q.pop("md", 0.1), 300.0, q.pop("p", 60e5), np.arange(4 * ne), np.repeat(np.arange(ne), 4), np.ones(4 * ne), np.full(4 * ne, 14 * 5 / 4 * 1e-6), **q)
    R = mk(h_fija=20000.0)
    (hc, Tb, Q), d = R.marcha(jnp.full(4 * ne, 340.0), True)
    cpm = (F.h_de_T(float(d["T_sal"]), 60e5) - R.he) / (float(d["T_sal"]) - 300.0)
    ex = 340 - 40 * math.exp(-20000 * 14e-3 * 0.2 / (0.1 * cpm))
    di("pared a T fija: T de salida contra la exponencial (K)", abs(float(d["T_sal"]) - ex), 0.02, f"{float(d['T_sal']):.3f} y {ex:.3f} K")
    di("calor de las caras = calor del líquido", abs(float((hc * jnp.asarray(R.area) * (340.0 - Tb)).sum() / Q) - 1), 1e-12)
    di("calor del líquido = ṁ·Δh", abs(float(Q / (0.1 * (d["h_sal"] - R.he))) - 1), 1e-12)
    R = mk()
    d = R.marcha(jnp.full(4 * ne, 300.0), True)[1]
    G = 0.1 / 12e-6
    mu, rho = (float(F.de_h(np.array(R.he), np.array(60e5))[q]) for q in (3, 1))
    f = float(friccion(np.array(G * 48 / 14e3 / mu), R.rug[0]))
    di("caída de presión sin calor contra Darcy", abs((60e5 - float(d["p_sal"])) / (f * 0.2 / (48 / 14e3) * G * G / 2 / rho) - 1), 0.02, f"{(60e5 - float(d['p_sal'])) / PSI:.1f} psi")
    R = mk(h_fija=60000.0, md=0.01, p=10e5)
    d = R.marcha(jnp.full(4 * ne, 600.0), True)[1]
    x = np.asarray(d["x"])
    T = np.asarray(d["Tb"])[(x > 0.05) & (x < 0.9)]
    di("al hervir, la temperatura se queda en T_sat (K)", float(np.abs(T - np.asarray(d["Tsat"])[(x > 0.05) & (x < 0.9)]).max()) if len(T) else 9.0, 2.0, f"{len(T)} tramos")
    print("todo bien" if not mal else f"{mal} prueba(s) MAL")
    return mal


if __name__ == "__main__":
    if "--pruebas" in sys.argv:
        sys.exit(1 if pruebas() else 0)
    print(__doc__)
