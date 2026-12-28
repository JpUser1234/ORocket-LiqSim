"""Flujo reactivo 3D en la VUELTA COMPLETA (360°) del motor: cámara + tobera + chorro, en JAX.

Es el mismo solver que la cuña (`cfd_cuna.construir`: HLLC, MUSCL-minmod, SSP-RK2, mismos bordes), con
Θ = 2π. Plan, pruebas y costes: PLAN_3D_REAL.md. Arranca desde el final de la cuña (`reinicio.npz`).

------------------------------------------------------------------------------------------------
LO QUE CAMBIA RESPECTO A LA CUÑA, Y POR QUÉ

1) Celda fantasma bajo el eje = la celda OPUESTA (θ + π), no el espejo.
   Una línea recta que cruza el eje pasa de la celda (j=0, θ) a la (j=0, θ+π). Allí los vectores e_r y e_θ
   apuntan al revés, así que la misma velocidad física tiene componentes (−v, −w). En la cuña el espejo
   funcionaba porque solo caben modos m = 12k, que tienen velocidad lateral nula en el eje.

2) Núcleo del eje: filtro de Fourier en θ, en vez de un promedio.
   El promedio en θ solo deja el modo m = 0 (axisimétrico). Eso borraría el m = 1, que es justo el chorro
   moviéndose de lado ("aleteo"), con velocidad no nula en el eje. Esta es la técnica de los modelos
   atmosféricos en los polos: en el anillo de radio r se guardan los modos m ≤ m_max(r).
     - Un modo m necesita al menos 2m puntos por vuelta (Nyquist), así que su separación efectiva es
       2πr/(2m) = πr/m.
     - Si se pide que no baje de Δ_min (el tamaño radial de la celda): m_max = ⌊π r/Δ_min⌋, con mínimo 1.
     - Con eso, el paso de tiempo lo fija Δ_min y no las celdas diminutas del eje.
     - Se aplica tras cada etapa de Runge-Kutta. Conserva la masa de cada anillo, porque el modo m = 0 (la
       media) no se toca.

3) Perturbación inicial MODAL y suave (lección 9 de CONFIGURACION_Y_LECCIONES.md: el ruido de celda se
   amortigua). Va en la capa de mezcla, en los modos m = 1…4:
       v' = ε|V|·cos(mθ + φ_m),   w' = −ε|V|·sin(mθ + φ_m)
   Para m = 1 es exactamente un viento lateral uniforme. Con U_y uniforme, v = U_y cos θ y w = −U_y sin θ,
   y ese campo cruza el eje sin discontinuidad.
------------------------------------------------------------------------------------------------
"""
import argparse
import glob
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import cfd_cuna as cu  # noqa: E402  (activa x64)
import entradas as E  # noqa: E402

ax = cu.ax
RAIZ, PSI = cu.RAIZ, cu.PSI
DTH_CUNA = np.radians(E.CUNA["theta_deg"]) / E.CUNA["nt"]


def construir3d(nt, delta_min, geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, tau_c):
    return cu.construir(geoI, gas, p0, gas["T_in"], p_amb, tau_c, 2 * np.pi, nt, 0, geoE, nr_sal, n_lab,
                        eje="opuesto", delta_min=delta_min)


def desde_cuna(U_cuna, nt):
    """Estado conservativo de la cuña (30°, 8 celdas de 3.75°) -> vuelta completa con nt celdas."""
    nc = U_cuna.shape[-1]
    k = int(round((2 * np.pi / nt) / DTH_CUNA))
    assert abs(k * DTH_CUNA - 2 * np.pi / nt) < 1e-12 and nc % k == 0, "Δθ debe ser múltiplo de 3.75°"
    U = U_cuna.reshape(U_cuna.shape[:-1] + (nc // k, k)).mean(-1) if k > 1 else U_cuna
    return np.tile(U, (1, 1, 1, nt // U.shape[-1]))


def perturbar(W, nt, eps, modos=E.VUELTA["modos"], semilla=1):
    rng = np.random.default_rng(semilla)
    th = (np.arange(nt) + 0.5) * 2 * np.pi / nt
    vel = np.sqrt(W[1] ** 2 + W[2] ** 2 + W[3] ** 2)
    capa = ((W[6] > 0.05) & (W[6] < 0.95)).astype(float)
    W = W.copy()
    for m in modos:
        f = rng.uniform(0, 2 * np.pi)
        W[2] += eps * vel * capa * np.cos(m * th + f)
        W[3] -= eps * vel * capa * np.sin(m * th + f)
    return W


def descentrado(s, geoE, nt):
    """Desplazamiento lateral del chorro [mm]: centroide de los productos en cada x, y su máximo en x."""
    th = (jnp.arange(nt) + 0.5) * 2 * jnp.pi / nt
    rc = jnp.asarray(geoE["rc"])[..., None]
    V = s["GE"]["V"]

    @jax.jit
    def f(UE):
        W = s["prim"](UE)
        peso = W[0] * (1 - W[5] - W[6]) * V
        m = peso.sum((1, 2))
        hay = m > 1e-6 * (W[0] * V).sum((1, 2))      # secciones a las que ya llegó el chorro; en las demás sería 0/0
        m = jnp.where(hay, m, 1.0)
        y = jnp.where(hay, (peso * rc * jnp.cos(th)).sum((1, 2)) / m, 0.0)
        z = jnp.where(hay, (peso * rc * jnp.sin(th)).sum((1, 2)) / m, 0.0)
        return jnp.max(jnp.hypot(y, z)) * 1e3
    return f


def pruebas(nt, delta_min, geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, tau_c, W2I, W2E):
    res = {}
    s3 = construir3d(nt, delta_min, geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, tau_c)
    # 1) equilibrio
    sI = cu.construir(geoI, gas, 1e6, 300.0, 1e5, 1.0, 2 * np.pi, nt, 0, eje="opuesto", delta_min=delta_min)
    sh = geoI["V"].shape + (nt,)
    W = jnp.stack([jnp.full(sh, 2.0)] + [jnp.zeros(sh)] * 3 + [jnp.full(sh, 1e6), jnp.zeros(sh), jnp.zeros(sh)])
    (k, _), _, _ = sI["rhs"]((sI["cons"](W), None))
    res["equilibrio"] = float(jnp.abs(k[1:4, 1:-1] * sI["GI"]["V"][1:-1]).max()
                              / (1e6 * geoI["A"][1:-1].max() * 2 * np.pi / nt))
    # 2) consistencia con el 2D (estado axisimétrico)
    s2 = ax.construir(geoI, gas, p0, gas["T_in"], p_amb, tau_c, geoE, nr_sal, n_lab)
    (k2I, k2E), _, _ = s2["rhs"]((s2["cons"](jnp.asarray(W2I)), s2["cons"](jnp.asarray(W2E))))
    (k3I, k3E), _, _ = s3["rhs"]((s3["cons"](jnp.asarray(cu.a_3d(W2I, nt))),
                                  s3["cons"](jnp.asarray(cu.a_3d(W2E, nt)))))
    err = 0.0
    for k2, k3 in ((k2I, k3I), (k2E, k3E)):
        k3s = jnp.concatenate([k3[:3], k3[4:]])
        for c in range(6):
            err = max(err, float(jnp.abs(k3s[c] - k2[c][..., None]).max()) / (float(jnp.abs(k2[c]).max()) + 1e-30))
    res["consistencia_2d"] = err
    # 3) rotación y 4) espejo, con un campo perturbado en θ
    rng = np.random.default_rng(0)
    pert = lambda W: W * (1 + 0.02 * rng.standard_normal(W.shape)) + np.concatenate(
        [np.zeros_like(W[:2]), 30 * rng.standard_normal(W[:2].shape), np.zeros_like(W[4:])])
    WI, WE = pert(cu.a_3d(W2I, nt)), pert(cu.a_3d(W2E, nt))
    for X in (WI, WE):
        X[5:] = np.clip(X[5:], 0, 1); X[6] = np.minimum(X[6], 1 - X[5])
    base = lambda a, b: s3["rhs"]((s3["cons"](jnp.asarray(a)), s3["cons"](jnp.asarray(b))))[0]
    kI, kE = base(WI, WE)
    kIr, kEr = base(np.roll(WI, 3, -1), np.roll(WE, 3, -1))
    res["rotacion"] = max(float(jnp.abs(kIr - jnp.roll(kI, 3, -1)).max() / jnp.abs(kI).max()),
                          float(jnp.abs(kEr - jnp.roll(kE, 3, -1)).max() / jnp.abs(kE).max()))
    sg = np.array([1, 1, 1, -1, 1, 1, 1])[:, None, None, None]
    kIm, kEm = base(WI[..., ::-1] * sg, WE[..., ::-1] * sg)
    res["espejo"] = max(float(jnp.abs(kIm - sg * kI[..., ::-1]).max() / jnp.abs(kI).max()),
                        float(jnp.abs(kEm - sg * kE[..., ::-1]).max() / jnp.abs(kE).max()))
    # 5) viento lateral uniforme a través del eje (el modo m = 1 que la cuña no podía tener).
    #    Debe conservarse: rhs ≈ 0 lejos de las paredes. El error de la base cilíndrica es O(Δθ²).
    th = (np.arange(nt) + 0.5) * 2 * np.pi / nt
    shE = geoE["V"].shape + (nt,)
    Uy = 50.0
    WU = np.stack([np.full(shE, 1.0), np.full(shE, 300.0), np.broadcast_to(Uy * np.cos(th), shE),
                   np.broadcast_to(-Uy * np.sin(th), shE), np.full(shE, 1e5), np.zeros(shE), np.ones(shE)])
    kU = np.asarray(s3["rhs"]((s3["cons"](jnp.asarray(cu.a_3d(W2I, nt))), s3["cons"](jnp.asarray(WU))))[0][1])
    # lo que actúa en el núcleo es el residuo PROYECTADO en los modos que conserva el filtro
    msk, nuc = np.asarray(s3["GE"]["mascara"]), np.asarray(s3["GE"]["nucleo"])
    kU = np.where(nuc[None], np.fft.irfft(np.fft.rfft(kU, axis=3) * msk[None], n=nt, axis=3), kU)
    escala = 1.0 * Uy / float(np.min(geoE["hr"]))      # ρU/Δr
    res["viento_lateral"] = float(np.abs(kU[0][4:-4, :-4]).max()) / escala          # lejos de bordes x y r
    res["viento_lateral_eje"] = float(np.abs(kU[0][4:-4, 0:3]).max()) / escala     # 3 anillos del eje
    # 6) el filtro (con su limitador) conserva la masa de cada anillo y deja intacto un estado axisimétrico
    filt = jax.jit(lambda U: s3["nucleo"](U, s3["GE"]))
    UE0 = s3["cons"](jnp.asarray(WE))
    Uf = filt(UE0)
    res["filtro_masa_anillo"] = float(jnp.abs(Uf[0].sum(-1) - UE0[0].sum(-1)).max() / jnp.abs(UE0[0].sum(-1)).max())
    UA = s3["cons"](jnp.asarray(cu.a_3d(W2E, nt)))
    res["filtro_axisim"] = float(jnp.abs(filt(UA) - UA).max() / jnp.abs(UA).max())
    # 7) choque que corta los anillos del eje DE LADO (lo que hizo divergir la 1ª corrida en 0.90 ms).
    #    Plano y = r·cos θ = 1 mm: de un lado chorro rápido y de baja presión, del otro gas lento y denso.
    #    Sin limitador, el rebote de Gibbs del filtro da presión negativa; con él debe quedar ≥ 0 y la
    #    suma de cada anillo (masa, momento, energía, especies) no debe cambiar.
    jn = s3["GE"]["jn"]
    WS = np.array(cu.a_3d(W2E, nt))
    rc = geoE["rc"][:, :jn, None]
    lado = (rc * np.cos(th) > 1e-3)[None]
    A = np.array([0.05, 2500.0, 0, 0, 3e3, 0, 0])[:, None, None, None]
    B = np.array([1.5, 300.0, 0, 0, 2e5, 0, 0])[:, None, None, None]
    WS[:, :, :jn] = np.where(lado, A, B)
    US = s3["cons"](jnp.asarray(WS))
    nuc = np.asarray(s3["GE"]["nucleo"])[None]
    Usin = np.where(nuc, np.fft.irfft(np.fft.rfft(np.asarray(US), axis=3)
                                      * np.asarray(s3["GE"]["mascara"])[None], n=nt, axis=3), US)
    pc = s3["p_crudo"]
    res["choque_p_min_sin_limitador"] = float(pc(jnp.asarray(Usin))[:, :jn].min() / 3e3)    # < 0: falla
    Ucon = filt(US)
    res["choque_p_min_con_limitador"] = float(pc(Ucon)[:, :jn].min() / 3e3)                 # debe ser > 0
    c = jnp.array([0, 1, 4])                          # masa, momento x, energía (v, w, especies son 0 aquí)
    res["choque_conservacion"] = float((jnp.abs(Ucon[c].sum(-1) - US[c].sum(-1)).max(axis=(1, 2))
                                        / jnp.abs(US[c].sum(-1)).max(axis=(1, 2))).max())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nt", type=int, default=E.VUELTA["nt"], help="celdas en θ en la vuelta (Δθ múltiplo de 3.75°)")
    ap.add_argument("--delta-min-mm", type=float, default=E.VUELTA["delta_min_mm"], help="ancho mínimo efectivo del filtro")
    ap.add_argument("--largo-mm", type=float, default=E.VUELTA["largo_mm"])
    ap.add_argument("--r-lejos-mm", type=float, default=E.VUELTA["r_lejos_mm"])
    ap.add_argument("--of", type=float, default=E.OPERACION["OF"], help="O/F; tiene que ser la de la cuña (--desde)")
    ap.add_argument("--tau-ms", type=float, default=E.OPERACION["tau_combustion_ms"])
    ap.add_argument("--desde", default=os.path.join(RAIZ, "resultados", "cfd_cuna", "reinicio.npz"))
    ap.add_argument("--perturbacion", type=float, default=E.VUELTA["perturbacion"])
    ap.add_argument("--t-fin-ms", type=float, default=E.VUELTA["t_fin_ms"])
    ap.add_argument("--dt-guardar-ms", type=float, default=E.VUELTA["dt_guardar_ms"])
    ap.add_argument("--salida", default=os.path.join(RAIZ, "resultados", "cfd_3d"))
    ap.add_argument("--pruebas", action="store_true")
    ap.add_argument("--banco", type=int, default=0)
    ap.add_argument("--continuar", action="store_true")
    ap.add_argument("--sobrescribir", action="store_true", help="borra la corrida que haya en --salida")
    a = ap.parse_args()
    if not (a.pruebas or a.banco):
        cu.proteger(a.salida, a.continuar, a.sobrescribir)
    print(f"JAX {jax.__version__} en {jax.devices()[0].platform.upper()} ({jax.devices()[0].device_kind}), "
          f"float64 = {jax.config.jax_enable_x64}", flush=True)

    p0 = ax.HALFCAT["Pc_psi"] * PSI
    p_amb = ax.HALFCAT["p_amb_psi"] * PSI
    gas = ax.modelo_gas(a.of, p0)
    xn, rn, xE, rE, nr_sal, n_lab, ix, jr = cu.mallas(largo_mm=a.largo_mm, r_lejos_mm=a.r_lejos_mm)
    geoI, geoE = ax.geometria(xn, rn), ax.geometria(xE, rE)
    dmin = a.delta_min_mm * 1e-3
    print(f"Vuelta completa: {a.nt} celdas en θ (Δθ = {360 / a.nt:.2f}°), filtro de Fourier con Δ_min = "
          f"{a.delta_min_mm} mm. {(geoI['V'].size + geoE['V'].size) * a.nt / 1e6:.2f} M celdas", flush=True)
    print(f"Gas: O/F {a.of:g}, Tc = {gas['Tc']:.0f} K. Geometría '{E.GEOMETRIA}'", flush=True)

    if a.pruebas:
        d2 = np.load(os.path.join(RAIZ, "resultados", "cfd_pluma.npz"))
        W2I = d2["W_I"][-1].astype(float)
        W2E = d2["W_E"][-1][:, :ix - 1, :jr - 1].astype(float)
        r = pruebas(a.nt, dmin, geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, a.tau_ms * 1e-3, W2I, W2E)
        for k, v in r.items():
            print(f"  prueba {k:20s}: {v:.2e}")
        return

    s = construir3d(a.nt, dmin, geoI, geoE, nr_sal, n_lab, gas, p0, p_amb, a.tau_ms * 1e-3)
    n_filt = int(np.asarray(s["GE"]["nucleo"]).any(0).sum())
    print(f"  anillos filtrados en el chorro: j < {n_filt} (r < {geoE['rc'][0, n_filt] * 1e3:.2f} mm)", flush=True)
    os.makedirs(a.salida, exist_ok=True)
    t = 0.0
    t_cuna = None
    if a.continuar:
        cu.comprobar_origen(os.path.join(a.salida, "reinicio.npz"), gas, xn, rn, xE, rE)
        previa = os.path.join(a.salida, "malla.npz")
        if os.path.exists(previa):
            t_cuna = json.loads(str(np.load(previa)["meta"])).get("t_cuna_ms")
        d = np.load(os.path.join(a.salida, "reinicio.npz"))
        Us = (jnp.asarray(d["UI"]), jnp.asarray(d["UE"]))
        t = float(d["t"])
        print(f"Continuando desde t = {t * 1e3:.3f} ms")
    else:
        cu.comprobar_origen(a.desde, gas, xn, rn, xE, rE)
        dc = np.load(a.desde)
        t_cuna = float(dc["t"]) * 1e3
        UI, UE = desde_cuna(dc["UI"], a.nt), desde_cuna(dc["UE"], a.nt)
        WE = perturbar(np.asarray(s["prim"](jnp.asarray(UE))), a.nt, a.perturbacion)
        Us = (jnp.asarray(UI), s["cons"](jnp.asarray(WE)))
        print(f"Arranque desde la cuña en t = {t_cuna:.3f} ms, perturbación modal m = 1–4 de "
              f"{100 * a.perturbacion:.0f} %", flush=True)
    desc = descentrado(s, geoE, a.nt)
    # Se revisa en el dispositivo y solo baja un booleano: en GPU, copiar el estado entero a la CPU
    # cada 50 pasos (~150 MB) costaría una fracción apreciable del tiempo.
    finito = jax.jit(lambda U: jnp.isfinite(U[0]).all() & jnp.isfinite(U[1]).all())

    def guardar(ruta, **kw):
        """Escribe primero en el disco local y luego copia al destino con un temporal + renombrar, para que un
        corte a mitad de la escritura deje intacto el archivo anterior.

        Si el destino es una carpeta de red (Google Drive montado en Colab), puede fallar un momento: en
        Colab, el 24-12-2026, una escritura en Drive dio FileNotFoundError y detuvo la corrida en 0.65 ms.
        Por eso se reintenta, y si aun así falla solo se avisa: el estado sigue en memoria y el siguiente
        instante vuelve a intentarlo."""
        import shutil
        import tempfile
        local = os.path.join(tempfile.gettempdir(), "motor_" + os.path.basename(ruta))
        np.savez(local, **kw)
        tmp = os.path.join(os.path.dirname(ruta), "tmp_" + os.path.basename(ruta))
        for intento in range(6):
            try:
                shutil.copyfile(local, tmp)
                os.replace(tmp, ruta)
                break
            except OSError as e:
                print(f"  aviso: no se pudo guardar {os.path.basename(ruta)} (intento {intento + 1}/6): {e}",
                      flush=True)
                time.sleep(10 * (intento + 1))
        else:
            print(f"  AVISO: {os.path.basename(ruta)} no se guardó; la corrida sigue", flush=True)
        os.remove(local)

    if a.banco:
        U2, _ = s["avanzar"](Us, 0.0, 2)
        jax.block_until_ready(U2)
        t0 = time.time()
        U2, tt = s["avanzar"](Us, 0.0, a.banco)
        jax.block_until_ready(U2)
        seg = (time.time() - t0) / a.banco
        dt = float(tt) / a.banco
        print(f"  {seg:.3f} s/paso, dt = {dt * 1e9:.1f} ns  ->  {seg / dt * 1e-3 / 3600:.1f} h por ms simulado")
        print("  diag:", [round(float(v), 4) for v in s["diagnostico"](U2)], " descentrado [mm]:",
              round(float(desc(U2[1])), 3))
        return

    meta = dict(nt=a.nt, delta_min_mm=a.delta_min_mm, args=vars(a), gas=gas, halfcat=ax.HALFCAT,
                geometria=E.GEOMETRIA, t_cuna_ms=t_cuna)
    np.savez(os.path.join(a.salida, "malla.npz"), x_nodos=xn, r_nodos=rn, z_nodos=-xn, x_nodos_E=xE,
             r_nodos_E=rE, xc=geoI["xc"] * 1e3, rc=geoI["rc"] * 1e3, xc_E=geoE["xc"] * 1e3,
             rc_E=geoE["rc"] * 1e3, nr_sal=nr_sal, n_lab=n_lab, meta=json.dumps(meta, default=float))
    diag_f = os.path.join(a.salida, "diag.txt")
    if not a.continuar:
        for f in glob.glob(os.path.join(a.salida, "inst_*.npz")):
            os.remove(f)
        open(diag_f, "w").write("# t_ms mdot_in mdot_tobera F_N Pc_Pa M_lejos w_max descentrado_mm\n")
    n_inst = len(glob.glob(os.path.join(a.salida, "inst_*.npz")))
    proximo = n_inst * a.dt_guardar_ms * 1e-3
    t_ini = time.time()
    while True:
        if t >= proximo - 1e-12:
            WIs, WEs = np.asarray(s["prim"](Us[0])), np.asarray(s["prim"](Us[1]))
            guardar(os.path.join(a.salida, f"inst_{n_inst:04d}.npz"), t=t, W_I=WIs.astype(np.float32),
                     W_E=WEs.astype(np.float32))
            guardar(os.path.join(a.salida, "reinicio.npz"), t=t, UI=np.asarray(Us[0]), UE=np.asarray(Us[1]))
            d = [float(v) for v in s["diagnostico"](Us)] + [float(desc(Us[1]))]
            open(diag_f, "a").write(f"{t * 1e3:.4f} " + " ".join(f"{v:.6g}" for v in d) + "\n")
            print(f"  t = {t * 1e3:6.3f} ms  ṁ_tobera = {d[1]:.4f} kg/s  F = {d[2]:7.1f} N  Pc = {d[3] / PSI:6.1f} psi"
                  f"  M_lejos = {d[4]:.2f}  |w|máx = {d[5]:6.1f} m/s  descentrado = {d[6]:6.3f} mm"
                  f"  ({time.time() - t_ini:6.0f} s)", flush=True)
            n_inst += 1
            proximo += a.dt_guardar_ms * 1e-3
            if t >= a.t_fin_ms * 1e-3 - 1e-12:
                break
        Us, t = s["avanzar"](Us, t, 50)
        t = float(t)
        if not bool(finito(Us)):
            raise SystemExit(f"DIVERGIÓ en t = {t * 1e3:.4f} ms")
    print(f"Terminado: {n_inst} instantes en {a.salida} ({time.time() - t_ini:.0f} s)")


if __name__ == "__main__":
    main()
