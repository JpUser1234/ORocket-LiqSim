"""Lo que la ventana necesita del térmico (src/sim/termico_general.py): la superficie con su temperatura y los cortes."""
import base64
import io
import json

import numpy as np

_CACHE = {}
CMAP = "inferno"


def _lut():
    import matplotlib
    return (matplotlib.colormaps[CMAP](np.linspace(0.06, 1.0, 256))[:, :3] * 255).astype(np.uint8)


def b64(a, tipo):
    return base64.b64encode(np.ascontiguousarray(a).astype(tipo).tobytes()).decode()


def _malla(carpeta):
    """malla_solido.npz con lo derivado: a qué cara o celda le toca cada vértice, y el índice de celda por vóxel."""
    f = carpeta / "malla_solido.npz"
    clave = (str(f), f.stat().st_mtime_ns)
    if _CACHE.get("clave") != clave:
        from scipy.spatial import cKDTree
        D = np.load(f)
        M = {k: D[k] for k in ("lo", "h", "n", "ijk", "f_c", "f_e", "f_n", "f_a", "f_d", "v_pos", "v_idx", "v_cuerpo", "cuerpo")}
        h = float(M["h"])
        xf = M["lo"] + (M["ijk"][M["f_c"]] + 0.5) * h + 0.5 * h * M["f_e"]
        v = M["v_pos"]
        # normal de cada vértice: junto a una pared delgada, la cara más cercana a secas puede ser la del otro lado
        P = v[M["v_idx"]]
        nt = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        d, j = cKDTree(xf).query(v, k=6, workers=-1)
        # sin orientación fiable de los triángulos, se comparan solo direcciones
        nv = np.zeros_like(v, float)
        for k in range(3):
            np.add.at(nv, M["v_idx"][:, k], nt)
        nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-12)
        pena = d + h * (1 - np.abs((M["f_n"][j] * nv[:, None]).sum(-1)))
        M["v_cara"] = j[np.arange(len(v)), pena.argmin(1)].astype(np.int32)
        M["v_junta"] = d[:, 0] > 1.6 * h                      # superficie entre piezas: no hay cara expuesta cerca
        _, M["v_celda"] = cKDTree(M["lo"] + (M["ijk"] + 0.5) * h).query(v, workers=-1)
        idx = np.full(M["n"], -1, np.int32)
        idx[tuple(M["ijk"].T)] = np.arange(len(M["ijk"]))
        M["idx"] = idx
        _CACHE.update(clave=clave, M=M)
    return _CACHE["M"]


def serie(carpeta):
    return json.loads((carpeta / "termico" / "serie.json").read_text())


def _escala(J):
    hi = max([v for y in J["serie"]["cuerpos"] for v in y if v is not None] + [J["info"]["opciones"]["T_ini"] + 50])
    return float(J["info"]["opciones"]["T_ini"]), float(np.ceil(hi / 50) * 50)


def superficie(carpeta):
    M, J = _malla(carpeta), serie(carpeta)
    v = M["v_pos"]
    lo, hi = _escala(J)
    return dict(pos=b64(v, "<f4"), idx=b64(M["v_idx"], "<u4"), nv=len(v), nt=len(M["v_idx"]), lut=b64(_lut(), "u1"), escala=[lo, hi],
                bbox=[*map(float, v.min(0)), *map(float, v.max(0))])


def temperaturas(carpeta, n):
    """T de cada vértice en el cuadro n: byte 0–255 dentro de la escala de la corrida."""
    M, J = _malla(carpeta), serie(carpeta)
    D = np.load(carpeta / "termico" / "campos" / f"f_{int(n):04d}.npz")
    T = np.where(M["v_junta"], D["T"][M["v_celda"]], D["Ts"][M["v_cara"]]) / 10.0
    lo, hi = _escala(J)
    return dict(t=float(D["t"]), T=b64(np.clip((T - lo) / (hi - lo) * 255, 0, 255), "u1"), escala=[lo, hi])


def corte(carpeta, n, o, a, u, s0, s1, q0, q1, px=900):
    """PNG del plano o + s·a + q·u: la temperatura del metal, transparente donde no hay. Fila de arriba: q1."""
    from PIL import Image
    M, J = _malla(carpeta), serie(carpeta)
    D = np.load(carpeta / "termico" / "campos" / f"f_{int(n):04d}.npz")
    W = int(px)
    H = int(np.clip(round(W * (q1 - q0) / max(s1 - s0, 1e-9)), 8, 2 * W))
    s = s0 + (np.arange(W) + 0.5) / W * (s1 - s0)
    q = q1 - (np.arange(H) + 0.5) / H * (q1 - q0)
    P = np.asarray(o, float) + s[None, :, None] * np.asarray(a, float) + q[:, None, None] * np.asarray(u, float)
    i = np.floor((P - M["lo"]) / float(M["h"])).astype(int)
    ok = ((i >= 0) & (i < M["n"])).all(-1)
    i = np.where(ok[..., None], i, 0)
    c = np.where(ok, M["idx"][i[..., 0], i[..., 1], i[..., 2]], -1)
    lo, hi = _escala(J)
    img = np.zeros((H, W, 4), np.uint8)
    m = c >= 0
    img[m, :3] = _lut()[np.clip((D["T"][c[m]] / 10.0 - lo) / (hi - lo) * 255, 0, 255).astype(int)]
    img[m, 3] = 255
    b = io.BytesIO()
    Image.fromarray(img, "RGBA").save(b, "PNG")
    return b.getvalue()
