"""
Transferencia de calor 2D axisimétrica (r, z) en cámara + tobera del Mojave Sphinx,
todo en acero inoxidable AISI 304 (la tobera se rellena: se ignora el inserto de garganta),
encendido de 7.5 s con gases a 2200 K.

GEOMETRÍA (de entradas.MOTOR; las medidas de abajo son las de la geometría "base"):  z = 0 en la unión cámara-tobera,
z > 0 hacia el inyector, z < 0 hacia la salida.
  Cámara:  r_i = 25.4, r_o = 38.1 mm, 0 < z < 111.25 (zona caliente); 111.25 < z < 133.35 es
           el alojamiento roscado del inyector (r = 31.88), en contacto con el inyector.
  Tobera:  convergente 45°  r 25.4 -> 12.7 mm  (z 0 -> -12.70)
           garganta recta   r = 12.7 mm        (z -12.70 -> -19.05)
           divergente 20°   r 12.7 -> 25.4 mm  (z -19.05 -> -53.94)   A_salida/A_garganta = 4
           exterior: brida r = 38.1 hasta z = -24.64, falda r = 31.75 con ranura para anillo
           de retención (r mín 26.17) entre z = -30.99 y -46.32.

------------------------------------------------------------------------------------------
ECUACIÓN (de dónde sale)
Balance de energía en un anillo de sección dr x dz alrededor del eje (volumen 2 pi r dr dz):
    rho c_p dT/dt = (1/r) d/dr(k r dT/dr) + d/dz(k dT/dz)
Es lo mismo que el caso 1D de la cámara (pared_camara_1d.py) más la conducción axial d/dz,
que ahora importa porque en la tobera la pared no es un tubo uniforme.

FORMA DÉBIL (lo que resuelve el método de elementos finitos): se multiplica por una función de
prueba v, se integra en el volumen (dV = 2 pi r dA) y se integra por partes el término de
conducción. Lo que queda en el borde es justamente el flujo de calor que entra por la superficie:
    int rho c_p (dT/dt) v r dA + int k grad T . grad v r dA = int_borde q_entrante v r ds
El factor r en todas las integrales es la 'huella' de la revolución alrededor del eje.

BORDES
  Lado gas (cámara + tobera):
    Caso A  T fija 2200 K                    (cota superior, no física: el 304 funde a ~1670 K)
    Caso B  q = h(z) (T_g - T),  h(z) por la correlación de Bartz (sigma = 1, Pc = 300 psi)
            h es proporcional a (A_garganta/A_local)^0.9: el flujo másico por unidad de área
            G = m_dot/A es máximo en la garganta, y en flujo turbulento h ~ G^0.8.
            Con (A_t/A) entrando por G^0.8 y por el diámetro^-0.2 queda el exponente 0.9.
  Exterior (aire): q = h_ext (T - T_amb) + eps sigma (T^4 - T_amb^4), con radiación linealizada.
  Alojamiento del inyector y cara superior: adiabático (contacto con el inyector, no modelado).
  Unión cámara-tobera: contacto perfecto (no hay resistencia de contacto).
------------------------------------------------------------------------------------------
"""
import json
import os
import sys
import time

import gmsh
import meshio
import numpy as np
from scipy.sparse.linalg import splu
from skfem import (Basis, BilinearForm, ElementTriP1, FacetBasis, LinearForm, MeshTri,
                   asm, condense)
from skfem.helpers import dot, grad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rutas import res  # noqa: E402
from pared_camara_1d import RHO, T_FUSION, h_bartz, k_304, cp_304  # noqa: E402
import entradas as E  # noqa: E402
_TE = E.TERMICO

SIGMA = 5.670374419e-8
MM = 1e-3

# ---------------------------------------------------------------- geometría (z, r) en mm
_M = E.MOTOR
Z_EXIT, Z_THR1, Z_THR0 = _M["z_salida"], _M["z_garganta_fin"], _M["z_garganta_ini"]
Z_CONV = _M["z_convergente"]
R_T, R_C, R_O = _M["r_garganta"], _M["r_camara"], _M["r_exterior_camara"]
CONTORNO = [tuple(p) for p in _M["contorno_acero"]]   # (z, r, etiqueta del segmento que EMPIEZA ahí)


def r_gas(z_mm):
    """Radio interior del lado gas en función de z (mm)."""
    z = np.asarray(z_mm, float)
    r = np.full_like(z, R_C)
    conv = (z < Z_CONV) & (z >= Z_THR0)
    r[conv] = R_T + (R_C - R_T) * (z[conv] - Z_THR0) / (Z_CONV - Z_THR0)       # 45°
    r[(z < Z_THR0) & (z >= Z_THR1)] = R_T
    div = z < Z_THR1
    r[div] = R_T + (R_C - R_T) * (Z_THR1 - z[div]) / (Z_THR1 - Z_EXIT)          # 20°
    return r


def mallar(archivo, h_fino=_TE["malla_h_fino_mm"], h_grueso=_TE["malla_h_grueso_mm"]):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("motor")
    pts = [gmsh.model.geo.addPoint(z, r, 0) for z, r, _ in CONTORNO]
    lineas, grupos = [], {"gas": [], "ext": [], "adiab": []}
    for i, (_, _, et) in enumerate(CONTORNO):
        l = gmsh.model.geo.addLine(pts[i], pts[(i + 1) % len(pts)])
        lineas.append(l)
        grupos[et].append(l)
    cl = gmsh.model.geo.addCurveLoop(lineas)
    s = gmsh.model.geo.addPlaneSurface([cl])
    gmsh.model.geo.synchronize()
    for nombre, ls in grupos.items():
        gmsh.model.addPhysicalGroup(1, ls, name=nombre)
    gmsh.model.addPhysicalGroup(2, [s], name="acero")
    # malla fina junto al lado gas (donde están los gradientes), gruesa lejos
    f = gmsh.model.mesh.field
    d = f.add("Distance"); f.setNumbers(d, "CurvesList", grupos["gas"]); f.setNumber(d, "Sampling", 400)
    th = f.add("Threshold"); f.setNumber(th, "InField", d)
    f.setNumber(th, "SizeMin", h_fino); f.setNumber(th, "SizeMax", h_grueso)
    f.setNumber(th, "DistMin", 1.0); f.setNumber(th, "DistMax", 10.0)
    f.setAsBackgroundMesh(th)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.model.mesh.generate(2)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)   # formato que entiende meshio
    gmsh.write(archivo)
    gmsh.finalize()


def ruta_malla():
    """Archivo de la malla del acero: uno por geometría, para que cambiar de geometría no pise el otro."""
    return res("camara_tobera.msh" if E.GEOMETRIA == "base" else f"camara_tobera_{E.GEOMETRIA}.msh")


def malla_acero():
    """Malla del acero de la geometría elegida; la genera si todavía no existe."""
    if not os.path.exists(ruta_malla()):
        mallar(ruta_malla())
    return cargar(ruta_malla())


def cargar(archivo):
    m = meshio.read(archivo)
    p = m.points[:, :2].T * MM                    # (z, r) en metros
    t = m.cells_dict["triangle"].T
    mesh = MeshTri(p, t)
    # etiquetar facetas de borde por grupo físico
    tags = {v[0]: k for k, v in m.field_data.items() if v[1] == 1}
    lin = m.cells_dict["line"]
    phys = m.cell_data_dict["gmsh:physical"]["line"]
    key = {tuple(sorted(e)): tags[g] for e, g in zip(lin, phys)}
    bf = mesh.boundary_facets()
    grupos = {"gas": [], "ext": [], "adiab": []}
    for fct in bf:
        e = tuple(sorted(mesh.facets[:, fct]))
        grupos[key[e]].append(fct)
    return mesh.with_boundaries({k: np.array(v) for k, v in grupos.items()})


# ---------------------------------------------------------------- formas (r = x[1])
@BilinearForm
def masa(u, v, w):
    return RHO * w.cp * u * v * w.x[1]


@BilinearForm
def rigidez(u, v, w):
    return w.k * dot(grad(u), grad(v)) * w.x[1]


@BilinearForm
def robin(u, v, w):
    return w.h * u * v * w.x[1]


@LinearForm
def robin_rhs(v, w):
    return w.h * w.Tref * v * w.x[1]


def simular(mesh, caso, pc_psi=_TE["Pc_casoB_psi"], t_fin=_TE["t_encendido_s"], dt=_TE["dt_2d_s"],
            T0=_TE["T_inicial"], T_gas=_TE["T_gas_supuesta"], h_ext=_TE["h_ext"], eps=_TE["eps_ext"],
            T_amb=_TE["T_amb"], guardar_cada=_TE["guardar_cada_s"]):
    basis = Basis(mesh, ElementTriP1())
    fb_gas = FacetBasis(mesh, ElementTriP1(), facets=mesh.boundaries["gas"])
    fb_ext = FacetBasis(mesh, ElementTriP1(), facets=mesh.boundaries["ext"])

    T = np.full(basis.N, T0)
    pc = pc_psi * 6894.76
    if caso == "B":
        z_q = fb_gas.global_coordinates().value[0] / MM          # z de los puntos de cuadratura
        A_ratio = (R_T / r_gas(z_q)) ** 2
        h_gas_q = h_bartz(pc, area_ratio=1.0) * A_ratio ** 0.9    # Bartz con área local
        R_gas = asm(robin, fb_gas, h=h_gas_q)
        F_gas = asm(robin_rhs, fb_gas, h=h_gas_q, Tref=T_gas)
    gas_dofs = basis.get_dofs(mesh.boundaries["gas"]).all()

    n = int(round(t_fin / dt))
    cada = int(round(guardar_cada / dt))
    tiempos, campos = [0.0], [T.copy()]
    for paso in range(1, n + 1):
        Tq = basis.interpolate(T)
        M = asm(masa, basis, cp=cp_304(Tq.value))
        K = asm(rigidez, basis, k=k_304(Tq.value))
        Te = fb_ext.interpolate(T).value
        h_tot = h_ext + eps * SIGMA * (Te ** 2 + T_amb ** 2) * (Te + T_amb)  # radiación linealizada
        A = M / dt + K + asm(robin, fb_ext, h=h_tot)
        b = M @ T / dt + asm(robin_rhs, fb_ext, h=h_tot, Tref=T_amb)
        if caso == "A":
            x = np.zeros(basis.N); x[gas_dofs] = T_gas
            Ac, bc, xc, I = condense(A, b, x=x, D=gas_dofs)
            x[I] = splu(Ac.tocsc()).solve(bc)
            T = x
        else:
            T = splu((A + R_gas).tocsc()).solve(b + F_gas)
        if paso % cada == 0:
            tiempos.append(paso * dt)
            campos.append(T.copy())
    return np.array(tiempos), np.array(campos)


if __name__ == "__main__":
    if E.GEOMETRIA != "base":
        raise SystemExit("Los casos A y B escriben archivos sin el nombre de la geometría: córrelos con la \"base\".")
    msh = ruta_malla()
    mallar(msh)
    mesh = cargar(msh)
    print(f"Malla: {mesh.p.shape[1]} nodos, {mesh.t.shape[1]} triángulos; "
          f"bordes gas/ext/adiab = {[len(mesh.boundaries[k]) for k in ('gas','ext','adiab')]}")

    # verificación de área: la del contorno poligonal (fórmula del lazo) vs. la malla
    zr = np.array([(z, r) for z, r, _ in CONTORNO])
    area_poli = 0.5 * abs(np.dot(zr[:, 0], np.roll(zr[:, 1], -1)) - np.dot(zr[:, 1], np.roll(zr[:, 0], -1)))
    p, t = mesh.p / MM, mesh.t
    area_malla = 0.5 * np.abs((p[0, t[1]] - p[0, t[0]]) * (p[1, t[2]] - p[1, t[0]])
                              - (p[0, t[2]] - p[0, t[0]]) * (p[1, t[1]] - p[1, t[0]])).sum()
    print(f"Área de la sección: polígono {area_poli:.2f} mm², malla {area_malla:.2f} mm²")

    pc_psi = _TE["Pc_casoB_psi"]
    print(f"h gas (Bartz, Pc={pc_psi:.0f} psi): cámara {h_bartz(pc_psi*6894.76):.0f}, "
          f"garganta {h_bartz(pc_psi*6894.76, area_ratio=1.0):.0f} W/m²K")

    meta = {"material": f"{E.MATERIAL['nombre']} (tobera sin inserto, todo inox)",
            "T_gas_K": _TE["T_gas_supuesta"], "t_fin_s": _TE["t_encendido_s"], "geometria": E.GEOMETRIA,
            "coordenadas": "points[0]=z (m, 0 en unión cámara-tobera, + hacia inyector), points[1]=r (m)",
            "Pc_psi_casoB": pc_psi, "h_ext": _TE["h_ext"], "eps_ext": _TE["eps_ext"], "contorno_mm": CONTORNO}
    for caso in ("A", "B"):
        t0 = time.time()
        tiempos, campos = simular(mesh, caso, pc_psi=pc_psi)
        np.savez_compressed(res(f"camara_tobera_2d_caso{caso}.npz"), points=mesh.p,
                            triangles=mesh.t, tiempos=tiempos, T=campos.astype(np.float32))
        ext = mesh.boundaries["ext"]
        ext_nodes = np.unique(mesh.facets[:, ext])
        gas_nodes = np.unique(mesh.facets[:, mesh.boundaries["gas"]])
        Tf = campos[-1]
        i_ext = ext_nodes[np.argmax(Tf[ext_nodes])]
        print(f"\nCaso {caso} ({time.time()-t0:.0f} s de cálculo)")
        print(f"  T máx lado gas a {_TE['t_encendido_s']:g} s:   {Tf[gas_nodes].max():7.0f} K")
        print(f"  T máx pared externa:      {Tf[i_ext]:7.0f} K  en z = {mesh.p[0, i_ext]/MM:6.1f} mm, r = {mesh.p[1, i_ext]/MM:.1f} mm")
        for nombre, zz in (("cámara media (z=55)", 55.0), ("brida tobera (z=-12)", -12.0),
                           ("falda, ranura (z=-31)", -31.0), ("salida (z=-50)", -50.0)):
            cand = ext_nodes[np.abs(mesh.p[0, ext_nodes] / MM - zz) < 1.0]
            print(f"  T pared externa, {nombre:24s}: {Tf[cand].max():7.0f} K")
        meta[f"caso{caso}"] = f"pared interna fija {_TE['T_gas_supuesta']:.0f} K" if caso == "A" else f"gas {_TE['T_gas_supuesta']:.0f} K + Bartz Pc={pc_psi:.0f} psi"
    with open(res("camara_tobera_2d.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("\nDatos guardados en resultados/ (campo T completo cada 0.05 s, para el video)")
