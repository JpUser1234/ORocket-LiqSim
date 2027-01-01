"""VARIABLES DE ENTRADA del proyecto, en un solo lugar.

Todos los scripts (src/sim/ y src/combustion/) leen de aquí la geometría, el propelente, las condiciones de
operación, el material y las opciones numéricas y de render. Para simular otro motor o cambiar un
supuesto se edita este archivo, no los scripts.

Es el primer paso hacia un programa más completo (importar geometría, recibir parámetros, generar los
renders). Por eso todo va agrupado en diccionarios con nombre y unidades explícitas: más adelante se
pueden llenar desde un archivo de configuración, un STEP o una interfaz, sin tocar los solvers.

Convenciones: longitudes en mm salvo que diga otra cosa; z = 0 en la unión cámara-tobera, z > 0 hacia el
inyector y z < 0 hacia la salida; los solvers de fluidos usan x = −z.
"""
import json
import os

# ================================================================= motor (geometría axisimétrica)
# Hay dos geometrías del mismo motor. Se elige aquí, o para una sola corrida con la variable de entorno
# MOTOR_GEOMETRIA (p. ej.  MOTOR_GEOMETRIA=step python cfd_axi.py ...):
#   "base"  la simplificada con la que se hicieron TODOS los resultados guardados hasta el 2026-12-25
#           (chorro 2D, cuña, vuelta de 360° y casos térmicos).
#   "step"  la que sale de ensamblar los STEP (src/geometry/leer_step.py → results/geometria_step.json).
# Medido con las dos (docs/NOTAS_TECNICAS.md §2): ṁ, empuje y T de la pared cambian menos del 1 %. Por eso sigue la "base".
# Los solvers y el térmico comprueban que el estado del que parten tenga la misma geometría, y se detienen si no.
GEOMETRIA = os.environ.get("MOTOR_GEOMETRIA", "base")

_MOTOR_BASE = dict(
    nombre="Mojave Sphinx",
    # perfil interior (lado gas): cámara cilíndrica, convergente cónico de 45°, garganta recta, divergente de 20°
    z_inyector=111.252,       # cara del inyector
    z_convergente=0.0,        # donde la cámara cilíndrica termina y empieza el cono de 45°
    z_garganta_ini=-12.70,    # fin del convergente / inicio de la garganta recta
    z_garganta_fin=-19.05,    # fin de la garganta / inicio del divergente
    z_salida=-53.943,         # plano de salida
    r_garganta=12.7,          # 1" de diámetro
    r_camara=25.4,            # 2" de diámetro (también es el radio de salida)
    r_exterior_camara=38.1,   # pared externa de la cámara y de la brida de la tobera
    r_labio=31.75,            # radio exterior de la cara de salida de la tobera (anillo de salida)
    # contorno completo del acero para el modelo térmico: (z, r, etiqueta del segmento que EMPIEZA ahí)
    #   gas = lado caliente, ext = aire exterior, adiab = adiabático (alojamiento del inyector)
    contorno_acero=[
        (-53.943, 25.4, "gas"),       # borde interno de la salida
        (-19.05, 12.7, "gas"),        # fin de garganta (inicio divergente)
        (-12.70, 12.7, "gas"),        # inicio de garganta
        (0.0, 25.4, "gas"),           # unión con la cámara
        (111.252, 25.4, "adiab"),     # fin del diámetro 50.8 / inicio alojamiento inyector
        (111.252, 31.877, "adiab"),
        (133.35, 31.877, "adiab"),    # cara superior de la cámara
        (133.35, 38.1, "ext"),        # pared externa de la cámara y brida de la tobera
        (-24.638, 38.1, "ext"),
        (-24.638, 31.75, "ext"),
        (-30.988, 31.75, "ext"),      # ranura del anillo de retención
        (-30.988, 26.169, "ext"),
        (-46.323, 31.75, "ext"),
        (-53.943, 31.75, "ext"),      # cara de salida (anillo) -> vuelve al primer punto
    ],
)


def _motor_step(base, dz_tobera=-0.762, z_inyector=116.967):
    """La geometría de los STEP ensamblados. Difiere de la base en dos cosas:

    1. La tobera entera está 0.762 mm (0.030") más lejos. Su borde exterior tiene un reborde que apoya en el
       tubo (z = 0), y la cara interior queda hundida 0.762 mm: es el sitio de la junta. Se corren esos
       0.762 mm todos los puntos de la tobera (z < 0 y el inicio del cono).
    2. La cara del inyector está en z = 116.967 y no en 111.252. En 111.252 está el escalón del tubo donde
       apoya la falda del inyector; la falda tiene el mismo Ø50.8 que la cámara y 5.715 mm de largo, así que
       el gas llega hasta el fondo. El acero del tubo sí termina en 111.252: por eso el contorno térmico no
       cambia ahí (la falda es del inyector, que no se modela).

    Se deja fuera: el bolsillo de 0.92 × 0.9 mm entre la tobera y el inserto (z ≈ −7.8 mm; menos de dos celdas
    de la malla) y el corrimiento de 0.03 mm del inserto respecto a la tobera."""
    m = dict(base)
    for k in ("z_convergente", "z_garganta_ini", "z_garganta_fin", "z_salida"):
        m[k] = round(base[k] + dz_tobera, 6)
    m["z_inyector"] = z_inyector
    corre = lambda z: round(z + dz_tobera, 6) if z < 1e-9 else z
    m["contorno_acero"] = [(corre(z), r, et) for z, r, et in base["contorno_acero"]]
    return m


MOTORES = {"base": _MOTOR_BASE, "step": _motor_step(_MOTOR_BASE)}
if GEOMETRIA not in MOTORES:
    raise SystemExit(f"GEOMETRIA = {GEOMETRIA!r}: las opciones son {', '.join(MOTORES)}")
MOTOR = MOTORES[GEOMETRIA]

# puntos de la pared que se siguen en el tiempo en las figuras y videos térmicos: nombre -> (z, r) en mm
PUNTOS_PARED = {
    "garganta, lado gas": (0.5 * (MOTOR["z_garganta_ini"] + MOTOR["z_garganta_fin"]), MOTOR["r_garganta"]),
    "cámara, lado gas (z=55)": (55.0, MOTOR["r_camara"]),
    "cámara, exterior (z=55)": (55.0, MOTOR["r_exterior_camara"]),
    "falda, fondo ranura": min(((z, r) for z, r, et in MOTOR["contorno_acero"] if et == "ext"), key=lambda p: p[1]),
    "salida, exterior": (-50.0, MOTOR["r_labio"]),
    "brida tobera, exterior": (-12.0, MOTOR["r_exterior_camara"]),
}

# ================================================================= propelente y operación (HalfCatSim)
OPERACION = dict(
    archivo="HalfCatSim_v1.3.8_MojaveSphinx - R01.xlsx",
    combustible="E85", oxidante="N2O",
    Pc_psi=255.46068154902824,        # O3: presión de estancamiento en la cara del inyector
    p_amb_psi=13.664425946842902,     # C10
    altitud_ft=2000.0,                # C9 (T ambiente: atmósfera estándar)
    mdot_kg_s=1.1285503672761221,     # O8 (solo referencia)
    OF_halfcat=2.100451940342425,     # O7 (solo referencia)
    eta_cstar=0.6,                    # C30 (solo referencia)
    garganta_in=1.0, salida_in=2.0, camara_in=2.0, L_camara_in=5.0,
    OF=2.0,                           # O/F impuesta en la cara del inyector (simulación)
    T_inyeccion_K=300.0,              # T de los vapores de reactivos que entran
    tau_combustion_ms=0.3,            # tiempo característico de combustión
)

PROPELENTE = dict(
    T_N2O_F=48.0,                     # temperatura del tanque en HalfCatSim
    hvap_N2O_J_kg=208.3e3,            # H_g − H_l a 48 °F (hoja N2O de HalfCatSim)
    hvap_etanol_J_mol=42.32e3,
    hvap_isooctano_J_mol=35.14e3,
    E85_frac_vol_etanol=0.85,         # E85 modelado como etanol + isooctano (gasolina)
    E85_frac_vol_isooctano=0.15,
    rho_etanol=789.0, rho_isooctano=692.0,
)

AIRE = dict(cp=1005.0, R=287.05)

# ================================================================= material de la pared
# Tablas k(T) y cp(T): Incropera, Tabla A.1 (los mismos valores en Çengel, Tabla A-3). Entre puntos se interpola y fuera de la
# tabla se queda el último valor. T_resistencia es orientativa: por encima queda poca resistencia mecánica, y no la fija ninguna norma aquí.
_INC = "Incropera, Fundamentals of Heat and Mass Transfer, Tabla A.1"
# L_fusion (calor latente): 304 y latón, base de datos MakeItFrom; 316, el del 304 (su entalpía casi no se distingue); los demás, el del metal puro que
# los forma (Fe 13.8, Ni 17.5, Cu 13.3 y Al 10.7 kJ/mol entre su masa molar). El cobre puro funde a una sola temperatura: se le dan 4 K de ancho.
MATERIALES = dict(
    AISI_304=dict(
        nombre="AISI 304", fuente=_INC,
        T_tabla=[300, 400, 600, 800, 1000, 1200, 1500],        # K
        k_tabla=[14.9, 16.6, 19.8, 22.6, 25.4, 28.0, 31.7],     # W/mK
        cp_tabla=[477, 515, 557, 582, 611, 640, 682],           # J/kgK
        rho=7900.0,                                             # kg/m3
        T_solidus=1670.0, T_liquidus=1727.0,                    # K: empieza y termina de fundir
        L_fusion=290e3,                                         # J/kg
        T_resistencia=1273.0,                                   # K (1000 °C): conserva poca resistencia
    ),
    AISI_316=dict(nombre="AISI 316", fuente=_INC, T_tabla=[300, 400, 600, 800, 1000], k_tabla=[13.4, 15.2, 18.3, 21.3, 24.2],
                  cp_tabla=[468, 504, 550, 576, 602], rho=8238.0, T_solidus=1648.0, T_liquidus=1673.0, L_fusion=290e3, T_resistencia=1273.0),
    AISI_1010=dict(nombre="Acero al carbono AISI 1010", fuente=_INC, T_tabla=[300, 400, 600, 800, 1000], k_tabla=[63.9, 58.7, 48.8, 39.2, 31.3],
                   cp_tabla=[434, 487, 559, 685, 1168], rho=7832.0, T_solidus=1750.0, T_liquidus=1800.0, L_fusion=247e3, T_resistencia=810.0),
    INCONEL_X750=dict(nombre="Inconel X-750", fuente=_INC, T_tabla=[300, 400, 600, 800, 1000], k_tabla=[11.7, 13.5, 17.0, 20.5, 24.0],
                      cp_tabla=[439, 473, 510, 546, 626], rho=8510.0, T_solidus=1665.0, T_liquidus=1700.0, L_fusion=298e3, T_resistencia=1090.0),
    COBRE=dict(nombre="Cobre puro", fuente=_INC, T_tabla=[300, 400, 600, 800, 1000], k_tabla=[401, 393, 379, 366, 352],
               cp_tabla=[385, 397, 417, 433, 451], rho=8933.0, T_solidus=1358.0, T_liquidus=1362.0, L_fusion=209e3, T_resistencia=600.0),
    LATON=dict(nombre="Latón 70/30", fuente=_INC, T_tabla=[300, 400, 600], k_tabla=[110, 137, 149], cp_tabla=[380, 395, 425],
               rho=8530.0, T_solidus=1188.0, T_liquidus=1228.0, L_fusion=180e3, T_resistencia=520.0),
    AL_2024=dict(nombre="Aluminio 2024-T6", fuente=_INC, T_tabla=[300, 400, 600], k_tabla=[177, 186, 186], cp_tabla=[875, 925, 1042],
                 rho=2770.0, T_solidus=775.0, T_liquidus=911.0, L_fusion=397e3, T_resistencia=450.0),
    AL_6061=dict(nombre="Aluminio 6061-T6", fuente="hoja de datos ASM (k y cp a temperatura ambiente, tomados constantes)", T_tabla=[300, 800],
                 k_tabla=[167, 167], cp_tabla=[896, 896], rho=2700.0, T_solidus=855.0, T_liquidus=925.0, L_fusion=397e3, T_resistencia=450.0),
)
MATERIAL = MATERIALES["AISI_304"]          # el de los modelos de perfil (carpeta src/sim/) y el que se usa si un cuerpo no tiene otro

# ================================================================= modelo térmico de la pared
TERMICO = dict(
    t_encendido_s=7.5,
    T_inicial=300.0,
    h_ext=10.0,                # W/m²K, convección natural exterior
    eps_ext=0.4,               # emisividad exterior del acero
    T_amb=300.0,
    guardar_cada_s=0.05,
    dt_2d_s=0.01,              # FEM 2D (casos A, B y C)
    dt_1d_s=1e-3, N_1d=200,    # modelo 1D radial
    malla_h_fino_mm=0.35, malla_h_grueso_mm=1.5,
    # casos A y B (supuestos iniciales, sin CFD)
    T_gas_supuesta=2200.0,
    Pc_casoB_psi=300.0,
    Pc_barrido_1d_psi=(200, 300, 500),
    # térmico de la geometría importada (src/sim/termico_general.py)
    h_vox_mm=1.0,              # lado de los vóxeles del sólido
    t_total_s=20.0,            # se sigue calculando tras el apagado: la superficie se enfría y el calor llega al exterior
    n_cuadros=80,
    # caso C (gas del CFD): ventana de promedio de las condiciones junto a la pared
    t_promedio_pared_ms=0.5,
)

# barrido de sensibilidad del caso C: (nombre, h×, O/F junto a la pared, emisividad del gas)
SENSIBILIDAD = dict(
    t_fin_s=20.0,
    casos=[
        ("nominal", 1.0, 2.0, 0.0),
        ("h × 0.7", 0.7, 2.0, 0.0),
        ("h × 1.3", 1.3, 2.0, 0.0),
        ("O/F pared 2.5", 1.0, 2.5, 0.0),
        ("O/F pared 3.0", 1.0, 3.0, 0.0),
        ("radiación ε = 0.2", 1.0, 2.0, 0.2),
        ("pesimista: h×1.3 + O/F 2.5 + rad.", 1.3, 2.5, 0.2),
        ("peor: h×1.3 + O/F 3.0 + rad.", 1.3, 3.0, 0.2),
    ],
)

# ================================================================= CFD
CFD = dict(
    # malla del bloque interior (cámara + tobera)
    h_mm=0.5, nr=40,
    # dominio exterior del chorro 2D
    pluma_largo_mm=800.0, pluma_r_mm=400.0,
    cfl=0.4,
    t_fin_2d_ms=6.0, dt_guardar_2d_ms=0.05,
    # 3D y cuña: guardar en cada cuadro el gas de todas las celdas (≈5 bytes por celda), y no solo los cortes. Hace falta para girar el corte
    volumen_por_cuadro=True,
    volumen_tipo="compacto",     # redondeado a pasos más finos que un color (src/combustion/cuadros.py) | "float16": 3 veces más disco | "float32": 8 veces
)

# ---------------------------------------------------------------- refrigeración (src/sim/refrigeracion.py)
# Balance a lo largo de cada canal marcado a mano en el programa. Propiedades: src/combustion/refrigerantes.npz.
REFRIGERACION = dict(
    liquido="C2H5OH",
    T_entrada_K=298.0,
    p_entrada_psi=500.0,
    rugosidad_um=6.0,          # altura de las asperezas: 1.5 tubo estirado · 6 maquinado fino · 45 acero comercial · 10 a 30 impreso en metal
    celdas_paso=8,             # celdas a través del canal, para sacar su sección y su recorrido
    max_celdas=4e5,
    estaciones=(24, 100),      # tramos en que se corta el canal: el mínimo y el máximo
    sigue_apagado=False,       # ¿sigue pasando líquido después del apagado?
)

# Malla 3D adaptativa (src/app/mallador_arbol.py): cubos finos en los conductos y gruesos donde hay espacio.
MALLA_ADAPTATIVA = dict(
    celdas_paso=8,            # celdas a través de cada conducto: lado = ancho del conducto / celdas_paso
    finos=2,                  # el lado más chico permitido es h / 2^finos (h: lado en la cámara)
    gruesos=2,                # el lado más grande, en la pluma, es h·2^gruesos
    cortar=True,              # recortar con la pared del CAD las celdas que toca; False: dejarlas enteras, en escalera (le quita el giro al gas)
    crece=0.25,               # cuánto crece el lado por cada mm que se aleja de lo fino (0.25: unas 4 celdas de cada tamaño)
    # la malla sigue al flujo durante la corrida (src/combustion/cfd_arbol.py, Adaptador)
    seguir_niveles=1,         # se parte, donde haga falta, hasta h / 2^seguir_niveles
    seguir_cada=100,          # pasos entre una revisión de la malla y la siguiente
    seguir_umbral=0.12,       # salto relativo de una vecina a la de enfrente (ρ, p o mezcla) que parte una celda; se junta por debajo de un cuarto
    seguir_capas=1,           # celdas de resguardo alrededor de cada salto
    seguir_max=3e6,           # tope de celdas: si no caben, primero los saltos más grandes
    tol_garganta=0.02,        # si el área de la garganta en la malla se aparta más que esto de la del CAD, esa zona se rehace con celdas más finas
    holgura_celdas=2.0,       # un hueco más angosto que esto × el lado mínimo se cierra: no hay celdas para calcular lo que pasa ahí
)
CUNA = dict(          # 3D en cuña periódica
    theta_deg=30.0, nt=8, jm=10,
    largo_mm=450.0, r_lejos_mm=200.0,
    perturbacion=0.01,
    t_fin_ms=6.0, dt_guardar_ms=0.02,
)

VUELTA = dict(        # 3D en vuelta completa (360°)
    nt=48, delta_min_mm=0.635,
    largo_mm=450.0, r_lejos_mm=200.0,
    perturbacion=0.02, modos=(1, 2, 3, 4),
    t_fin_ms=2.0, dt_guardar_ms=0.025,
)

# ================================================================= líquidos de inyección (src/combustion/gotas.py)
# Lo que hace falta de cada propelente para inyectarlo líquido y verlo evaporarse. La clave es la especie de su vapor.
#   Tn, Tc, pc   ebullición a 1 atm y punto crítico
#   C            tercera constante de la presión de vapor ln p = A − B/(T + C); A y B salen de que la curva pase por (Tn, 1 atm) y (Tc, pc)
#   TL, L        calor latente L a la temperatura TL, que es la de ebullición a unos 17 bar: ahí se evaporan las gotas, no a 1 atm
#   cl           calor específico medio del líquido entre T0 y TL
#   T0, rho, sigma   densidad y tensión superficial a T0 (a otra T se corrigen: las dos se anulan en el punto crítico)
_CP = "CoolProp 7 (ecuaciones de estado de referencia)"
LIQUIDOS = {
    "N2O": dict(nombre="N₂O", Tn=184.68, Tc=309.52, pc=72.45e5, C=-7.9, TL=252.5, L=278e3, cl=2142.0, T0=282.04, rho=859.0, sigma=0.0038, fuente=_CP),
    "C2H5OH": dict(nombre="etanol", Tn=351.57, Tc=514.71, pc=62.68e5, C=-52.6, TL=447.7, L=608e3, cl=3210.0, T0=298.15, rho=787.0, sigma=0.0219, fuente=_CP),
    "O2": dict(nombre="oxígeno", Tn=90.19, Tc=154.60, pc=50.46e5, C=1.1, TL=130.1, L=153e3, cl=1830.0, T0=90.17, rho=1145.0, sigma=0.0132, fuente=_CP),
    "H2": dict(nombre="hidrógeno", Tn=20.37, Tc=33.14, pc=12.96e5, C=6.9, TL=29.8, L=308e3, cl=12665.0, T0=20.27, rho=73.0, sigma=0.0019, fuente=_CP),
    "CH4": dict(nombre="metano", Tn=111.67, Tc=190.56, pc=45.99e5, C=3.4, TL=162.5, L=360e3, cl=3807.0, T0=111.60, rho=424.0, sigma=0.0129, fuente=_CP),
    "CH3OH": dict(nombre="metanol", Tn=337.63, Tc=513.38, pc=82.16e5, C=-29.6, TL=433.2, L=818e3, cl=3140.0, T0=298.15, rho=788.0, sigma=0.0221, fuente=_CP),
    "H2O": dict(nombre="agua", Tn=373.12, Tc=647.10, pc=220.64e5, C=-37.2, TL=479.2, L=1916e3, cl=4271.0, T0=298.15, rho=998.0, sigma=0.0721, fuente=_CP),
    "C3H8": dict(nombre="propano", Tn=231.04, Tc=369.89, pc=42.51e5, C=-9.1, TL=324.4, L=282e3, cl=2557.0, T0=231.0, rho=583.0, sigma=0.0157, fuente=_CP),
    "C4H10,n-butane": dict(nombre="butano", Tn=272.66, Tc=425.13, pc=37.96e5, C=-12.8, TL=380.6, L=243e3, cl=2647.0, T0=272.0, rho=604.0, sigma=0.0149, fuente=_CP),
    "C2H6": dict(nombre="etano", Tn=184.57, Tc=305.32, pc=48.72e5, C=-3.8, TL=261.1, L=342e3, cl=2697.0, T0=184.0, rho=546.0, sigma=0.0163, fuente=_CP),
    "C7H8": dict(nombre="tolueno", Tn=383.75, Tc=591.75, pc=41.26e5, C=-41.9, TL=526.7, L=228e3, cl=2133.0, T0=298.15, rho=864.0, sigma=0.0279, fuente=_CP),
    "Jet-A(g)": dict(nombre="queroseno (como n-dodecano)", Tn=489.44, Tc=658.10, pc=18.18e5, C=-77.3, TL=620.7, L=136e3, cl=2856.0, T0=298.15, rho=747.0, sigma=0.0249, fuente=_CP),
    "C8H18,isooctane": dict(nombre="isooctano", Tn=372.36, Tc=543.9, pc=25.7e5, C=-52.4, TL=512.0, L=142e3, cl=2450.0, T0=298.15, rho=688.0, sigma=0.0182,
                            fuente="valores de tabla (NIST, ecuación de Antoine); L llevado de Tn a TL con la regla de Watson"),
}
GOTAS = dict(
    parcelas=30000,           # paquetes de gotas iguales que se siguen a la vez
    vida_ms=3.0,              # tiempo de vuelo para el que alcanza ese número; si viven más, cada paquete nuevo lleva más gotas
    lote=8,                   # paquetes por entrada en cada inyección
    Cd=0.65,                  # coeficiente de descarga del orificio
    cono_deg=12.0,            # semiángulo con que se abre el chorro al salir
    lamina_mm=0.0,            # grosor de la lámina pegada a la pared de afuera, en un inyector con giro; 0 = sale por toda la cara
    n_rr=3.0,                 # dispersión de tamaños (Rosin–Rammler): más alto, gotas más parecidas entre sí
    d32_um=(10.0, 200.0),     # límites del tamaño estimado cuando no se escribe uno
)

# ================================================================= render 3D
# Corridas en una GPU alquilada (Modal) desde la ventana Ejecutar. Modal cobra por segundo la GPU, los núcleos y la memoria.
REMOTO = dict(
    gpu="A100-40GB",          # la que aparece elegida
    tope_usd=1.0,             # gasto máximo por corrida que aparece escrito; el contenedor se detiene al llegar
    nucleos=2.0, memoria_gb=16,          # lo que se reserva junto a la GPU
    banco_pasos=30,           # pasos de la medida de velocidad
)

RENDER = dict(
    r_vista_mm=100.0,          # radio del chorro que se dibuja
    angulo_corte_deg=90.0,     # se quita este sector para ver el interior
    fps=30,
    resolucion=(1920, 1080),
    cuadros_por_instante_acto1=3,
    T_acero_escala=(300.0, 1500.0),
    mach_escala=(0.0, 4.0),
    giro_escala=(-50.0, 50.0),  # velocidad de giro alrededor del eje (m/s): el signo dice hacia qué lado
    # escalas de color de los videos de la vuelta completa: (mínimo, máximo) de cada campo del gas
    escalas_vuelta=dict(mach=(0.0, 4.0), T=(300.0, 2000.0), p=(1e4, 2e6)),     # -, K, Pa (p en escala log)
)

# El gas en volumen del visor 3D (src/app/gas_vista.py). Lo frío, lento o sin reaccionar se ve transparente: por debajo de «calma» no se ve
# nada, y desde ahí se va haciendo visible a lo largo de la fracción «rampa» del resto de la escala.
VISOR_3D = dict(
    voxeles=4_000_000,         # puntos de la rejilla en que se lee cada cuadro
    voxeles_movil=1_500_000,   # lo mismo si la malla cambia en cada cuadro: hay que volver a buscar las celdas
    rampa=0.45,
    # T: K · p: fracción de la presión ambiente, hacia arriba o hacia abajo · M: Mach · Y: fracción de productos · G: m/s
    calma=dict(T=330.0, p=0.05, M=0.1, Y=0.02, G=1.0),
    espesor=3.0,               # espesor óptico de una columna de gas del todo visible, tan ancha como la salida: 3 → deja pasar e⁻³ = 5 %
)

# ================================================================= radiación del gas a la pared (térmico)
RADIACION = dict(
    modelo="leckner",          # "ninguna" | "gris" | "leckner" (bandas de H2O y CO2, src/sim/radiacion_gas.py)
    eps_gris=0.15,             # modelo "gris": ε efectiva gas–pared, q = ε σ (Tg⁴ − Tw⁴)
    eps_pared=0.8,             # modelo "leckner": emisividad de la pared interior (acero oxidado ~0.7–0.85)
    C_Lm=0.9,                  # longitud media de haz L_m = 3.6·V/A = 0.9·D en un tramo cilíndrico
)

# ================================================================= química: presets de reacción (UI → pop-up "Reacción")
# Cada componente: formula (átomos), frac_masa dentro de su lado, fase, T de entrada [K] y su entalpía:
#   nasa7 = [especie de src/combustion/termo_nasa7.json, T, calor latente J/mol] (gas ideal − latente), o
#   h_J_mol = entalpía absoluta tal como entra (escala NASA/CEA: elementos a 298.15 K = 0).
#   vapor   = especie cuyo cp usa el CFD (termo_nasa7.json o propelentes.json); si falta, la de nasa7.
# Las reacciones hechas desde la interfaz se guardan en reacciones_usuario.json y se suman aquí abajo.
_Y_ETANOL_E85 = (PROPELENTE["E85_frac_vol_etanol"] * PROPELENTE["rho_etanol"]
                 / (PROPELENTE["E85_frac_vol_etanol"] * PROPELENTE["rho_etanol"]
                    + PROPELENTE["E85_frac_vol_isooctano"] * PROPELENTE["rho_isooctano"]))
_T_N2O_K = (PROPELENTE["T_N2O_F"] - 32) / 1.8 + 273.15
_N2O_LIQ = dict(nombre="Óxido nitroso", formula={"N": 2, "O": 1}, frac_masa=1.0, fase="líquido saturado",
                T_K=_T_N2O_K, nasa7=["N2O", _T_N2O_K, PROPELENTE["hvap_N2O_J_kg"] * 44.013e-3],
                fuente="h_vap: hoja N2O de HalfCatSim")
REACCIONES = dict(
    activa="E85_N2O",
    Pc_psi=OPERACION["Pc_psi"], eps_tobera=4.0,
    presets=dict(
        E85_N2O=dict(
            nombre="E85 + N₂O", etiqueta="Mojave Sphinx · HalfCatSim", OF=OPERACION["OF"],
            OF_barrido=[1.5, 2.0, 2.6, 3.0, 4.0, 5.0, 6.0],
            oxidante=[_N2O_LIQ],
            combustible=[
                dict(nombre="Etanol", formula={"C": 2, "H": 6, "O": 1}, frac_masa=_Y_ETANOL_E85, fase="líquido",
                     T_K=298.15, nasa7=["C2H5OH", 298.15, PROPELENTE["hvap_etanol_J_mol"]], fuente="h_vap: NIST"),
                dict(nombre="Isooctano (gasolina)", formula={"C": 8, "H": 18}, frac_masa=1 - _Y_ETANOL_E85, fase="líquido",
                     T_K=298.15, nasa7=["C8H18,isooctane", 298.15, PROPELENTE["hvap_isooctano_J_mol"]], fuente="h_vap: NIST")]),
        ETANOL_N2O=dict(
            nombre="Etanol + N₂O", etiqueta="etanol puro", OF=4.0,
            OF_barrido=[2.0, 3.0, 4.0, 5.0, 5.7, 7.0],
            oxidante=[_N2O_LIQ],
            combustible=[dict(nombre="Etanol", formula={"C": 2, "H": 6, "O": 1}, frac_masa=1.0, fase="líquido",
                              T_K=298.15, nasa7=["C2H5OH", 298.15, PROPELENTE["hvap_etanol_J_mol"]], fuente="h_vap: NIST")]),
        JETA_GOX=dict(
            nombre="Jet-A + O₂ (gas)", etiqueta="queroseno / oxígeno gaseoso", OF=2.3,
            OF_barrido=[1.6, 2.0, 2.3, 2.6, 3.0, 3.4],
            oxidante=[dict(nombre="Oxígeno gaseoso", formula={"O": 2}, frac_masa=1.0, fase="gas", T_K=298.15,
                           nasa7=["O2", 298.15, 0.0], fuente="NASA-7")],
            combustible=[dict(nombre="Jet-A (C₁₂H₂₃)", formula={"C": 12, "H": 23}, frac_masa=1.0, fase="líquido",
                              T_K=298.15, h_J_mol=-303403.0, vapor="Jet-A(g)", fuente="NASA CEA thermo.inp, Jet-A(L)")]),
        LH2_LOX=dict(
            nombre="LH₂ + LOX", etiqueta="criogénico · entra líquido", OF=6.0, criogenico=True,
            OF_barrido=[4.0, 5.0, 6.0, 7.0, 7.9],
            oxidante=[dict(nombre="Oxígeno líquido", formula={"O": 2}, frac_masa=1.0, fase="líquido (90 K)", T_K=90.17,
                           h_J_mol=-12979.0, vapor="O2", fuente="NASA CEA thermo.inp, O2(L)")],
            combustible=[dict(nombre="Hidrógeno líquido", formula={"H": 2}, frac_masa=1.0, fase="líquido (20 K)", T_K=20.27,
                              h_J_mol=-9012.0, vapor="H2", fuente="NASA CEA thermo.inp, H2(L)")]),
    ),
)
_aqui = os.path.dirname(os.path.abspath(__file__))
# en la raíz del repositorio; en el paquete que viaja a Modal o Colab, junto a este archivo
_f_usuario = next((f for f in (os.path.join(d, "reacciones_usuario.json") for d in (os.path.dirname(_aqui), _aqui)) if os.path.exists(f)), None)
if _f_usuario:
    with open(_f_usuario, encoding="utf-8") as _f:
        REACCIONES["presets"].update(json.load(_f))
