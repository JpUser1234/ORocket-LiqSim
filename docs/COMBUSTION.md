# Flujo reactivo E85 / N₂O en la cámara y la tobera (JAX), sin transferencia de calor

**Objetivo:** obtener el campo del gas (presión, temperatura, velocidad, Mach) dentro de la cámara y la tobera del Mojave Sphinx, para después acoplarlo al modelo térmico de la pared (`src/sim/camara_tobera_2d.py`).

**Configuración:** sale de `HalfCatSim_v1.3.8_MojaveSphinx - R01.xlsx`:
- combustible E85 y oxidante N₂O a 48 °F;
- garganta de 1", salida de 2", cámara de 2" × 5";
- presión ambiente de 13.66 psi (2000 ft).

Se fija **O/F = 2** en la cara del inyector y una **presión de estancamiento de 255.46 psi** (la Pc inicial de HalfCatSim).

**Estado (2026-12-25):** hechos el 2D (cámara y tobera, y chorro), la cuña de 30° y la vuelta completa de 360°. El 2D llega a régimen, conserva la masa y converge con la malla. No hay transferencia de calor: las paredes son adiabáticas y deslizantes.

**Hay dos familias de solvers:**
- **De perfil** (`cfd_axi.py` → `cfd_cuna.py` → `cfd_3d.py`): el motor de `entradas.py`, con malla ajustada a la pared. Son los de este documento.
- **Generales** (`cfd_general.py`, `cfd_general_3d.py`): cualquier STEP importado en el programa, con malla de celdas, vóxeles o una cuña. Ver `CONFIGURACION_Y_LECCIONES.md` §11, §12 y §14.

---

## 1. Resultados (régimen, malla base)

| Magnitud | Simulación 2D | Referencia |
|---|---|---|
| T de combustión (equilibrio) | 1677 K | CEA en HalfCatSim: ~1730 K a O/F 2.1 |
| ṁ | **0.631 kg/s** | HalfCatSim: 1.129 kg/s, ver §4 |
| Pc en el inyector | 255.3 psi (impuesta) | HalfCatSim: 255.5 psi |
| Presión total antes de la tobera | 251.2 psi | Pérdida de 1.6 % por quemar a baja velocidad (efecto Rayleigh) |
| Cd de la garganta (2D frente a 1D) | 0.929 | Garganta de esquina viva |
| Empuje (2000 ft) | **1048 N (236 lbf)** | HalfCatSim: 1141 N inicial, con ṁ 1.8 veces mayor |
| Isp (2000 ft) | **169 s** | Tobera ideal 1D en equilibrio: 182 s. HalfCatSim: 98–104 s |
| Mach en la salida (eje) | 2.96 | — |
| Reactivos sin quemar a la salida | 1.8 % de la masa | Depende de τ_c, ver §3 |

### Qué se ve en el flujo
- **Zona de combustión:** con τ_c = 0.3 ms, el gas llega a 90 % quemado a unos 56 mm del inyector (z ≈ 55 mm). Hasta ahí, la cámara está más fría junto al inyector. Esto importará en el acoplamiento térmico.
- **Garganta de esquina viva:** el convergente de 45° termina en una esquina viva, donde el flujo se expande bruscamente y la presión de la pared cae a ~50 psi. Después hay una onda de choque oblicua de recompresión, que se cruza sobre el eje cerca de z ≈ −30 mm. La línea sónica (M = 1) queda muy curvada.
- **Consecuencias de esa geometría:**
  - el caudal baja un 7 % respecto a la tobera ideal 1D (Cd = 0.93);
  - la pared de la garganta ve un pico local de velocidad, justo donde el modelo térmico ya daba el punto más caliente.

---

## 1b. Chorro de salida (dominio extendido detrás de la tobera)

**Montaje:** `cfd_axi.py --pluma-mm 800` añade un segundo bloque de malla detrás de la salida, de 800 mm de largo y 400 mm de radio, con aire a 13.66 psi y 284 K. El aire se mezcla con el chorro pero no reacciona. El interior arranca ya en régimen.

**Resultados:**
- figura `docs/images/study/cfd_pluma.png`;
- video `renders/2D/video_cfd_pluma.mp4` (0–5 ms, Mach arriba y temperatura abajo);
- datos `results/cfd_pluma.npz`.

**Comportamiento del chorro:**
- El gas sale a Mach ~3 y, como está sobreexpandido, **se acelera hasta Mach 3.8 en el eje**.
- Después lo frena de golpe un **disco de Mach** a 58–68 mm de la salida: el gas pasa a subsónico y se recalienta a ~1600 K.
- Siguen celdas de choque de **72–93 mm**, y el núcleo es supersónico hasta ~450 mm de la tobera.
- Más allá, el chorro se rompe en remolinos que arrastran aire.

La teoría lineal de Prandtl-Pack da celdas de 130 mm, un 30–45 % más largas. Es la diferencia esperable con choques fuertes.

**Límites:** no hay viscosidad, y los productos (ricos en H₂ y CO) no arden con el aire, como sí ocurre en la realidad.

**Detalles, errores encontrados al montar los bordes abiertos, y comprobaciones:** [`CONFIGURACION_Y_LECCIONES.md`](CONFIGURACION_Y_LECCIONES.md).

---

## 1c. 3D en cuña periódica y acoplamiento con la pared (2026-12-21)

- **`cfd_cuna.py`:** el mismo método que `cfd_axi.py`, revolucionado en una cuña de 30° con 8 divisiones en θ y caras periódicas.
  - 366 k celdas; el eje lleva un núcleo promediado en θ para no limitar el dt.
  - Arranca desde el chorro 2D a 5 ms con una perturbación del 1 % y simula 5 ms.
- **Interior:** idéntico al 2D (ṁ = 0.6315 kg/s, F = 1047.8 N, Pc = 255.3 psi). El flujo dentro del motor es axisimétrico.
- **Chorro:** aparecen estructuras azimutales que saturan a ~0.45 ms, con |w| ≈ 100–250 m/s.
  - El primer disco de Mach, promediado, queda a 67 mm tras la salida (59 mm en 2D).
  - La ruptura del chorro (x > 350 mm) es claramente 3D.
- **Acoplamiento térmico:** `src/sim/termico_acoplado.py` toma de la fila de celdas junto a la pared G = ρ|V|, T, M, γ y c_p (μ y Pr se derivan de ellos). Con ellos calcula Bartz local y T_aw, y los usa como condición de Robin en el modelo de elementos finitos de la pared (caso C).
- Detalle en `PLAN_3D.md` §8 y `CONFIGURACION_Y_LECCIONES.md` §8. Figura: `docs/images/study/cfd_cuna.png`.

## 1d. Vuelta completa de 360° (2026-12-25)

- **`cfd_3d.py`:** 48 celdas en θ, 2.19 M celdas. Arranca desde la cuña a 5 ms y simula 2 ms (17 min en una A100 de Modal).
- **Interior:** igual que el 2D y la cuña, en todos los instantes.
- **Chorro:** se sale del eje (modo m = 1). El centro se aparta hasta ~16 mm a 1.2 ms, y desde 1.55 ms oscila entre 13 y 18 mm. La cuña no podía verlo.
- Detalle en `CONFIGURACION_Y_LECCIONES.md` §9 y `PLAN_3D_REAL.md`. Videos: `renders/3D/vuelta3d_*.mp4`.

## 2. Química: equilibrio en JAX (`equilibrio.py`)

- **Método:** el mismo de NASA CEA (Gordon & McBride, RP-1311). Se minimiza G = Σ nⱼ μⱼ conservando los átomos.
- **Condición de mínimo:** con multiplicadores de Lagrange πᵢ queda μⱼ/RT = Σᵢ aᵢⱼ πᵢ. En equilibrio, cada especie "cuesta" lo mismo que los átomos que la forman.
- **Potencial químico** de un gas ideal en una mezcla: sale de dG = V dp con V = nRT/p, y es μⱼ/RT = g°ⱼ/RT + ln(nⱼ/n) + ln(p/p°).
- **Propiedades de cada especie:** polinomios NASA-7 de 19 especies (en `termo_nasa7.json`, tomados de los datos de Cantera). h y s salen de integrar c_p y c_p/T.
- **Combustión adiabática:** la entalpía de los productos es igual a la de los **reactivos líquidos**:
  - N₂O líquido a 48 °F. Su calor latente, 208.3 kJ/kg, sale de la hoja N2O de HalfCatSim.
  - E85 = 85 % etanol + 15 % isooctano en volumen, líquido a 298 K.

**Por qué no se usa Cantera:** Cantera 3.2 se cae al importarse en Python 3.14, así que se desinstaló. Solo se usaron sus archivos de datos.

**Verificación:**

| Comprobación | Resultado |
|---|---|
| Conservación de átomos | Error de 5·10⁻¹⁵ |
| Equilibrio agua-gas (CO + H₂O ⇌ CO₂ + H₂) | K(T) = exp(−ΔG°/RT) = 0.26668, igual al cociente de fracciones molares |
| Frente a HalfCatSim/CEA, en su punto exacto (O/F 2.108, 249 psi) | c\* 1320 frente a 1316.6 m/s (+0.3 %). γ 1.290 frente a 1.29. T +3 % (cada uno define el E85 de forma un poco distinta) |

**Productos a O/F = 2:** H₂ 33 %, N₂ 29 %, CO 27 %, H₂O 9 %, CO₂ 2 %. Es una mezcla muy rica en combustible, porque la O/F estequiométrica del etanol con N₂O es ~5.7.

---

## 3. Fluidos: Euler reactivo 2D axisimétrico (`cfd_axi.py`)

### 3.1 Ecuaciones
Se escribe el balance de masa, cantidad de movimiento, energía y especies en un anillo alrededor del eje. Por radián:
- el volumen de una celda es V = A·r_c (teorema de Pappus);
- cada cara de longitud L, a radio medio r_f, tiene un área L·r_f.

El balance de una celda queda:

  V dU/dt = − Σ_caras F·n L r_f + S,   con U = [ρ, ρu, ρv, ρE, ρY] y S = [0, 0, p·A, 0, −ρY·V/τ_c]

- **Término p·A en la ecuación radial:** es la fuerza de la presión sobre las dos caras planas del anillo, que vale ∮ p n_r r ds = p·A. Gracias a él, una presión uniforme queda en equilibrio exacto. Se comprueba al arrancar: residuo de 2·10⁻¹².
- **La combustión no añade energía como término fuente.** El calor químico ya está dentro de la energía: ρE = ρc_v T + ρYq + ½ρ|u|². Al quemarse los reactivos (Y baja), q se convierte en temperatura.

### 3.2 Modelo de gas: dos "especies agrupadas", calibradas con el equilibrio
- **Reactivos (Y = 1):** vapores de E85 + N₂O a O/F = 2, con γ_r = 1.204.
- **Productos (Y = 0):** la composición de equilibrio congelada, con MW = 18.83 g/mol y γ_p = 1.297.
- **Calor de reacción q = c_p,p T_c − c_p,r T_in = 2.92 MJ/kg.** Sale de exigir que, con combustión completa a presión constante, la entalpía se conserve. Es decir, c_p,r T_in + q = c_p,p T_c, de modo que el modelo llega exactamente a la T de equilibrio.

### 3.3 Combustión
La velocidad de combustión es **dY/dt = −Y/τ_c**, con τ_c = 0.3 ms.
- Un spray se quema tan rápido como se vaporiza y se mezcla; la cinética química es mucho más rápida.
- **τ_c es el parámetro más incierto del modelo.** Controla dónde se quema el gas y cuánto llega sin quemar a la tobera: e^(−L/(u·τ_c)) con u ≈ 100 m/s.

### 3.4 Método numérico
| Parte | Elección |
|---|---|
| Malla | Estructurada, ajustada a la pared, con un nodo en cada esquina del contorno. Base: 331 × 40 celdas, Δx = 0.5 mm |
| Flujo en las caras | HLLC (3 ondas; resuelve bien el frente de llama y las ondas de choque) |
| Reconstrucción | MUSCL con limitador minmod (2º orden, sin oscilaciones) |
| Tiempo | Runge-Kutta SSP de 2º orden, CFL 0.4, todo compilado con `jax.jit` |
| Entrada | Presión de estancamiento p₀ = Pc y reactivos puros a 300 K. El Mach sale de la presión interior: M² = 2/(γ−1)·[(p₀/p)^((γ−1)/γ) − 1] |
| Salida | Extrapolación (el flujo sale supersónico) |
| Pared | Deslizante y adiabática |
| Eje | Simetría |
| Arranque | Productos con la solución 1D isentrópica de tobera |
| Coste | La malla base tarda ~12 min en 8 ms simulados (CPU, 8 núcleos). El régimen se alcanza hacia t ≈ 2.5 ms |

### 3.5 Verificación
| Comprobación | Resultado |
|---|---|
| Presión uniforme en reposo | Residuo de 2·10⁻¹² |
| Conservación de masa en régimen | ṁ_in = 0.632 frente a ṁ_out = 0.6315 kg/s (0.13 %). ṁ_in oscila ±2 % por acústica en la entrada a bajo Mach; ṁ_out es estable |
| Presión y Mach frente a la tobera ideal 1D (mismo γ y p₀) | Coinciden en la cámara y al final del divergente. En la garganta difieren por la esquina viva (efecto 2D real) |
| Convergencia de malla (gruesa 6.6 k / base 13.2 k / fina 26.9 k celdas) | ṁ 0.6326 / 0.6314 / 0.6304 kg/s. Empuje 1048.0 / 1047.6 / 1047.1 N. Reactivos sin quemar 1.77 / 1.78 / 1.75 %. Presión en la pared en la zona de la onda de choque (z = −21 mm): 42.9 / 41.9 / 41.2 psi |

---

## 4. Por qué ṁ e Isp no coinciden con HalfCatSim

HalfCatSim usa una **eficiencia de c\* de 0.6**: multiplica la T₀ de CEA por 0.6² = 0.36.

**De dónde sale el 0.36.** El caudal que pasa por una garganta crítica es ṁ = p₀ A_t / c\*, con c\* ∝ √(R T₀). Si se quiere que c\* baje a 0.6 veces su valor, T₀ tiene que bajar a 0.6², es decir 0.36 veces.

**Consecuencia.** Con c\* real de ~790 m/s, el mismo Pc de 255 psi deja pasar ṁ = 1.13 kg/s. Con combustión ideal (c\* ≈ 1290 m/s) pasan solo 0.63 kg/s. Las dos cosas son coherentes: misma Pc, distinta c\*.

**Qué implica para el acoplamiento térmico.** Antes conviene decidir qué representa el motor real:
- **Mismo caudal de inyectores (1.13 kg/s) con buena combustión:** Pc subiría a ~460 psi. Se simula con `--pc-psi 460`.
- **Combustión pobre (η = 0.6):** el gas está mucho más frío. Se representa con un τ_c más largo, o con una T de productos menor.

El 0.6 de HalfCatSim es un ajuste empírico típico de motores amateur, pero en esta simulación no se impone.

---

## 5. Archivos y cómo correr

Los archivos sin carpeta están en `src/combustion/`; `pruebas_gotas.py`, en `tests/`.

| Archivo | Contenido |
|---|---|
| `equilibrio.py` | Equilibrio químico (HP, TP, SP) y rendimiento ideal 1D. `python equilibrio.py` imprime la tabla de comparación |
| `termo_nasa7.json` | Coeficientes NASA-7 de las 19 especies |
| `cfd_axi.py` | Simulación 2D. Opciones: `--of`, `--pc-psi`, `--tau-ms`, `--h`, `--nr`, `--t-fin-ms` |
| `cfd_cuna.py` | Cuña periódica con el chorro. `--of`, `--desde`, `--continuar`, `--sobrescribir`, `--pruebas`, `--banco N` |
| `cfd_3d.py` | Vuelta completa. Mismas opciones; en Modal con `src/remote/remoto_modal.py` y en Colab con `src/remote/correr_3d_colab.ipynb` |
| `gotas.py`, `pruebas_gotas.py` | Inyección líquida para los CFD generales: gotas que el gas frena, calienta y evapora. Las leyes y de dónde salen están en la cabecera; `--pruebas` |
| `cfd_general.py`, `cfd_general_3d.py` | CFD 2D (axisimétrico o plano), 3D y de cuña (`--cuna`, con `malla_cuna.py`) sobre la geometría importada en el programa. `--reaccion` elige un preset de `entradas.REACCIONES` |
| `reacciones.py` | Presets de reacción para la interfaz (`results/reacciones.json`) |
| `graficar_cuna.py` | Figuras de la cuña y del caso térmico C |
| `graficar_cfd.py` | Verificación en texto, figura, `results/cfd_pared.csv` y, con `--video`, el video. Con `cfd_pluma.npz` genera `cfd_pluma.png`/`video_cfd_pluma.mp4` y el análisis de los discos de Mach; con otro archivo, las salidas llevan su nombre. Lee también el formato anterior |
| `CONFIGURACION_Y_LECCIONES.md` | **Leer antes de cambiar el simulador:** configuración, bordes, errores cometidos y comprobaciones obligatorias |
| `results/cfd_combustion.npz` | Ver la descripción de los campos abajo |
| `results/cfd_pared.csv` | **Para el acoplamiento térmico:** valores del gas en la celda junto a la pared en régimen, con `z_mm` en las mismas coordenadas del modelo térmico. Columnas: `p`, `T`, `ρ`, velocidad, Mach, `G = ρu` (lo que entra en Bartz) e `Y` |

**Contenido de `cfd_combustion.npz`:**
- nodos de la malla: `z_nodos`, `r_nodos`;
- `W[instante, (ρ, u, v, p, Y), i, j]` cada 0.05 ms;
- `diag`: t, ṁ_in, ṁ_out, empuje y Pc;
- `gas`: el modelo de gas, en JSON.

**Cómo correr:**
```bash
cd src/combustion    # desde la carpeta del proyecto
~/.venvs/heat/bin/python equilibrio.py            # ~1 min
~/.venvs/heat/bin/python cfd_axi.py --t-fin-ms 8  # ~12 min
~/.venvs/heat/bin/python graficar_cfd.py --video
```

---

## 6. Supuestos y siguientes pasos

**Supuestos:**
1. **Sin viscosidad ni transferencia de calor.** No hay capa límite. Para Bartz basta con G = ρu y T₀ del núcleo; para un h más fiel haría falta Navier-Stokes con capa límite.
2. **Spray como gas premezclado** (en `cfd_axi.py`, `cfd_cuna.py` y `cfd_3d.py`; los generales sí inyectan líquido, con `gotas.py`). No hay gotas, ni atomización, ni chorros del inyector, que en la realidad no es uniforme. O/F = 2 en toda la cara del inyector.
3. **Dos especies agrupadas con c_p constante cada una.** La composición de los productos está congelada en la tobera. El equilibrio con desplazamiento de composición da +1.7 % de Isp (equilibrio.py).
4. **Pc impuesta.** No hay acople con la caída de presión de los inyectores ni con el vaciado del tanque. Es un único punto de operación, no el encendido completo.
5. **El chorro no arde con el aire** (§1b). La salida es sobreexpandida (8.8 psi de media en la salida, frente a 13.7 psi de ambiente), pero sin separación del flujo, como indica HalfCatSim.

**Siguientes pasos para el acoplamiento térmico:**
- ~~Usar G(z), T(z) y p(z) del CFD en lugar de Bartz con (A_t/A)^0.9~~: hecho en el caso C (`src/sim/termico_acoplado.py`).
- Decidir el punto de operación (§4) y τ_c.
- Opcional: barrer Pc(t) siguiendo la curva de HalfCatSim, para un encendido transitorio.
