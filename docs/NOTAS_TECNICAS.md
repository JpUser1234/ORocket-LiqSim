# Notas técnicas: cámara y tobera del Mojave Sphinx a 2200 K durante 7.5 s

Datos, supuestos y resultados del estudio con el que empezó el proyecto. La presentación del programa está en [`README.md`](../README.md).

**Pregunta:** ¿a qué temperatura llega la pared externa del motor si la cámara está a 2200 K durante un encendido de 7.5 s?

**Organización de carpetas:**

| Carpeta | Qué hay |
|---|---|
| `src/entradas.py` | todas las variables de entrada |
| `src/sim/` | térmico del acero (1D, 2D y acoplado al gas), figuras, videos y render |
| `src/combustion/` | química y CFD |
| `src/app/` | el programa, en su propia ventana (`./iniciar.sh`): importar un STEP, poner contornos a mano, mallar, correr el CFD, calcular la pared y hacer videos. Ver [`docs/MANUAL.md`](MANUAL.md) |
| `projects/` | un proyecto por motor importado en el programa |
| `src/geometry/` | lectura del STEP y vistas del modelo |
| `src/remote/` | correr en Modal y en Google Colab: la geometría importada (`paquete.py`, `modal_general.py`, `colab_general.py`) y la vuelta de 360° del motor de `entradas.py` |
| `results/` | datos |
| `renders/` | `2D/` videos del corte 2D, `3D/` videos de ParaView, `geometry/` vistas del CAD |
| `docs/` | documentos; las figuras de este, en `docs/images/study/` |
| `ui/` | bocetos de la interfaz |
| `cad/` | STEP, STL y piezas de SolidWorks |

Los scripts funcionan desde cualquier carpeta. Las rutas están en `src/sim/rutas.py`.

**Variables de entrada: [`entradas.py`](../src/entradas.py).** Todos los parámetros de entrada están en un solo archivo, y todos los scripts de `src/sim/` y `src/combustion/` leen de ahí:
- geometría del motor y contorno del acero;
- propelente y operación (HalfCatSim, O/F, τ de combustión);
- material;
- opciones del modelo térmico, del barrido de sensibilidad, del CFD (2D, cuña y vuelta completa) y del render.

Para cambiar un supuesto o simular otro motor se edita ese archivo, no los scripts. Al centralizarlos se comprobó que los resultados son idénticos bit a bit a los anteriores.

Es el primer paso para convertir el proyecto en un programa que importe geometrías (STEP), reciba parámetros y genere los renders.

**Estado (2026-12-25):**

| Parte | Estado | Dónde |
|---|---|---|
| Térmico 1D y 2D del acero (casos A y B) | hecho y verificado | `docs/images/study/camara_tobera_2d.png`, `renders/2D/video_camara_tobera_caso{A,B}.mp4` |
| Flujo reactivo 2D, cámara y tobera | hecho, O/F 2 y 2.6 | `docs/images/study/cfd_combustion.png`, `results/cfd_pared.csv` |
| Chorro 2D, 800 mm detrás de la tobera | hecho, O/F 2 | `docs/images/study/cfd_pluma.png`, `renders/2D/video_cfd_pluma.mp4` |
| Cuña 3D de 30° | hecha, 5 ms, O/F 2 | `docs/images/study/cfd_cuna.png`, `renders/3D/video_3d_motor.mp4` |
| Vuelta completa de 360° | hecha en Modal, 2 ms, O/F 2 | `renders/3D/vuelta3d_*.mp4`, [`docs/PLAN_3D_REAL.md`](PLAN_3D_REAL.md) |
| Caso térmico C: la pared se calienta con el gas **simulado** | hecho a O/F 2 (sin radiación) y a O/F 2.6 (con y sin ella) | `docs/images/study/termico_casoC.png`, `docs/images/study/termico_tc2200_radiacion.png` |
| Programa con interfaz (cualquier STEP) | importar, contornos, mallas, CFD 2D, cuña y 3D, térmico de la pared, refrigeración y videos funcionan, también en Modal; Colab, sin probar en una GPU real | [`docs/MANUAL.md`](MANUAL.md) |
| Chorro, cuña y 360° a 2200 K (O/F 2.6) | **sin correr**; el código ya lo permite | [`CONFIGURACION_Y_LECCIONES.md`](CONFIGURACION_Y_LECCIONES.md) §9.3 |
| Geometría de los STEP frente a la usada en los cálculos | comparadas: casi no cambia nada | §2 |
| Presión de cámara medida en el motor real | **falta el dato** | §6 |

Documentos del CFD: [`docs/COMBUSTION.md`](COMBUSTION.md) (física y método) y [`docs/CONFIGURACION_Y_LECCIONES.md`](CONFIGURACION_Y_LECCIONES.md) (bordes, errores cometidos y comprobaciones).

**Tc = 2200 K y radiación del gas (2026-12-25):**
- **CFD 2D a Tc = 2200 K.** Con E85/N₂O a 255 psi, el equilibrio da 2200 K a **O/F = 2.6** (a O/F 2 da 1677 K). Corrida de cámara y tobera, 8 ms en 16 min: Pc 255.3 psi, ṁ = 0.577 kg/s, F = 1054 N (`results/cfd_tc2200.npz`).
- **Radiación del gas implementada** (`src/sim/radiacion_gas.py`, §3.6): bandas de H₂O y CO₂ con la correlación de Leckner, corrección por presión y solape de bandas. Se activa en `entradas.RADIACION` (por defecto `"leckner"`).
- **Resultado** (`docs/images/study/termico_tc2200_radiacion.png`, `renders/2D/video_camara_tobera_caso_tc2200_leckner.mp4`):
  - la radiación aporta el **3.3 %** del calor que entra a la pared: ~0.1 MW/m² en la cámara (5 % del flujo local) y menos del 1 % en la garganta;
  - la garganta llega a **1474 K a 7.5 s** (1470 K sin radiación);
  - pasa de 1273 K (1000 °C, donde el 304 conserva poca resistencia) a los **2.35 s**, y queda a ~200 K del solidus;
  - la radiación sube hasta 20 K la cara interior de la cámara y de la unión con el convergente.

---

## 1. Respuesta corta

| Punto | A: pared interna fija a 2200 K | B: gas a 2200 K + convección (Pc = 300 psi) | **C: gas simulado (CFD E85/N₂O, O/F 2, Tc 1677 K)** | **C: CFD a Tc 2200 K (O/F 2.6) + radiación** |
|---|---|---|---|---|
| Pared externa de la cámara (zona media) | 895 K (622 °C) | 402 K (129 °C) | **362 K (89 °C)** | **386 K (113 °C)** |
| Brida de la tobera, exterior | 423 K | 318 K (45 °C) | **309 K (36 °C)** | **313 K (40 °C)** |
| Falda de la tobera, fondo de la ranura del anillo de retención | 1139 K | 596 K (323 °C) | **450 K (177 °C)** | **510 K (237 °C)** |
| Exterior de la tobera junto a la salida (punto exterior más caliente) | 1685 K | 691 K (418 °C) | **502 K (229 °C)** | **579 K (306 °C)** |
| Lado gas, máximo (esquina de entrada a la garganta) | 2200 K | 1675 K ⚠️ | **1191 K (918 °C)** | **1474 K (1201 °C)** ⚠️ > 1000 °C desde 2.35 s |

El caso C a 2200 K confirma la fila "O/F junto a la pared 2.5" del barrido de abajo, que escalaba las T del gas en vez de recalcular el flujo: 1457 K allí, 1470 K sin radiación con el CFD completo a O/F 2.6.

Por qué la garganta queda por debajo de los 1675 K del caso B, aunque las dos tienen 2200 K:
- en el caso C la T que calienta es la de pared adiabática del CFD (~2160 K en la garganta);
- la h de Bartz sale del flujo másico local (3620 W/m²K en la garganta frente a 6600);
- la Pc es 255 psi, no 300.

**Caso C (el más completo):**
- El gas que calienta la pared ya no son 2200 K fijos. Su T de pared adiabática sale del CFD: ~1110 K junto al inyector (aún sin quemar) y 1600–1665 K en el resto.
- La h de Bartz se calcula con el flujo másico local junto a la pared, G = ρ|V|. En la garganta da 3840 W/m²K, frente a 6600 en el caso B.
- Con eso, **la garganta se queda a ~480 K del solidus** al final de los 7.5 s.
- Supuestos que lo pueden empeorar:
  - Tc = 1677 K es la del equilibrio a O/F = 2. La η_c* real, la radiación del gas y Bartz (±30 %) pueden subirla.

**Barrido de sensibilidad del caso C** (`src/sim/sensibilidad_termica.py` → `docs/images/study/sensibilidad_C.png`, `results/sensibilidad_C.json`). Se simulan 20 s para ver también la duración límite.

| Caso | T_aw máx | Garganta a 7.5 s | Exterior junto a la salida a 7.5 s | Llega a 1000 °C | Llega al solidus |
|---|---|---|---|---|---|
| nominal | 1703 K | 1191 K | 502 K | 16.2 s | no (20 s) |
| h × 0.7 | 1703 K | 1077 K | 455 K | no | no |
| h × 1.3 (Bartz +30 %) | 1703 K | 1271 K | 542 K | 7.6 s | no |
| radiación del gas, ε = 0.2 | 1703 K | 1197 K | 502 K | 15.4 s | no |
| **O/F junto a la pared 2.5** | 2156 K | **1457 K** | 575 K | 2.5 s | no (1591 K a 20 s) |
| **O/F junto a la pared 3.0** | 2512 K | **1658 K** | 632 K | 1.1 s | **8.0 s** |
| pesimista: h×1.3 + O/F 2.5 + radiación | 2156 K | 1573 K | 631 K | 1.3 s | 15.5 s |
| peor: h×1.3 + O/F 3.0 + radiación | 2512 K | funde | — | 0.6 s | **3.7 s** |

**Lectura:**
- **La incertidumbre dominante es la mezcla junto a la pared, no Bartz.**
  - A O/F = 2 la mezcla es muy rica (la estequiométrica está en ~5.7). Cada kg extra de N₂O quema combustible que antes salía sin aprovechar, y la T de llama sube ~450 K por cada 0.5 de O/F (equilibrio a 255 psi: 1677 K a O/F 2.0, 2123 K a 2.5, 2473 K a 3.0).
  - Una veta del inyector algo más oxidante junto a la pared pesa mucho más que el ±30 % de h.
- **La radiación del gas apenas cuenta:** +6 K.
  - ε·σ·T⁴ ≈ 0.2 × 5.67·10⁻⁸ × 1650⁴ ≈ 80 kW/m².
  - La convección en la garganta es de ~1.8 MW/m² a 7.5 s (3840 W/m²K × (1649 − 1191) K), unas 20 veces más.
- **Con O/F = 2 uniforme, el 304 no llega a fundirse.** Pero pasa de 1000 °C, donde conserva poca resistencia mecánica, a los 7.6 s si Bartz se queda corto un 30 %.
- **Con vetas de O/F ≥ 3 en la pared, la garganta de 304 macizo se funde dentro de los 7.5 s.** Esto justifica el inserto de garganta del diseño original, o al menos un inyector con anillo de película de combustible junto a la pared.
- Las T exteriores cambian poco: 455–632 K junto a la salida en todos los casos que no funden.

- **El caso B es el realista.** El caso A es una cota superior que no es física: con la pared interna a 2200 K, el acero 304 estaría fundido, porque su solidus es de ~1670 K.
- ⚠️ **En el caso B, la garganta alcanza la temperatura de fusión del 304 a partir de t ≈ 7.3 s.** Con el 304 macizo (sin inserto) y un encendido de 7.5 s **no queda margen**. Eso explica que el diseño original lleve un inserto de garganta.
- **La pared externa de la cámara se queda en ~130 °C.** Con una presión de cámara de 200–500 psi, el rango es 104–170 °C.

---

## 2. Geometría

La geometría sale de los STEP en `cad/Machined Components - R01/STEP/`, medidos con `gmsh`/OpenCASCADE.

Las medidas coinciden con el código de cada pieza:
- "200DI" = 2.00" de diámetro interior;
- "100T" = garganta de 1.00";
- "200E" = salida de 2.00".

### Cámara: `CMBR-200DI-250B-525L`
| Medida | mm | pulgadas |
|---|---|---|
| Diámetro interior | 50.8 | 2.00 |
| Diámetro exterior | 76.2 | 3.00 |
| **Espesor de pared** | **12.7** | **0.50** |
| Longitud total | 133.35 | 5.25 |
| Zona de Ø50.8 (en contacto con el gas) | 111.25 | 4.38 |
| Alojamiento del inyector (rosca 2.50"-20) | Ø63.75 × 22.1 | — |

### Tobera: `NZZL-45C20D-200E`, rellena de 304 (sin inserto `THRT-45C20D-100T`)
| Tramo | Detalle |
|---|---|
| Convergente | 45°, de r = 25.4 a r = 12.7 mm (12.7 mm de largo) |
| Garganta | **Ø25.4 mm**, recta, 6.35 mm |
| Divergente | 20°, de r = 12.7 a r = 25.4 mm (34.9 mm de largo) |
| Relación de áreas salida/garganta | (50.8/25.4)² = **4**, porque A = πD²/4 |
| Exterior | Brida de Ø76.2 con 24.6 mm de largo, falda de Ø63.5 con ranura para anillo de retención (fondo r = 26.17 mm) |

**Cómo se dedujo el montaje.** El inyector (Ø63.5, rosca 2.50"-20) entra en el alojamiento de Ø63.75 de la cámara. Por tanto, la tobera va en el otro extremo, apoyada contra la cara de la cámara.

**Cómo se rellenó la tobera.** El convergente de 45° y el divergente de 20° del cuerpo de la tobera continúan exactamente los conos del inserto: coinciden a menos de 0.04 mm. El perfil interior relleno queda así sin escalones.

**Sistema de coordenadas** de la simulación y de los datos:
- **z = 0** en la unión cámara-tobera;
- **z > 0** hacia el inyector (hasta 133.35 mm);
- **z < 0** hacia la salida (hasta −53.94 mm);
- **r** es el radio.

### Geometría "base" y geometría "step"
Al ensamblar los STEP se vio que la geometría de los cálculos (`"base"`) no es exactamente la del CAD (`"step"`):

| | `"base"` | `"step"` | Por qué |
|---|---|---|---|
| Cara del inyector | z = 111.25 mm | z = 116.97 mm | En 111.25 está el escalón del tubo donde apoya el inyector. Su falda mide 5.72 mm y tiene el mismo Ø50.8, así que el gas llega más al fondo |
| Tobera | empieza en z = 0 | 0.762 mm más lejos | Apoya en el tubo por el reborde exterior; la cara interior queda hundida 0.030" (el sitio de la junta) |

Se corrió el CFD 2D y el térmico con las dos (Leckner, 7.5 s):

| | O/F 2, base | O/F 2, step | O/F 2.6, base | O/F 2.6, step |
|---|---|---|---|---|
| ṁ (kg/s) | 0.6315 | 0.6305 | 0.5767 | 0.5756 |
| Empuje (N) | 1047.8 | 1047.7 | 1053.6 | 1053.6 |
| Reactivos sin quemar junto a la pared, en la salida | 1.34 % | 1.14 % | 1.77 % | 1.51 % |
| Garganta, lado gas (máx) | 1193 K | 1194 K | 1474 K | 1476 K |
| Exterior de la cámara | 363 K | 364 K | 386 K | 388 K |
| Exterior junto a la salida | 502 K | 498 K | 579 K | 575 K |

**Por qué cambia tan poco.**
- El caudal es ṁ = Pc·A_t/c\*, y las dos tienen la misma garganta y la misma Pc.
- La cámara de los STEP es 6.5 mm más larga. El gas pasa más tiempo quemándose: lo que queda sin quemar va como e^(−L/(u·τ_c)), y con u·τ_c ≈ 100 m/s × 0.3 ms = 30 mm baja a e^(−6.5/30) ≈ 0.8 veces. Se midió 0.85.
- Con más gas quemado c\* sube un poco, y por eso ṁ baja un 0.2 %.

**Decisión:** se sigue con `"base"`, que es la de todos los resultados guardados. Para usar la otra: `GEOMETRIA` en `entradas.py`, o `MOTOR_GEOMETRIA=step` delante del comando. No se pueden mezclar: el CFD y el térmico se detienen si el punto de partida es de la otra. Queda fuera de las dos el bolsillo de 0.92 × 0.9 mm entre la tobera y el inserto (z ≈ −7.8 mm).

**Sobre los archivos de CAD.** `Mojave Sphinx CAD - R01.zip` trae el CAD completo en formato nativo de SolidWorks (`.SLDPRT`/`.SLDASM`), que no se puede abrir en Linux. Se extrajeron las piezas del motor a `cad/sldworks/` como referencia, pero ningún archivo indica el material.

---

## 3. Modelo físico (de dónde sale cada ecuación)

### 3.1 Ecuación del calor en coordenadas cilíndricas
Se toma un anillo de metal alrededor del eje, con sección dr × dz y volumen 2πr·dr·dz. El balance de energía en un intervalo dt es:

> energía que entra − energía que sale = energía acumulada

El flujo de calor sigue la ley de Fourier, **q = −k ∇T**: el calor va de caliente a frío, en proporción al gradiente. A través de una cara a radio r, el área es 2πr·dz. Por eso el calor que cruza es Q = −k (∂T/∂r)·2πr·dz, y **crece con r aunque el gradiente sea el mismo**. Dividiendo el balance entre el volumen queda:

  **ρ c_p ∂T/∂t = (1/r) ∂/∂r (k r ∂T/∂r) + ∂/∂z (k ∂T/∂z)**

- El factor r dentro de la derivada radial es lo único que distingue un cilindro de una placa plana: el mismo calor se reparte en un área cada vez mayor hacia fuera.
- En el **modelo 1D** de la cámara se elimina el término en z. La cámara mide 111 mm de largo y la pared 12.7 mm, así que lejos de los extremos el calor fluye casi solo en dirección radial.

### 3.2 Forma débil (lo que resuelven los elementos finitos)
1. Se multiplica la ecuación por una función de prueba v.
2. Se integra en el volumen, con dV = 2πr·dA.
3. Se integra por partes el término de conducción.

Resulta:

  ∫ ρ c_p (∂T/∂t) v r dA + ∫ k ∇T·∇v r dA = ∮ q_entrante v r ds

- La integración por partes deja en el borde justamente el flujo de calor que entra por la superficie. Por ahí se imponen las condiciones de contorno.
- El factor **r** que aparece en todas las integrales es la huella de la revolución alrededor del eje.

### 3.3 Condiciones de contorno
| Superficie | Condición |
|---|---|
| Lado gas, **caso A** | T = 2200 K fija |
| Lado gas, **caso B** | q = h(z)·(T_g − T), con T_g = 2200 K (ley de enfriamiento de Newton) |
| Exterior (aire) | q = h_ext (T − T_amb) + εσ(T⁴ − T_amb⁴), con h_ext = 10 W/m²K, ε = 0.4 y T_amb = 300 K |
| Alojamiento del inyector y cara superior | Adiabático (en contacto con el inyector, que no se modela) |
| Unión cámara-tobera | Contacto perfecto |

| Lado gas, **caso C** | q = h_Bartz(z, T_w)·(T_aw − T_w) + q_rad, con el gas del CFD (§3.6 para q_rad) |

**Radiación linealizada.** Se usa la factorización T⁴ − T_amb⁴ = (T² + T_amb²)(T + T_amb)(T − T_amb). De ahí sale un coeficiente equivalente h_rad = εσ(T² + T_amb²)(T + T_amb), que se recalcula en cada paso de tiempo.

### 3.4 Coeficiente convectivo del gas: correlación de Bartz
Se parte de la correlación de tubo turbulento **Nu = 0.026·Re^0.8·Pr^0.4**, con dos sustituciones:
- El flujo másico por unidad de área G = ṁ/A se escribe con la velocidad característica c\* = p_c·A_t/ṁ, que es su definición. Queda G = (p_c/c\*)·(A_t/A).
- Re = G·D/μ.

Despejando h = Nu·k/D:

  **h = (0.026 / D_t^0.2) · (μ^0.2 c_p / Pr^0.6) · (p_c / c\*)^0.8 · (D_t / r_c)^0.1 · (A_t / A)^0.9 · σ**

- **El exponente 0.9 de (A_t/A):**
  - Re^0.8 contiene G^0.8, que aporta (A_t/A)^0.8.
  - El factor D^(−0.2) que queda al despejar h aporta (A_t/A)^0.1, porque D ∝ √A.
  - En total, (A_t/A)^0.9.
- **h es máximo en la garganta**, donde A_t/A = 1. En la cámara A_t/A = 1/4, así que h_garganta/h_cámara = 4^0.9 ≈ 3.5.
- **Valores usados** (caso B, Pc = 300 psi): c\* = 1500 m/s, μ = 8·10⁻⁵ Pa·s, c_p = 2000 J/kgK, Pr = 0.7, σ = 1. Dan **h ≈ 1900 W/m²K en la cámara y ≈ 6600 W/m²K en la garganta**.

### 3.5 Material: AISI 304
- **Fuente:** Incropera, *Fundamentals of Heat and Mass Transfer*, Tabla A.1.
- **Valores:** k(T) y c_p(T) se interpolan de la tabla; ρ = 7900 kg/m³.

| T [K] | 300 | 400 | 600 | 800 | 1000 | 1200 | 1500 |
|---|---|---|---|---|---|---|---|
| k [W/mK] | 14.9 | 16.6 | 19.8 | 22.6 | 25.4 | 28.0 | 31.7 |
| c_p [J/kgK] | 477 | 515 | 557 | 582 | 611 | 640 | 682 |

- **Solidus de referencia:** ~1670 K.

**Escala para entender los resultados: profundidad de penetración térmica.** Sale de igualar los dos lados de la ecuación del calor:
- el término temporal, ∂T/∂t ~ ΔT/t;
- el término de conducción, α ∂²T/∂x² ~ α ΔT/δ².

Despejando, **δ ~ √(α t)**, con α = k/(ρ c_p) ≈ 4.6·10⁻⁶ m²/s. Para t = 7.5 s, δ ≈ 6 mm. Es menos que la pared de 12.7 mm, y por eso el exterior de la cámara se calienta poco.

---

### 3.6 Radiación del gas a la pared (caso C, `src/sim/radiacion_gas.py`)

**Qué radia.**
- Una molécula emite y absorbe infrarrojo cuando su vibración cambia su momento dipolar. N₂, H₂ y O₂ no tienen dipolo y casi no radian.
- **H₂O y CO₂ dominan**, y radian en bandas (H₂O: 1.4, 1.9, 2.7 y 6.3 µm; CO₂: 2.7, 4.3 y 15 µm). Entre bandas el gas es transparente, así que no se puede tratar como un cuerpo gris.

**Emisividad de una capa de gas.**
- En cada banda, lo que sale de un espesor L es I_b·(1 − e^(−κL)), con κ proporcional a la presión parcial p_a. Por eso ε depende de **p_a·L**: cuántas moléculas cruza un rayo.
- Leckner (1972) sumó las bandas con datos espectroscópicos y lo ajustó a ε₀ = exp(Σⱼ aⱼ·[log₁₀(p_a·L)]ʲ), con aⱼ = Σᵢ cᵢⱼ·(T/1000)ⁱ (p_a·L en bar·cm).
- Coeficientes: Howell, *Thermal Radiation Heat Transfer*, apéndice en línea, tabla A.1. Concuerdan con el cálculo espectral dentro del 5 % para T > 400 K.

**Corrección por presión.** Importa aquí, porque la cámara está a 17.6 bar.
- Los choques moleculares ensanchan las líneas espectrales. Con el mismo p_a·L, el gas absorbe más a mayor presión total.
- Presión efectiva: P_E = P_t + 4.9·p_H₂O·(273/T)^½ para el H₂O (los choques entre moléculas de agua ensanchan mucho más) y P_E = P_t + 0.28·p_CO₂ para el CO₂.
- ε/ε₀ = 1 + (Λ − 1)·Ξ. Λ es el límite a presión alta y Ξ dice en qué rango de p_a·L pesa la corrección.

**Solape de bandas.** H₂O y CO₂ comparten la banda de 2.7 µm y parte de la de 15 µm. Sumar ε_H₂O + ε_CO₂ cuenta dos veces lo que ya absorbió la otra especie; se resta Δε (fórmula de Leckner).

**Longitud media de haz.** L_m = 3.6·V/A = **0.9·D local**.
- En el límite delgado, la emisión que llega a la pared es κ·(4V/A)·σT⁴. 4V/A es la cuerda media del volumen, un resultado de geometría integral.
- Para un gas no tan delgado conviene un 90 % de eso.

**Qué gas radia.** El de toda la sección transversal, no la celda junto a la pared:
- p_H₂O y p_CO₂ de cada celda = p · X_productos · x_especie (composición de equilibrio de los productos), promediadas en el área;
- T = media de T⁴ pesada con (p_H₂O + p_CO₂), que es lo que emite.

**Flujo neto.** q_rad = ε_w'·σ·(ε_g·T_g⁴ − α_g·T_w⁴).
- La absortividad usa la regla de Hottel, α_g = (T_g/T_w)^½·ε(T_w, p_a·L·T_w/T_g): la pared emite con el espectro de Planck de T_w.
- Lo que la pared refleja cruza el gas y termina en otra parte de la pared. Por eso el factor efectivo queda entre ε_w y 1, y se usa el promedio de Hottel, ε_w' = (1 + ε_w)/2, con ε_w = 0.8 (acero oxidado).
- Para el solver: con T* = (ε_g/α_g)^¼·T_g queda q_rad = h_r·(T* − T_w), con h_r = ε_w'·σ·α_g·(T*² + T_w²)(T* + T_w). Es la misma factorización que la radiación exterior; α_g se recalcula en cada paso con la T de la pared.

**Comprobaciones** (`python src/sim/radiacion_gas.py`):
- el solape del ejemplo A.1 de Howell da 0.0511, igual que el libro;
- ε_CO₂ da 0.146, frente a 0.155 en el libro;
- ε_H₂O da 0.266, frente a 0.313 en el libro (allí no se aplica la autoampliación del H₂O, que da ~0.29);
- se cumplen ε = α cuando T_w = T_g y ε = 0 sin especies;
- el borde de Robin reproduce el flujo exacto;
- el balance de energía del caso C con radiación cierra al −0.02 %.

**Límites.**
- La correlación vale de 400 a 2500 K: fuera se evalúa en el borde.
- Leckner tiene ±5–10 % frente a las cartas, y más a p·L grandes.
- L_m se toma por tramo como un cilindro largo, así que sobreestima junto al inyector.
- No radian los reactivos sin quemar (vapores de etanol y N₂O) ni el hollín: con O/F rica podría haber algo de hollín, que radia como cuerpo gris.

## 4. Método numérico

| | Modelo 1D (`pared_camara_1d.py`) | Modelo 2D (`camara_tobera_2d.py`) |
|---|---|---|
| Discretización | Volúmenes finitos radiales, 200 celdas | Elementos finitos P1 en triángulos (scikit-fem), malla de gmsh de 0.35 mm junto al gas y 1.5 mm lejos de él |
| Tiempo | Euler implícito, Δt = 1 ms | Euler implícito, Δt = 10 ms |
| Propiedades k(T), c_p(T) | Iteración de Picard en cada paso | Evaluadas con la T del paso anterior |
| Tiempo de cálculo | ~3 s por caso | ~25 s por caso |

**Euler implícito** es estable con cualquier Δt, y su error es de orden O(Δt).

---

## 5. Verificación

| Comprobación | Resultado |
|---|---|
| 1D estacionario frente a la solución analítica T = a + b·ln r | Error máximo de 0.004 K |
| Convergencia de malla 1D (N = 100/200/400) | T exterior de 896.69 / 896.83 / 896.88 K |
| 1D frente a 2D en la zona media de la cámara | Caso A: 897 frente a 895 K. Caso B: 402.3 frente a 402 K |
| Área de la sección mallada frente al contorno del CAD | 2389.47 frente a 2389.47 mm² |
| Convergencia 2D (8 k, 16 k y 32 k nodos; Δt = 10, 5 y 2.5 ms) | Punto caliente: **1675 K en los tres** |
| Estimación a mano (sólido semi-infinito con erfc, más el efecto de la cara exterior casi aislada) | ~780 K frente a 897 K simulados en el caso A. Mismo orden de magnitud |

**Dato práctico sobre FiPy** (aparte de este caso): el solver por defecto de FiPy tiene una tolerancia de 1e-5. En simulaciones transitorias ese error se acumula paso a paso. Pásale siempre una tolerancia explícita.

---

## 6. Supuestos y limitaciones

1. **Presión de cámara desconocida.** Se supuso 300 psi en el 2D y se barrieron 200, 300 y 500 psi en el 1D. h escala como Pc^0.8.
2. **Precisión de Bartz.** Se usó con σ = 1 y propiedades de gas genéricas. Su incertidumbre típica es de ±30 %.
3. **Temperatura del gas constante.** Se tomó T_recuperación = 2200 K en toda la tobera, lo cual es conservador: en el divergente, el gas real calienta algo menos.
4. **Arranque y apagado instantáneos.** El motor pasa a régimen en t = 0 y no se modelan los transitorios de encendido ni de apagado.
5. **Inserto ignorado.** La tobera se modeló toda en 304, por decisión del usuario.
6. **Contactos ideales.** Cámara-tobera en contacto perfecto (se ignora la junta de 0.76 mm). Inyector adiabático.
7. **Sin cambio de fase ni ablación.** Si la garganta superara el solidus en la realidad, empezaría a fundirse y la simulación ya no sería válida en esa zona.
8. **Simetría axial.** No se modelan los tornillos, la placa de brida ni el tubo del fuselaje.

---

## 7. Archivos

| Archivo | Contenido |
|---|---|
| `src/entradas.py` | **Variables de entrada** de todo el proyecto (geometría, operación, material, opciones numéricas y de render) |
| `src/sim/rutas.py` | Rutas del proyecto en un solo lugar: todos los scripts leen `results/` y escriben en la subcarpeta de `renders/` que toca |
| `src/sim/pared_camara_1d.py` | Modelo 1D radial: casos A y B con 3 presiones, y verificación. Genera `docs/images/study/pared_camara_1d.png` |
| `src/sim/camara_tobera_2d.py` | Modelo 2D axisimétrico de cámara y tobera, casos A y B. Genera la malla y los resultados |
| `src/sim/graficar_2d.py` | Mapas de temperatura y curvas en el tiempo. Genera `docs/images/study/camara_tobera_2d.png` |
| `src/combustion/` | Equilibrio químico y CFD 2D y 3D (JAX). Ver su README |
| `src/sim/termico_acoplado.py` | **Caso C:** Bartz local + radiación con el gas del CFD. Fuente: `3d` (cuña), `2d` (cfd_pluma) o cualquier salida de `cfd_axi.py`; `--radiacion ninguna|gris|leckner`, `--nombre`. Genera `results/camara_tobera_2d_caso<nombre>.npz` |
| `src/sim/radiacion_gas.py` | Radiación de H₂O + CO₂ (Leckner, corrección de presión, solape, absortividad de Hottel) y sus pruebas |
| `src/sim/comparar_radiacion.py` | Figura con y sin radiación: `docs/images/study/termico_tc2200_radiacion.png` |
| `src/combustion/reacciones.py` | Presets de reacción (`entradas.REACCIONES`): reacción estequiométrica, Tc, c*, Isp, productos, ε del gas. Genera `results/reacciones.json` (lo lee la UI) |
| `src/sim/sensibilidad_termica.py` | Barrido de sensibilidad del caso C (h ± 30 %, O/F junto a la pared, radiación) a 20 s. Genera `docs/images/study/sensibilidad_C.png` y `results/sensibilidad_C.json` (~25 min) |
| `src/sim/render_3d.py` | Render 3D en ParaView (`pvbatch render_3d.py`): motor con corte de 90°, acero coloreado por T y planos de Mach del chorro. Genera `renders/3D/video_3d_motor.mp4` |
| `src/sim/render_3d_vuelta.py` | Render de la vuelta completa (`pvbatch render_3d_vuelta.py --campo mach\|T\|p`). Genera `renders/3D/vuelta3d_<campo>_limpio.mp4` |
| `src/sim/postpro_videos.py` | Añade la barra de color y el reloj a esos videos (`_anotado.mp4`) |
| `src/sim/video_2d.py` | Video de la evolución de T (sección espejada + curvas con cursor), 20 fps = tiempo real. Genera `renders/2D/video_camara_tobera_caso{A,B}.mp4` |
| `results/camara_1d.npz` + `.json` | Resultados 1D cada 0.05 s (temperaturas interna y externa, y perfiles radiales) |
| `results/camara_tobera_2d_caso{A,B}.npz` | **Para el video:** `points` (z, r en m), `triangles`, `tiempos` (151 instantes, de 0 a 7.5 s cada 0.05 s) y `T` [instante, nodo] en K |
| `results/camara_tobera_2d.json` | Metadatos: coordenadas, contorno y supuestos |
| `results/camara_tobera.msh` | Malla de gmsh (6060 nodos), geometría "base". Con la "step", `camara_tobera_step.msh` |
| `results/cfd_pluma.npz`, `cfd_combustion.npz`, `cfd_tc2200.npz` | CFD 2D: con chorro, solo interior (O/F 2) y solo interior a 2200 K (O/F 2.6) |
| `results/cfd_step_of20.npz`, `cfd_step_of26.npz` | CFD 2D interior con la geometría `"step"`, y sus térmicos `camara_tobera_2d_caso_step_of2{0,6}.npz` |
| `results/cfd_cuna/`, `cfd_3d_modal/`, `cfd_3d/` | Cuña a 5 ms, vuelta completa a 2 ms (Modal) y la primera corrida parcial de Colab (0.65 ms) |
| `cad/` | STEP y STL extraídos, más las piezas de SolidWorks del motor |

**Para volver a correr todo:**
```bash
cd ORocket-LiqSim
~/.venvs/heat/bin/python src/sim/pared_camara_1d.py     # ~15 s
~/.venvs/heat/bin/python src/sim/camara_tobera_2d.py    # ~1 min
~/.venvs/heat/bin/python src/sim/graficar_2d.py
~/.venvs/heat/bin/python src/sim/video_2d.py B A        # ~45 s por video; sin argumentos, solo el caso B
~/.venvs/heat/bin/python src/sim/termico_acoplado.py    # caso C (~30 s); "2d" para usar el chorro 2D
# Tc = 2200 K: CFD a O/F 2.6 (~16 min) y térmico con y sin radiación (~1 min cada uno)
(cd src/combustion && ~/.venvs/heat/bin/python cfd_axi.py --of 2.6 --t-fin-ms 8 --salida ../../results/cfd_tc2200.npz)
~/.venvs/heat/bin/python src/sim/termico_acoplado.py cfd_tc2200.npz --radiacion leckner --nombre _tc2200_leckner
~/.venvs/heat/bin/python src/sim/termico_acoplado.py cfd_tc2200.npz --radiacion ninguna --nombre _tc2200_ninguna
~/.venvs/heat/bin/python src/sim/comparar_radiacion.py _tc2200
~/.venvs/heat/bin/python src/sim/video_2d.py _tc2200_leckner
pvbatch src/sim/render_3d.py                            # renders/3D/video_3d_motor.mp4 (~20 min)
pvbatch src/sim/render_3d_vuelta.py --campo mach        # vuelta completa; también T y p
~/.venvs/heat/bin/python src/sim/postpro_videos.py mach # con barra de color y reloj
```

**Para leer los datos** (por ejemplo, para el video):
```python
import numpy as np
d = np.load("results/camara_tobera_2d_casoB.npz")
p, tri, t, T = d["points"], d["triangles"], d["tiempos"], d["T"]   # T.shape = (151, n_nodos)
```

---

## 8. Siguientes pasos

1. ~~**Video** de la evolución de la temperatura~~ — hecho con matplotlib + ffmpeg (`video_2d.py`). Renders 3D hechos (`render_3d.py`, `render_3d_vuelta.py`).
2. ~~Acoplar el gas simulado con la pared~~: hecho, caso C. ~~Radiación del gas~~: hecha (Leckner, 2026-12-25). **Siguiente:** viscosidad/capa límite (Navier-Stokes), para sustituir a Bartz.
3. **Presión de cámara real**, o el propelente y el empuje, para ajustar h. Con eso se puede calcular c\* y la T de combustión de forma consistente.
4. **Inserto de garganta** con su material real (grafito, cobre…), y su contacto con la tobera.
5. ~~Duración máxima segura~~: hecha para el caso C en el barrido de sensibilidad. Falta repetirla en función de Pc.
6. ~~**3D real (vuelta completa)**~~: hecho a O/F 2 (`src/combustion/cfd_3d.py`, Modal, 2026-12-25). Falta a 2200 K (O/F 2.6): necesita antes su chorro 2D (~1 h) y su cuña (~14 h) en la laptop.
7. ~~**Térmico y render en el programa**, sobre la geometría importada~~: hecho (2026-12-26). Falta una primera corrida real en Colab.
