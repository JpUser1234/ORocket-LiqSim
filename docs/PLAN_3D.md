# Plan: simulación 3D en cuña periódica + calor en la pared + render 3D

Fecha: 2026-12-20. Antes de escribir código se releyeron `CONFIGURACION_Y_LECCIONES.md` §3–§6.

## 0. Qué se pide y cómo se interpreta
1. **Flujo 3D** de cámara + tobera + chorro, en una **cuña periódica** del perfil axisimétrico del motor.
2. **Transferencia de calor a la pared de acero**, usando el gas de la simulación (no los 2200 K fijos del caso B), y mostrar el **perfil interno en corte**.
3. **Video 3D renderizado.** No hay Blender instalado; ParaView 6.2 sí, y renderiza sin pantalla (`pvbatch`, probado). Se usa ParaView.

## 1. Qué aporta (y qué no) una cuña periódica
- La geometría y la entrada son axisimétricas. Así que **el interior en régimen debe salir igual que en 2D**. Si no sale igual, hay un error (ver la prueba 2 de §4).
- Lo que sí añade es la **dirección θ**. El borde del chorro (la capa de mezcla) es inestable y en 3D se rompe en estructuras que no son anillos.
- **Límite que hay que decir claro:** una cuña de ángulo Θ con caras periódicas solo admite modos azimutales m = k·360°/Θ. Con Θ = 30° solo existen m = 12, 24, …. Los modos m = 0 y m = 12 caben, pero los modos helicoidales de bajo orden (m = 1, 2), que dominan en chorros reales, no. Para ellos hace falta 360°.
- Por periodicidad, **la cuña replicada 360°/Θ veces es un campo 3D completo válido**, y eso es lo que se renderiza.

## 2. Diseño del solver (`cfd_cuna.py`)
**Base:** mismo método que `cfd_axi.py` (HLLC, MUSCL-minmod, SSP-RK2, CFL 0.4, doble precisión), los mismos bloques I y E y **las mismas condiciones de borde (§3 de las lecciones)**.

**Celdas.** Cada celda 3D es el cuadrilátero 2D revolucionado un ángulo Δθ:
- volumen V = A·r_c·Δθ (Pappus);
- caras x y r: las del 2D por radián × Δθ;
- caras θ (planos meridianos): área A, normal e_θ.

**Velocidades en componentes cilíndricas (u_x, v_r, w_θ).** Las caras periódicas son entonces una copia pura: las componentes no cambian al girar la cuña. El cambio de base de una celda a otra deja dos términos fuente, que salen de escribir la cantidad de movimiento en cilíndricas:
- radial: (p + ρw²)·A·Δθ. Es el p·A del 2D más la fuerza centrífuga.
- azimutal: −ρ v w·A·Δθ. Viene de que la cantidad conservada es el momento angular r·ρw.

**Eje.** En una cuña, las celdas junto al eje tienen un ancho azimutal r·Δθ diminuto, y eso hunde el paso de tiempo. Solución:
- en los anillos j < j_m, el estado se **promedia en θ después de cada etapa de Runge-Kutta**, y esos anillos no tienen flujo θ;
- equivale exactamente a fusionar esas celdas en una sola celda de ancho Θ (es conservativo, porque los volúmenes de un anillo son iguales);
- el núcleo de radio r(j_m) queda axisimétrico: un ~15 % del radio, documentado como limitación.

**Bordes.**
- Pared: refleja la velocidad normal en (x, r); w no cambia.
- Entrada: w = 0.
- Aire que entra por bordes abiertos: w = 0.
- Periódico en θ: 2 fantasmas copiados del otro lado.

## 3. Tamaño y coste (se decide con una medida, no a ojo)
**Dominio exterior** recortado a 450 mm × r = 200 mm. Las tres celdas de choque están en los primeros 240 mm tras la salida, y el núcleo supersónico llega a ~400 mm.

| | 2D | 3D con Nθ = 8 |
|---|---|---|
| Bloque I | 13.2 k | 106 k |
| Bloque E | 32.5 k | 260 k |
| Total | 45.7 k | **366 k** |

**Procedimiento:**
1. **Medir** segundos por paso y el paso de tiempo con 50 pasos.
2. Elegir Θ y Nθ para que la corrida larga quepa en **≤ 3–4 h**.

**Arranque:** desde el estado 2D del chorro a 5 ms (`cfd_pluma.npz`, misma malla recortada), extruido en θ, más una **perturbación aleatoria pequeña** (1 % de la velocidad local en v y w, solo en el chorro). Sin ella, el 3D se quedaría axisimétrico para siempre. Así no hace falta simular otra vez el arranque.

**Guardado:** un archivo por instante, cada 0.025 ms, en float32, más un **punto de reinicio**. Si algo se corta, no se pierde la corrida.

## 4. Pruebas obligatorias ANTES de la corrida larga (puertas)
| # | Prueba | Criterio |
|---|---|---|
| 1 | Equilibrio 3D: p uniforme, en reposo | Residuo ≤ 1e-11 |
| 2 | **Consistencia con 2D:** el estado 2D extruido (w = 0) debe dar el mismo rhs que `cfd_axi.py` | Diferencia relativa ~1e-12 |
| 3 | Periodicidad: desplazar el campo una celda en θ desplaza el rhs | Exacto |
| 4 | Simetría θ → −θ (con w → −w) | Exacto |
| 5 | Corrida corta de 0.05 ms con perturbación: interior estable (ṁ, Pc iguales al 2D) y campo lejano en reposo (§5.4 de las lecciones) | ṁ ±0.5 %, Mach lejano < 0.5 |

## 5. Calor en la pared (acoplamiento)
**Escalas de tiempo.** El gas llega a régimen en ~2 ms, y la pared tarda segundos (δ ~ √(α·t)). Por eso el acoplamiento es **casi estacionario y en un sentido**: el flujo (sin viscosidad) no depende de la temperatura de la pared, y la pared ve el gas en régimen.

**Datos de pared** del 3D (promedio en θ y en los últimos 0.5 ms): ρ, |V|, T, Y_r.

**Bartz con propiedades locales.** En Bartz, (p_c/c\*)(A_t/A) es por definición el flujo másico medio G = ṁ/A. Y (A_t/A)^0.1 = (D_t/D)^0.2. Sustituyendo:

  h = 0.026/D^0.2 · (μ^0.2 c_p / Pr^0.6) · G^0.8 · (D_t/r_curv)^0.1 · σ

Se usa G = ρ|V| de la celda junto a la pared y D = 2R(z) local. Así, la esquina de la garganta y la zona sin quemar cerca del inyector salen de la simulación, no de una ley de áreas.

**Propiedades del gas** (no hay datos de transporte; se usan aproximaciones con origen claro):
- μ: fórmula de Bartz para gases de combustión, μ ∝ MW^0.5·T^0.6.
- Pr: Eucken. La conductividad k = μ(c_p + 5/4·R) da Pr = c_p·μ/k = 4γ/(9γ − 5).
- σ: corrección de Bartz por la variación de propiedades en la capa límite. Depende de T_pared/T₀ y M, así que **se recalcula en cada paso con la T de la pared**.

**Temperatura del gas que calienta:** T_aw = T + r·V²/(2c_p), con recuperación turbulenta r = Pr^(1/3). En el chorro de baja velocidad de la cámara es ≈ T₀ local, que incluye el gas aún sin quemar junto al inyector.

**Resto igual al caso B:** el mismo FEM (`camara_tobera_2d.py`) y la misma malla, 7.5 s. Nuevo **caso C** → `results/camara_tobera_2d_casoC.npz`.

**Comprobaciones del caso C:**
- h en la cámara y en la garganta frente a Bartz global con c\* de la simulación (mismo orden);
- balance de energía: el calor que entra por el lado gas = energía almacenada + pérdidas exteriores (±1 %).

## 6. Render 3D (ParaView, `render_3d.py` + `pvbatch`)
**Exportación:** archivos VTK escritos desde numpy, sin dependencias nuevas.

**Escena:**
- **Acero:** la sección 2D del FEM revolucionada 270° (`RotationalExtrusion` con tapas). Las dos tapas son el **corte que muestra el perfil interno**, coloreado por la temperatura del acero.
- **Gas:** en el plano de corte, mapa de Mach (cámara, tobera y chorro). En el volumen, isosuperficie de M = 1 o de temperatura del chorro, semitransparente, con la cuña replicada.

**Video en dos actos**, cada uno con su escala de tiempo rotulada:
1. **Flujo 3D** (~1.5 ms de simulación): desarrollo 3D del chorro, con el acero a 300 K.
2. **Encendido de 7.5 s:** el acero se calienta, con el gas en régimen (ciclo de los últimos instantes, rotulado como tal) y la cámara girando despacio.

## 7. Riesgos y qué hacer
- **Coste mayor de lo medido:** bajar Nθ o recortar más el dominio. Nunca bajar la malla interior, que ya está convergida.
- **Inestabilidad numérica cerca del eje:** subir j_m.
- **El 3D no reproduce el 2D en el interior:** es un error. Parar y depurar con la prueba 2.

---

## 8. Resultado (2026-12-21): qué se cumplió del plan

| Paso del plan | Resultado |
|---|---|
| Puertas 1–4 | Todas pasan (§8.3 de `CONFIGURACION_Y_LECCIONES.md`) |
| Coste | Se eligió 30°, Nθ = 8, j_m = 10: 3.5 h reales para 1.2 ms (estimado: 2.9 h por ms) |
| Puerta 5 (corrida larga) | Interior idéntico al 2D: ṁ = 0.6315 kg/s (±2·10⁻⁶), F = 1047.8 N, Pc = 255.3 psi. Mach en el campo lejano ≤ 0.31 |
| Estructuras 3D | Crecen desde t ≈ 0.05 ms (e-folding ~0.07 ms) y saturan desde ~0.45 ms con \|w\| ≈ 100–250 m/s. La desviación típica de Mach en θ es ~0 en el interior y en el núcleo de la primera celda; llega a 0.2–0.7 en el primer disco de Mach (r ≈ 6–10 mm, justo fuera del núcleo promediado, que en el exterior es r < 6.35 mm) y en la ruptura del chorro (x > 350 mm) |
| 3D frente a 2D en el chorro | Primer disco (eje promediado en θ y en el tiempo): 67 mm tras la salida, frente a 59 mm en 2D. Segunda celda con Mach máx ~1.55 a ~155 mm, frente a ~1.5 a ~125 mm. El núcleo supersónico llega un poco más lejos en 3D |
| Calor en la pared (caso C) | Igual con datos 3D y 2D. Ver `docs/NOTAS_TECNICAS.md` |
| Render | `renders/3D/video_3d_motor.mp4` (ParaView, dos actos) |
| Continuación | La cuña se siguió después hasta 5.0 ms (251 instantes, 11.3 h más) para arrancar desde ahí la vuelta completa (`PLAN_3D_REAL.md`) |

**Cautela sobre el primer disco en 3D.** La mancha de fluctuación azimutal en x ≈ 45 mm y r ≈ 6–10 mm está pegada al borde del núcleo promediado (j_m = 10, r < 6.35 mm). Una onda de choque fuerte que se mueve un poco en θ da un ΔM grande, pero ese borde también es donde el tratamiento numérico cambia. No se debe interpretar como física fina sin una prueba con otro j_m.
