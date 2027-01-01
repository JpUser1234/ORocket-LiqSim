# Configuración del simulador y lecciones aprendidas

**Para qué sirve:** dejar por escrito cómo está montado el simulador de flujo reactivo (`cfd_axi.py` + `equilibrio.py`), qué se probó, qué falló y por qué. Así, las próximas simulaciones (en particular el paso a 3D) no repiten los mismos errores.

**Lectura mínima antes de cambiar algo:** §3 (bordes) y §5 (comprobaciones).

Detalle de las ecuaciones: [`COMBUSTION.md`](COMBUSTION.md). Primera versión: 2026-12-20. Última revisión: 2026-12-25.

---

## 1. Configuración actual

### 1.1 Entorno
| Componente | Detalle |
|---|---|
| Python | `~/.venvs/heat/bin/python` (Python 3.14) |
| JAX | 0.12 en CPU, con `jax_enable_x64` activado. **Siempre en doble precisión**: los saltos de densidad de la llama y de las ondas de choque lo necesitan |
| Cantera | **No disponible.** Cantera 3.2 se cae al importar en Python 3.14 (violación de segmento). Su rueda solo se usó como fuente de datos (ver §4, errores 1 y 2) |
| Datos del motor | Salen del Excel de HalfCatSim (`HalfCatSim_v1.3.8_MojaveSphinx - R01.xlsx`), leído con `openpyxl` (`data_only=True`). Los valores usados están copiados en `entradas.OPERACION`, con la celda de origen |

### 1.2 Parámetros físicos
| Parámetro | Valor | Origen |
|---|---|---|
| Combustible / oxidante | E85 (85 % etanol + 15 % isooctano en volumen) / N₂O líquido a 48 °F | HalfCatSim |
| O/F en la cara del inyector | 2.0 | Elegido por el usuario (HalfCatSim da 2.10) |
| Presión de estancamiento en la entrada | 255.46 psi | HalfCatSim, celda O3 |
| Presión y temperatura ambiente | 13.66 psi y 284.2 K | HalfCatSim C10 (2000 ft) y atmósfera estándar |
| Calor latente del N₂O | 208.3 kJ/kg | Hoja N2O de HalfCatSim, H_g − H_l a 48 °F |
| T de combustión de equilibrio | 1677 K | `equilibrio.py` |
| Gases de combustión | MW = 18.83 g/mol, γ = 1.297 (composición congelada) | `equilibrio.py` |
| Tiempo de combustión τ_c | 0.3 ms | **Supuesto.** Es el parámetro más incierto |

### 1.3 Opciones de `cfd_axi.py`
| Opción | Por defecto | Notas |
|---|---|---|
| `--of`, `--pc-psi` | `entradas.OPERACION` (2.0, 255.46) | Punto de operación. `cfd_cuna.py` y `cfd_3d.py` también tienen `--of`, y las tres corridas de una cadena deben llevar la misma (§9.3) |
| `--tau-ms` | 0.3 | Decide dónde se quema el gas y cuánto llega sin quemar a la tobera |
| `--h`, `--nr` | 0.5 mm, 40 | Malla interior. Ya convergida (§5) |
| `--pluma-mm` | 0 | 0 = sin chorro. Con chorro se usó 800 |
| `--r-lejos-mm` | 400 | Radio del bloque exterior |
| `--reiniciar F.npz` | — | Arranca el **interior** desde el último instante de `F` (misma malla). Así el chorro empieza con la cámara ya en régimen |
| `--continuar F.npz` | — | Sigue una corrida (los dos bloques) y guarda la serie completa |
| `--t-fin-ms`, `--dt-guardar-ms` | 6, 0.05 | Para video: 0.02–0.025 ms entre instantes |

**Salidas por defecto:**
- sin chorro, `results/cfd_combustion.npz`;
- con chorro, `results/cfd_pluma.npz` (campos `W_I`, `W_E`, `diag`, nodos de los dos bloques).

### 1.4 Costes medidos (CPU, 8 núcleos)
| Caso | Celdas | Tiempo de cálculo |
|---|---|---|
| Solo interior, malla base | 13 k | ~92 s por ms simulado. Régimen hacia 2.5 ms |
| Interior + chorro de 400 × 150 mm | 54 k | ~565 s por ms |
| Interior + chorro de 800 × 400 mm | 76 k | ~800 s por ms. 5 ms = 66 min; guardando cada 0.025 ms, el `.npz` ocupa 260 MB |
| Malla interior fina (0.35 mm) | 27 k | ~4 veces la base |

El paso de tiempo lo fijan las celdas más pequeñas, que están en la garganta (dr = 0.32 mm). Agrandar el bloque exterior con celdas que crecen casi no cambia el paso de tiempo, solo el número de celdas.

---

## 2. Cómo correr

```bash
cd src/combustion    # desde la carpeta del proyecto
# 1) cámara + tobera hasta régimen (~12 min)
~/.venvs/heat/bin/python cfd_axi.py --t-fin-ms 8
# 2) chorro, arrancando con el interior en régimen (~70 min)
~/.venvs/heat/bin/python cfd_axi.py --pluma-mm 800 --reiniciar ../../results/cfd_combustion.npz \
        --t-fin-ms 5 --dt-guardar-ms 0.025
# 3) verificación, figura y video
~/.venvs/heat/bin/python graficar_cfd.py --video
```

**Antes de cualquier corrida larga, corre 0.1–0.6 ms y revisa el campo lejano** (§5). Las dos corridas largas del chorro que salieron mal (§4, errores 6 y 7) se habrían descubierto en 5 minutos en vez de en 1 hora.

---

## 3. Condiciones de borde: qué usar y por qué

| Borde | Condición correcta | Por qué |
|---|---|---|
| Cara del inyector | **Estancamiento** (p₀, T₀, Y = reactivos). El Mach sale de la presión interior: M² = 2/(γ−1)·[(p₀/p)^((γ−1)/γ) − 1] | Un depósito a p₀ no puede entregar más energía que la que tiene. Fijar a la vez la velocidad y la presión sobredetermina un borde subsónico |
| Pared de cámara y tobera | Deslizante y adiabática: el fantasma refleja la velocidad normal con la normal **de la cara de pared de esa columna** | Ver el error 3 |
| Eje | Espejo con v → −v | Las caras sobre el eje tienen r = 0, así que no transportan flujo. El espejo solo sirve para la reconstrucción MUSCL |
| Cara del labio de la tobera (r = 25.4–31.75 mm en la salida) | Pared (espejo con u → −u) | Es el anillo de acero de la cara de salida (CAD) |
| Unión entre los bloques I y E | Fantasmas copiados del otro bloque, con nodos idénticos en el plano de salida | El flujo de esa cara sale igual desde los dos lados, así que la masa se conserva exactamente |
| **Bordes abiertos a la atmósfera** (arriba, aguas abajo, a la izquierda por encima del labio) | **Si el gas sale:** conserva su estado y su velocidad, y sale a p_amb (o se extrapola si es supersónico). **Si entra:** entra aire desde un depósito en reposo, con p₀ = p_amb y T₀ = T_amb, y el Mach sale de la presión interior | Ver los errores 6 y 7: las dos alternativas "obvias" fallan |

**El Mach de una entrada a presión no pasa de 1.** Por la cara de un depósito el gas se acelera, a lo más, hasta Mach 1; para ir más rápido hace falta un conducto que se abra. Si adentro hay menos que la presión crítica p\* = p₀·(2/(γ+1))^(γ/(γ−1)) (≈ 0.55·p₀), la cara se queda en p\* y el caudal en su máximo. Ver §16.3, lección 7.

**Regla general para cualquier borde por donde entre flujo subsónico:** se fijan las magnitudes de **estancamiento** del depósito (p₀, T₀) y la dirección; el Mach lo decide el interior. Nunca se fijan a la vez la presión estática y una velocidad copiada del interior.

---

## 4. Errores cometidos (y cómo se detectaron)

| # | Error | Síntoma | Causa | Solución / prevención |
|---|---|---|---|---|
| 1 | Cantera no funciona | Violación de segmento al hacer `import cantera` | La rueda de Cantera 3.2 para Python 3.14 está rota | Equilibrio propio en JAX (`equilibrio.py`). **Verificarlo siempre** contra una constante de equilibrio (agua-gas) y contra CEA/HalfCatSim |
| 2 | Se perdieron los datos termodinámicos | Se desinstaló Cantera antes de copiar `nasa_gas.yaml` | Mal orden de pasos | Se sacaron de la rueda con `pip download` + `zipfile`, sin instalar nada. **Copiar los datos al proyecto (`termo_nasa7.json`) antes de borrar la fuente** |
| 3 | Error de forma en la normal de la pared | `TypeError: incompatible shapes (335,2), (334,1)` | Se promediaban normales de caras vecinas, pero ya hay una normal por columna de celdas | La normal de pared de la celda (i, Nr−1) es la de su cara superior. No promediarla |
| 4 | La especie `NO` desapareció al leer el YAML | `KeyError: 'NO'` | PyYAML sigue YAML 1.1, donde `NO` es el booleano `False` (igual que `yes`, `on`, `off`) | Al leer nombres de especies, convertir `False` → `"NO"`. Leer siempre las claves como texto |
| 5 | Textos tapados en el video térmico | El reloj y la T máx no se leían | Texto blanco dentro de los ejes, sobre el acero negro y el hueco blanco | Poner los textos en el título de los ejes, no encima del mapa |
| 6 | **Chorro v1:** el dominio se llena de gas caliente | A 6 ms había productos a ~1600 K recirculando en todo el dominio de 400 × 150 mm, y el chorro se rompía después del primer disco de Mach | Los bordes abiertos usaban **aire en reposo** como estado fantasma. Con HLLC eso actúa como una pared a medias: casi no deja salir gas. Además el dominio (r = 150 mm ≈ 3 diámetros de salida) era del tamaño del vórtice de arranque | Bordes abiertos con salida extrapolada (§3) y un dominio de 800 × 400 mm con celdas que crecen |
| 7 | **Chorro v2:** el aire lejano a Mach 1–3 | Lejos del chorro, aire a Mach 1–3 y presiones de más de 40 psi, imposibles para una atmósfera en reposo | Donde entraba aire, el fantasma tenía **presión estática p_amb y la velocidad del interior**. El borde regalaba energía: si el interior empieza a moverse hacia dentro, entra más aire, y el efecto se retroalimenta | Entrada desde un depósito de estancamiento (p₀ = p_amb, T₀ = T_amb), igual que en el inyector |
| 8 | Detector de celdas de choque engañoso | Separaciones absurdas (10, 77, 29 mm…) | Buscaba picos de presión en el eje y elegía ruido de la capa de mezcla | Detectar **discos de Mach** (M > 1.5 seguido de M < 1 en 3 celdas), agrupar las detecciones a menos de 5 mm y comparar varios instantes |
| 9 | Diferencia de caudal con HalfCatSim | La simulación da ṁ = 0.63 kg/s; HalfCatSim, 1.13 kg/s con la misma Pc | No es un error. HalfCatSim aplica η_c\* = 0.6, que equivale a multiplicar T₀ por 0.36, porque c\* ∝ √T₀ y ṁ = Pc·A_t/c\* | Al comparar con HalfCatSim, decir siempre qué se fija (Pc o ṁ) y qué eficiencia se asume |

---

## 5. Comprobaciones obligatorias antes de dar por buena una corrida

| # | Comprobación | Cómo | Criterio |
|---|---|---|---|
| 1 | Equilibrio de presiones | `prueba_equilibrio` al arrancar: presión uniforme y gas en reposo | Residuo de 10⁻¹¹ o menos (se obtiene 2·10⁻¹²) |
| 2 | Química | `python equilibrio.py`, más la constante agua-gas | Conservación de átomos ~10⁻¹⁴. K(T) igual al cociente de fracciones molares. c\* a ±1 % de CEA |
| 3 | Régimen del interior | `diag`: ṁ de la tobera y Pc en los últimos 0.5 ms | Variaciones < 0.1 %. ṁ_in medio igual a ṁ_tobera ±1 % (ṁ_in oscila ±2 % por acústica en la entrada a bajo Mach; es normal) |
| 4 | **Campo lejano en reposo** | Mach máximo y rango de presión con r > 150 mm, en una prueba de 0.5 ms | Solo debe pasar la onda del arranque (Mach < 0.3, p de 13–18 psi). **Mach > 0.5 lejos del chorro = borde mal planteado** |
| 5 | Tobera frente a la teoría 1D | Presión en la pared y en el eje frente a la tobera isentrópica (gráfica en `docs/images/study/cfd_combustion.png`) | Coinciden en la cámara y al final del divergente. En la garganta difieren por la esquina viva (Cd ≈ 0.93) |
| 6 | Convergencia de malla | Malla gruesa, base y fina | ṁ ±0.4 %, empuje ±0.1 % (ya hecho para el interior) |
| 7 | Chorro frente a la teoría | Celda de choque de Prandtl-Pack: L = 1.306·D_j·√(M_j² − 1) | Orden de magnitud. La teoría es lineal y aquí hay discos de Mach, así que da celdas más largas |
| 8 | **Mirar la figura** | Antes de calcular métricas | Los dos fallos del chorro se veían a simple vista y no en las métricas del interior, que seguían perfectas |

---

## 6. Recomendaciones para el paso a 3D

1. **Mantener la estructura por bloques y añadir la dirección θ**, con condición periódica. Las mismas reglas de borde (§3) sirven tal cual.
2. **Coste: es el problema principal.** Con 48 divisiones en θ, el caso con chorro pasa de 76 k a ~3.6 M celdas: ~50 veces más, del orden de 2–3 días en esta CPU. Además, la cuña junto al eje fija un paso de tiempo muy pequeño. Opciones:
   - malla O-H en el eje (un núcleo cartesiano en el centro), para no tener celdas diminutas;
   - empezar solo con el interior (13 k × 48 ≈ 0.6 M);
   - GPU, si hay disponible;
   - una cuña de 30–90° con caras periódicas, en vez de 360°.
3. **Validar el 3D contra el 2D:** con un perfil axisimétrico, el 3D en régimen debe reproducir el 2D (ṁ, empuje, discos de Mach). Lo que difiera son inestabilidades 3D reales o errores.
4. **Probar los bordes primero**, con 0.5 ms y la comprobación 4 de §5.

---

## 7. Resultado final del chorro

Corrida v3: bordes de estancamiento, dominio exterior de 800 × 400 mm (63 k celdas) y 5 ms simulados en 66 min.

**Resultados:** `docs/images/study/cfd_pluma.png`, `renders/2D/video_cfd_pluma.mp4` y `results/cfd_pluma.npz` (260 MB).

### 7.1 Comprobaciones
| Comprobación | Resultado |
|---|---|
| Interior | Igual que sin chorro: ṁ = 0.6315 kg/s, empuje = 1047.8 N, Pc = 255.3 psi. La salida es supersónica, así que el aire de fuera no puede influir hacia atrás |
| Campo lejano (r > 150 mm) | Hasta 2 ms solo pasa la onda del arranque (Mach ≤ 0.23, 13–18 psi). Entre 2.5 y 3.5 ms el vórtice de arranque cruza esa zona (Mach ≤ 0.69, hasta 1000 K). A 4–5 ms queda en Mach ≤ 0.33. Nunca aparece aire supersónico lejos del chorro (antes de la corrección, Mach 1–3) |

### 7.2 Qué hace el chorro
- **Núcleo de la primera celda.** El gas sale a Mach ~3 (más rápido en el eje que junto a la pared, porque el divergente es cónico de 20°). Como está sobreexpandido (8.9 psi de media en la salida, frente a 13.7 psi de ambiente), se sigue expandiendo hasta **Mach 3.8 en el eje** antes de que las ondas de choque oblicuas del labio converjan sobre él.
- **Disco de Mach.** Es una onda de choque normal sobre el eje, en z ≈ −112 a −122 mm: **58–68 mm detrás de la salida**, ~1.2–1.3 diámetros de salida. Su posición oscila ±5 mm porque la capa de mezcla es inestable. Detrás del disco el gas pasa a subsónico (M ≈ 0.4) y se recalienta casi a la T de estancamiento (~1600 K), lo que se ve como un "diamante" brillante.
- **Siguientes celdas.** Hay discos más débiles en z ≈ −185/−196 y ≈ −287 mm. **Las celdas miden 72–93 mm**, y el núcleo es supersónico hasta z ≈ −450 mm (~8 diámetros de salida). Más allá, el chorro se rompe en remolinos que mezclan los productos con el aire.
- **Comparación con Prandtl-Pack** (L = 1.306·D_j·√(M_j² − 1) = 130 mm, con M_j = 2.53 y D_j = 42.8 mm). Las celdas simuladas son un 30–45 % más cortas. Es lo esperable: la fórmula viene de linealizar un chorro **casi** expandido, y aquí hay discos de Mach (choques fuertes, no lineales) y un perfil de salida no uniforme. Sirve como orden de magnitud, no como validación fina.

### 7.3 Límites de este resultado
1. **Sin viscosidad ni turbulencia modelada.** La capa de mezcla crece solo por difusión numérica e inestabilidades resueltas. En un chorro real, la turbulencia erosiona las celdas antes, así que habría menos celdas visibles.
2. **Sin postcombustión.** Los productos son ~60 % H₂ + CO en moles (mezcla rica), así que en la realidad **arden al mezclarse con el aire**. La pluma real es más caliente y más larga que la simulada, sobre todo en la capa de mezcla. Es el siguiente refinamiento físico si interesa la pluma.
3. **Arranque instantáneo.** La cámara empieza ya en régimen y la salida se "abre" en t = 0, lo que genera la onda de presión y el vórtice de arranque. No es la secuencia real de ignición.

---

## 8. 3D en cuña periódica (`cfd_cuna.py`) — configuración, costes y lecciones

Plan completo en [`PLAN_3D.md`](PLAN_3D.md). Resumen de lo que funcionó:

### 8.1 Configuración usada
| Parámetro | Valor | Por qué |
|---|---|---|
| Cuña | Θ = 30°, Nθ = 8 (Δθ = 3.75°), periódica en θ | Es el coste mínimo que todavía resuelve estructuras azimutales. Solo admite modos m = 12, 24, …, y no los modos m = 1–2 de "aleteo" o hélice del chorro |
| Núcleo del eje | j_m = 10: los 10 anillos más internos se promedian en θ tras cada etapa RK y no tienen flujo en θ | Equivale a fundir esas celdas en una sola; sin esto, las celdas junto al eje (de ancho r·Δθ → 0) obligan a un dt minúsculo. Con j_m = 6 dt = 30 ns; con j_m = 10, 37 ns |
| Dominio exterior | 450 × 200 mm (en lugar de 800 × 400 mm) | El chorro supersónico termina a ~450 mm. Recortar baja el coste ×2.5 |
| Celdas | 45.7 k (2D) × 8 = 366 k | |
| Arranque | Último instante del 2D (`cfd_pluma.npz`, 5 ms), extruido en θ, más una perturbación de v y w del 1 % en la capa de mezcla | Sin perturbación, el 3D es exactamente el 2D (simetría perfecta) |
| Tiempo simulado | 5.0 ms (251 instantes, uno cada 0.02 ms) | Primero 1.2 ms; después se continuó hasta 5 ms, que es el estado del que arranca la vuelta completa |

### 8.2 Costes medidos (CPU, 8 núcleos, float64)
| Configuración | dt | Coste |
|---|---|---|
| 30°, Nθ 8, j_m 6 | 30 ns | 3.5 h por ms |
| 45°, Nθ 12, j_m 6 | 30 ns | 5.3 h por ms |
| **30°, Nθ 8, j_m 10 (usada)** | 37 ns | **2.9 h por ms (real: 3.5 h hasta 1.2 ms y 11.3 h más hasta 5 ms)** |

### 8.3 Pruebas de puerta (`python cfd_cuna.py --pruebas`), todas antes de la corrida larga
| Prueba | Qué comprueba | Resultado |
|---|---|---|
| Equilibrio | Gas en reposo uniforme se queda quieto (términos fuente de la geometría bien balanceados) | 2·10⁻¹² |
| Consistencia 2D | Un estado axisimétrico avanza igual que en `cfd_axi.py` | 8·10⁻¹¹ (redondeo) |
| Periodicidad | Desplazar el estado en θ conmuta con avanzar | 0 |
| Simetría espejo | Reflejar θ → −θ (con w → −w) conmuta con avanzar | 1·10⁻¹⁵ |

Dentro de la corrida larga (puerta 5): ṁ, F y Pc iguales al 2D; Mach en el campo lejano < 0.5 en todo momento (máx 0.31 hasta 1.2 ms y 0.44 hasta 5 ms).

### 8.4 Lecciones nuevas
| # | Lección | Detalle |
|---|---|---|
| 9 | **El ruido de celda no siembra inestabilidades: lo borra la disipación numérica** | Con ruido aleatorio del 1 % por celda, \|w\| cayó de 57 a 3 m/s en 0.04 ms: el limitador y el HLLC amortiguan muy deprisa las longitudes de onda de 1–2 celdas. Lo que sí creció fue lo que quedó en escalas grandes: e-folding de ~0.07 ms, saturación a ~0.45 ms. **Para la próxima: perturbación modal suave** (por ejemplo, cos(m·θ) con m = 12 y una envolvente gaussiana en la capa de mezcla) y arranque ya en la fase lineal |
| 10 | **Medir el coste con un banco antes de decidir la malla** | `--banco N` da s/paso y dt reales. La estimación "a ojo" del §6 (2–3 días con 48 divisiones) se cambió por 3.5 h con una cuña recortada |
| 11 | **El interior es axisimétrico: no hace falta 3D para el calor en la pared** | El caso térmico C con datos 3D y con datos 2D da lo mismo (1191.33 K frente a 1191.33 K). El 3D solo cambia el chorro de fuera |
| 12 | **Detectar discos de Mach instante a instante es frágil en 3D** | Las estructuras azimutales crean caídas de Mach en el eje que no son discos. Usar el Mach en el eje **promediado** en θ y en el tiempo |

### 8.5 Cómo correr
```bash
cd src/combustion    # desde la carpeta del proyecto
P=~/.venvs/heat/bin/python
$P cfd_cuna.py --pruebas --nt 4 --jm 6                  # puertas (~2 min)
$P cfd_cuna.py --banco 20 --theta-deg 30 --nt 8 --jm 10 # coste (~1 min)
nohup $P cfd_cuna.py --theta-deg 30 --nt 8 --jm 10 --t-fin-ms 1.2 --dt-guardar-ms 0.02 > cfd_cuna.log 2>&1 &   # ~3.5 h
$P cfd_cuna.py ... --t-fin-ms 5 --continuar             # sigue desde results/cfd_cuna/reinicio.npz
# Si la carpeta de salida ya tiene una corrida, se detiene: --continuar, --salida OTRA o --sobrescribir
cd ../.. && $P src/sim/termico_acoplado.py       # caso térmico C con la pared del 3D (~30 s); "2d" para usar cfd_pluma
$P src/combustion/graficar_cuna.py         # docs/images/study/cfd_cuna.png y termico_casoC.png
pvbatch src/sim/render_3d.py --prueba && pvbatch src/sim/render_3d.py   # renders/3D/video_3d_motor.mp4 (~20 min)
```

## 9. 3D de vuelta completa (`cfd_3d.py`)

### 9.1 Resultado (Modal A100, 2026-12-25)
48 celdas en θ, 2.19 M celdas, 2.0 ms desde la cuña a 5 ms: 81 instantes en 993 s de cálculo (`results/cfd_3d_modal/`).

| Comprobación | Resultado |
|---|---|
| Interior | ṁ = 0.6315 kg/s, F = 1047.8 N y Pc = 255.3 psi en todos los instantes: igual que el 2D y la cuña |
| Campo lejano | Mach < 0.5 salvo un instante (0.503 a 1.20 ms). No es un borde mal planteado: es gas del chorro (40 % productos) que va hacia fuera en r = 151 mm, justo donde empieza la zona de medida y a 48 mm del borde. A 2 ms el máximo es 0.18 |
| Modo m = 1 (centro del chorro fuera del eje) | Crece hasta ~16 mm a 1.2 ms y se satura: desde 1.55 ms oscila entre 13 y 18 mm. No crece sin límite |
| \|w\|máx | Hasta ~1000 m/s |
| Presión mínima | Ningún instante guardado toca el piso de 100 Pa. **Pero entre 0.85 y 1.43 ms hay celdas a 115–370 Pa** (hasta 173 por debajo de 2000 Pa, de 1.56 M) en los anillos filtrados, r = 3.5–4.8 mm: es el limitador de la lección 13 trabajando. Después desaparecen |

**Qué significa.** El motor por dentro es axisimétrico; el chorro no. La cuña no puede ver el descentrado, porque solo admite modos m = 12, 24…

**Límite.** 2 ms alcanzan para ver que el modo se satura, pero no para medir su frecuencia ni promedios fiables del chorro. La p y la T puntuales junto al eje (r < 5 mm) entre 0.85 y 1.43 ms no son de fiar, por las celdas del limitador.

### 9.2 Lecciones del filtro

**Lección 13: un filtro espectral no preserva la positividad.** El núcleo del eje se filtra recortando modos de Fourier en θ. Recortar una serie de Fourier es promediar con el núcleo de Dirichlet, que tiene lóbulos negativos; ante un salto brusco produce el rebote de Gibbs (~9 % del salto, no baja con más modos). Mientras el chorro estaba centrado no había saltos en θ. Cuando el modo m = 1 lo descentró ~7 mm, el disco de Mach empezó a cortar los anillos del eje de lado, la energía interna filtrada quedó negativa, la presión cayó al piso de 100 Pa y la solución divergió (t ≈ 0.90 ms). Las pruebas de puerta no lo veían porque todas usaban campos suaves.
- **Arreglo:** limitador de positividad por anillo (Zhang–Shu) después de cada filtrado; detalles en `PLAN_3D_REAL.md` y en el docstring de `positivo()`.
- **Regla general:** toda operación que mezcle celdas con pesos que pueden ser negativos (filtros espectrales, interpolación de alto orden) necesita un limitador que lleve el resultado hacia la media del conjunto, que siempre es física. Y cada prueba de puerta debe incluir un caso con discontinuidad, no solo campos suaves.

**Lección 14: el piso de presión esconde el problema.** `prim()` recorta la presión a 100 Pa. Eso evita NaN inmediatos pero fabrica energía y deja que el error crezca sin avisar. Diagnóstico: si `p_min` llega a 100 Pa en un instante guardado, hay un estado no físico. Conviene vigilar `p_min` en el diagnóstico.

### 9.3 Cadena de arranques: O/F y geometría

**Lección 15: un reinicio solo vale para su gas y su malla.** El reinicio guarda variables conservativas, y la energía lleva dentro el calor químico: ρE = ρc_v·T + ρY·q + ½ρ|u|². Al leerlo se despeja T = (E − Y·q − ½|u|²)/c_v. Si q es el de otra O/F, T sale mal y nada avisa. Hasta el 2026-12-25 `cfd_cuna.py` y `cfd_3d.py` llevaban O/F = 2.0 escrita en el código, así que no se podía correr en 3D el caso de 2200 K.
- La O/F es ahora `--of`, y por defecto la de `entradas.OPERACION`.
- `comprobar_origen` compara O/F, Pc y nodos del estado de partida con los de la corrida, y se detiene si no coinciden. Los reinicios que viajan a Colab y Modal llevan esos datos dentro.
- La cadena completa para otra O/F u otra geometría es: `cfd_axi.py` → `cfd_axi.py --pluma-mm 800 --reiniciar …` → `cfd_cuna.py --desde …` → `cfd_3d.py --desde …`, todas con la misma `--of` y la misma `MOTOR_GEOMETRIA`.
- Se probó de punta a punta a O/F 2.6 con unos pocos pasos por etapa. **Todavía no hay una corrida 3D larga a 2200 K.**

### 9.4 Coste

**Equipo remoto:** Colab T4 1.6 h/ms; Modal A100 0.024 s/paso ≈ 8.5 min/ms (`src/remote/remoto_modal.py`). Al guardar en carpetas de red (Drive) hay que reintentar: una escritura fallida detuvo la primera corrida en Colab.

---

## 10. Corrida 2D a Tc = 2200 K (2026-12-25)

**Por qué O/F = 2.6.**
- El proyecto se llamaba "Motor 2200K" por el supuesto inicial del térmico.
- Con E85/N₂O a 255 psi, la O/F que da esa T en el equilibrio es 2.6. Tabla de Tc contra O/F con el mismo equilibrio:

| O/F | 2.0 | 2.2 | 2.4 | 2.5 | 2.6 | 2.8 | 3.0 | 4.0 |
|---|---|---|---|---|---|---|---|---|
| Tc (K) | 1677 | 1868 | 2042 | 2123 | 2200 | 2343 | 2473 | 2927 |

Es la única forma física de subir Tc con estos propelentes. Escalar el calor liberado sin cambiar la mezcla violaría la conservación de energía.

**Comando** (solo cámara y tobera, sin chorro; para la pared basta el interior):
```bash
cd src/combustion && ~/.venvs/heat/bin/python cfd_axi.py --of 2.6 --t-fin-ms 8 --salida ../../results/cfd_tc2200.npz
```
- **Coste:** 8 ms en 964 s con 8 núcleos, unos 2 min por ms.
- **Estado del gas:** γ_p = 1.269, MW_p = 20.80 g/mol, q = 3.84 MJ/kg.
- **Régimen** desde ~1.5 ms: Pc = 255.3 psi, ṁ = 0.577 kg/s (0.632 a O/F 2), F = 1054 N (1048 a O/F 2). El gas más caliente pasa menos masa por la misma garganta, porque ṁ = Pc·A_t/c* y c* crece con √T.
- **Productos** (fracción molar): N₂ 0.33, CO 0.24, H₂ 0.24, H₂O 0.15, CO₂ 0.03. A 17.6 bar eso da p_H₂O = 2.6 bar y p_CO₂ = 0.5 bar, que son los que radian (ver README §3.6).

**Lección 16.**
- La salida del CFD ya no tiene que llamarse `cfd_pluma.npz` para alimentar el térmico.
- `src/sim/termico_acoplado.py` acepta la ruta de cualquier salida de `cfd_axi.py`, y lee O/F y Tc del propio archivo.
- `modelo_gas` ahora guarda la composición completa de los productos (`x_productos`), para que la radiación no tenga que recalcular el equilibrio.

---

## 11. CFD general sobre la geometría importada (`cfd_general.py`, usado por el programa) — 2026-12-25

### 11.1 Configuración
- Malla: celdas cuadradas de lado h en (s, r) sobre el corte meridiano del gas (`src/app/mallador.py --tipo 2d`). Una celda es de gas si su centro cae dentro del corte. Cada cara entre gas y no-gas toma el grupo del tramo más cercano.
- Estado: ρ, u, v, p, Y_ox, Y_comb, Y_aire, w (u_θ). Los productos son el resto. Cada especie tiene cp y R constantes: vapores de reactivos a T_ref y productos en equilibrio a la O/F de la reacción.
- Numérica: la misma que `cfd_axi.py` (HLLC, MUSCL minmod, SSP-RK2). Junto a un contorno se usa primer orden: la pendiente se anula si una vecina no es gas.
- Contornos: los de la §3, cara por cara. La entrada de caudal es un **flujo impuesto**: G = ṁ/A con el área de la malla, así que entra exactamente ṁ. p sale del interior y la velocidad es normal, más u_θ = u_n·tan α si hay giro.
- Giro: fuente (p + ρw²)·h² en la ecuación radial y −ρ·v·w·h² en la tangencial (por radián). Juntas conservan r·u_θ.
- Mezcla: difusión turbulenta de especies y calor con D_t constante (Le = 1). En la energía va Σ h_k·J_k. Por estabilidad, Δt ≤ 0.2·h²/D_t.
- Reacción: `--reaccion` elige un preset de `entradas.REACCIONES` (por defecto, el activo). Corren E85/N₂O y etanol/N₂O; los que no tienen el cp del vapor o son criogénicos se detienen con el motivo. `--continuar` se niega si cambian la reacción, la O/F, la Pc o los grupos.
- Tapas fuera del eje: entran como un anillo con el área del orificio que da a la cámara. Si el anillo es más fino que la celda, su cara se abre en la fracción φ = A/A_celda: φ·(flujo de entrada) + (1 − φ)·(flujo de pared).
- Con recinto: la Pc se promedia solo del lado del motor, y el empuje y `mdot_boca` se miden en las caras de la boca.

### 11.2 Comprobaciones hechas
- Equilibrio de presiones (p uniforme, gas quieto, todo pared): residuo 2·10⁻¹⁶.
- Áreas de entrada en la malla (motor de prueba, h 0.5 mm): anillos de 138.23 mm² y 128.81 mm², iguales a π(r₂² − r₁²). El caudal impuesto entra exacto: 0.764 y 0.364 kg/s en todos los instantes.
- Volumen de la malla: V = 2π Σ r h² = 305.9 cm³ (h 0.25 mm) contra 303.7 cm³ del gas.
- Con recinto y sin él (tapas del motor de prueba, h 0.5 mm, p₀ 300 psi, 2026-12-26): a 0.45 ms, Pc 158.1 contra 158.4 psi, caudal por la boca 0.399 contra 0.401 kg/s y empuje 588 contra 578 N (1.7 %).
- Entrada de caudal por una cara abierta al 20 % (9.35 mm²): entra 0.300 kg/s de los 0.3 pedidos.
- `modelo_gas` para cualquier preset contra la versión anterior, solo E85, a O/F 2 y 2.6: diferencias ≤ 7·10⁻¹⁰.

### 11.3 Costes (CPU, 8 núcleos, float64)
- 388 × 75 celdas (16.5 k de gas, h 0.5 mm): 15 ms por paso y Δt ≈ 70 ns, o sea ~3.5 min por ms simulado. Con el paso compilado (§19), ~45 s.
- Los fantasmas se calculan solo en las caras de contorno y HLLC solo en las caras activas. Antes de eso eran 40 ms por paso.
- XLA en CPU casi no reparte los bucles fusionados entre núcleos: con 1 núcleo tarda solo 1.9 veces más que con 8.

### 11.4 Lecciones
1. **Los reactivos entran como gas.** Un orificio dimensionado para líquido se ahoga con vapor. Por ejemplo, 0.764 kg/s de N₂O en vapor por Ø5.1 mm piden ~2000 psi aguas arriba (ṁ = p₀·A·√(γ/(R·T₀))·(2/(γ+1))^((γ+1)/(2(γ−1)))). En la corrida, el múltiple ya iba por 1346 psi. Conviene poner las entradas en la cara del inyector, con el área por donde sale el propelente ya vaporizado, y no en los puertos de alimentación.
2. **Euler puro no mezcla.** Con oxidante y combustible por entradas separadas, sin D_t no hay combustión (solo mezcla numérica). Con D_t, el tiempo de mezcla es t ≈ L²/D_t. Con anillos a 9 mm y D_t = 0.01 m²/s salen ~8 ms, mucho más que el tiempo de estancia: la cámara se llena de reactivos fríos y la Pc cae. Para un chorro redondo, ν_t ≈ 0.03·U·b (b = semiancho), y D_t = ν_t/Sc_t con Sc_t ≈ 0.7. Alternativas: entrada premezclada ("Mezcla a la O/F") como en `cfd_axi`, o entradas más intercaladas.
3. **"Pc" en una geometría cualquiera.** Promediar junto a las entradas mezcla la presión del múltiple con la de la cámara. Ahora la Pc es la media donde el gas quemado va lento (Mach < 0.3, Y_p > 0.5), y cada entrada reporta su presión de alimentación aparte (ΔP del inyector).
4. **gmsh desde un hilo que no es el principal** (el servidor del programa) falla con "signal only works in main thread". Hay que llamar `gmsh.initialize(interruptible=False)` en ese caso (ya está en `src/geometry/leer_step.py`).
5. **El recinto no puede envolver al motor.** La primera versión era una caja de aire alrededor de todo. Ese aire llegaba a los puertos por detrás, las tapas dejaban de ser borde del gas y no se les podía poner una entrada (el volumen salía de 2323 cm³). Ahora el motor se cierra con todas las tapas, se comprueba la fuga, y el recinto empieza en la boca.
6. **Los parámetros de un grupo no van dentro de la malla.** Iban copiados en `malla_2d.npz`: cambiar p₀ después de mallar no hacía nada, y nada lo decía. Ahora la malla guarda qué caras son de cada grupo, y p₀, ṁ, T y el tipo se leen de `proyecto.json` al correr. Si cambian las caras o el gas, la corrida no arranca.
7. **El área de una entrada es la de su orificio más estrecho, no la de la tapa.** El conducto de la Tapa 3 va de 55.9 a 9.35 mm². Con p₀ fija y el área de la tapa entraban 0.321 kg/s de combustible; con la del orificio, 0.046. Y un anillo menor que la celda no puede ocupar la cara entera: por eso la apertura parcial.
8. **Empuje con pluma: en la boca, no en el borde lejano.** En el borde del recinto cruza también el aire que el chorro empuja. A 0.4 ms, el "caudal de salida" marcaba +4.4 kg/s (entrando) y el empuje 1001 N, contra unos 590 N en la boca. Las dos medidas solo coinciden en régimen.

---

## 12. CFD 3D sobre la geometría importada (`cfd_general_3d.py`, Corrida 3D del programa) — 2026-12-25

### 12.1 Configuración
- Malla: vóxeles de `src/app/mallador.py --tipo 3d`. Solo se guardan las celdas de gas (en el motor de prueba, el 27 % de la caja). Cada cara de contorno conserva la **normal real** del CAD y la cara de la que viene.
- Mismo gas, reacción, D_t, HLLC + MUSCL y SSP-RK2 que la §11, en cartesianas. No hay fuentes geométricas ni variable de giro.
- Entrada de caudal sobre una escalera: cada escalón recibe G·|n·e|·h², con G = ṁ / Σ|n·e|·h². La proyección de la escalera sobre n mide lo mismo que la cara, así que entra exactamente ṁ y con la dirección real. El giro es alrededor del centro de cada cara del CAD.
- float64 por defecto (regla de la §1.1). Con `--precision 32` tarda casi la mitad; a 0.02 ms, Pc, empuje, caudales, T y p mín salen iguales en todas las cifras del registro, pero no se comprobó en corridas largas. La comparación con el 2D de la §12.2 se hizo en float32.

### 12.2 Comprobaciones hechas
- Puertas (`--pruebas`, en 32 y 64 bits): conservación en caja cerrada, quemado en proporción O/F, tubo de Sod contra la solución exacta (error medio 0.0043), isotropía x/y/z, ṁ y par del giro en la entrada, balance de masa.
- Tubo oblicuo a los tres ejes (sin eje declarado): volumen al 0.07 %, ṁ exacto, dirección de entrada a 0.05° de la real.
- Motor de prueba contra el 2D, los dos con h = 1 mm, a 0.1 ms: Pc 245.6 contra 244.9 psi, empuje 983 contra 994 N, ṁ de salida 0.738 contra 0.750 kg/s. En la cámara la presión por sección difiere menos de 1 %.
- Con las tapas como entradas (h 1 mm): Entrada O 164.0 mm² y Entrada F 56.0 mm² en la malla, contra 160.0 y 55.9 en el CAD. Corrida de 33 pasos sin NaN ni piso de presión.
- **Sin comprobar:** el régimen (0.1 ms es todavía el transitorio de arranque), la convergencia con h en 3D y un inyector no axisimétrico real.

### 12.3 Costes (CPU, 8 núcleos, h = 1 mm, 304 mil celdas)
- float32: 0.16 s por paso, Δt ≈ 117 ns, ~22 min por ms simulado. float64: 0.29 s por paso, ~41 min por ms. Con el paso compilado (§19), 0.044 s y ~7 min.
- El coste va como 1/h⁴: con h = 0.5 mm serían ~16 veces más (~6 h por ms, estimado, no medido).
- Memoria medida (máximo del proceso): 1.0 GB con 0.30 M de celdas y 3.4 GB con 1.66 M en float64; 0.8 y 2.2 GB en float32. O sea ~0.6 GB de base más 1.76 kB por celda (1.03 en float32). La estimación anterior, de 0.5 kB por celda, se quedaba muy corta.

### 12.4 Lecciones
1. **Volúmenes muertos.** La ranura anular de detrás de la garganta (unida al gas por una rendija más fina que la celda) queda en la malla 3D y no en la 2D. Guarda la presión inicial y engaña a los promedios por sección: en s = −18 mm daban 161 psi en vez de 118. Al comparar 2D y 3D hay que promediar solo dentro del radio de la pared.
2. **Entradas finas.** Con h = 1 mm el anillo de combustible (1 mm de ancho) mide 145 mm² en la malla contra 129 en el CAD. El ṁ es exacto igual, pero la velocidad de entrada sale 11 % menor. Se necesitan 2 o 3 celdas a lo ancho.

---

## 13. Paredes, salida, régimen y térmico de la geometría importada — 2026-12-26

### 13.1 Configuración
- **Opciones de contorno nuevas** (`cfd_general.py`, `cfd_general_3d.py`): pared con rozamiento, a temperatura fija o con la del térmico (`fuente_pared`); salida no reflejante (`cond` = 1). Las de siempre dan resultados idénticos bit a bit a los de antes.
- **Régimen** (`--parar-regimen 0.01`): |ṁ_sale − ṁ_entra|/ṁ_entra y la deriva de Pc, promediadas durante un tiempo de residencia m/ṁ, por debajo del 1 %.
- **Térmico** (`src/sim/termico_general.py`): vóxeles por cuerpo, conducción explícita en energía, gas congelado en el último instante del CFD.

### 13.2 Comprobaciones hechas
- Calor y roce de la pared sobre un cono de 17° contra la integral a mano: calor −1.8, −0.9 y −0.4 % y roce −4.4, −2.3 y −1.3 % con h de 1, 0.5 y 0.25 mm. El error baja a la mitad con h: primer orden, por la escalera.
- Eco de un pulso de 1000 Pa en la salida: 788 Pa con presión fija, 11 Pa con la no reflejante. Un exceso de 5 % en todo el tubo baja a 0.4 % en 8 viajes de onda; con presión fija sigue en 4.3 %.
- Motor de prueba con pared a 600 K y rozamiento hasta régimen (9.9 ms): se detiene solo y Pc y empuje cambian menos del 1 %. En esa corrida la cámara está casi sin alimentar (15 psi), así que **no** sirve para estimar las pérdidas de un motor a plena presión.
- LOX/LH₂ armado como reacción personalizada contra el preset: misma Tc (3333 K) y mismo c* (2301 m/s).
- Las del térmico están en `docs/MANUAL.md`.

### 13.3 Lecciones
1. **Una escalera de vóxeles falsea la masa y el área.** El área de una pared inclinada sale hasta √3 veces mayor. Corregir cara por cara con |n·e| dejaba un 3 % de error; repartir los trozos de área del CAD entre las caras cercanas lo deja en 0.03 %.
2. **Un hueco más fino que el vóxel no existe.** La pared mojada parecía faltar un 16 a 21 %: eran ranuras entre piezas que la malla cierra. Ahora se miden y se avisa.
3. **Medir en la primera celda engaña.** La escalera la frena. El calor y el roce se calculan con el gas de una celda más adentro y se le quitan a la de la pared.
4. **Guardar en orden.** La serie se escribe antes que el estado. Si el proceso muere entre las dos, al continuar salía un cuadro repetido: ahora se recorta la serie al instante del estado.
5. **El rozamiento no quita energía, solo impulso.** La pared no se mueve, así que la fuerza no hace trabajo: la energía cinética perdida queda en el gas como calor.
6. **Un servidor viejo vivo engaña a la ventana nueva.** El 404 y la carga sin fin salieron de reutilizar un proceso anterior, trabado fusionando un STEP. Al arrancar se compara la versión del código, y gmsh va en un proceso que se puede matar.

## 14. Eje a mano, 2D plano y cuña de la geometría importada — 2026-12-26

### 14.1 Configuración
- **Eje:** el automático (la recta que cruzan las normales de más área) o uno dado, {o, a}. De él salen s y r, la cuña, el sentido del giro y la dirección del empuje.
- **2D plano** (`cfd_general.py` con una malla que trae `corte`): plano entero, y con signo, prismas de fondo L. V = h²·L y S = h·L, así que desaparecen los términos de curvatura (p/r y ρu_θ²/r), que vienen de que en un anillo la cara de afuera es mayor que la de adentro.
- **Cuña** (`cfd_general_3d.py --cuna`, celdas de `malla_cuna.py`): (s, r, θ) con un número de celdas en θ propio de cada anillo, potencia de 2. La vecina de la última celda es la primera. Velocidades axial, radial y tangencial; las fuentes +(p + ρu_θ²)/r y −ρu_r·u_θ/r aparecen porque los ejes radial y tangencial giran con θ.
- **Cada corrida guarda su malla** (`malla.npz`, `gas_seccion.json`) y todo lo que la dibuja o la usa lee esa copia.

### 14.2 Comprobaciones hechas
- El 2D axisimétrico y el 3D cartesiano dan lo mismo bit a bit que antes de estos cambios.
- 2D plano: con un corte simétrico, el resultado es simétrico (T idéntica, v opuesta a 2.5·10⁻¹⁴).
- Cuña con un estado axisimétrico: igual al solver 2D (1.7·10⁻¹⁴) con giro, reacción y difusión. Gas quieto a presión uniforme: residuo 2.4·10⁻¹⁶. Cerrada: masa y energía constantes. Cuña de 180° contra la de 90°: 1.1·10⁻¹⁴.
- Cuña contra 3D, motor de 4 agujeros, h = 1 mm, 0.12 ms: Pc 230.2 y 229.6 psi, empuje 283 y 290 N. El térmico a partir de cada una: 677 y 681 K al final.
- Cuña contra 3D con pluma, pared a 600 K, rozamiento y giro, h = 1.5 mm, 0.05 ms: Pc −0.3 %, calor +4 %, rozamiento −1 %, empuje +6 %. Es una malla gruesa y un instante del arranque.
- Parar y continuar la cuña da los mismos números que correrla seguida.
- **En una GPU real** (Modal, A100 de 40 GB, 4 agujeros, vapor, h = 0.5 mm, 4 ms; media de los últimos 0.5 ms): Pc 56.2 psi en la cuña y 55.7 en el 3D (+1.0 %), empuje −0.3 %, masa de gas +0.7 %, T máxima −4.3 %. La cuña: 174 mil celdas, 2.4 ms por paso, 0.13 USD. El 3D: 662 mil, 7.7 ms por paso, 0.37 USD.

### 14.3 Lecciones
1. **La escalera de vóxeles frena el giro en los agujeros finos.** El giro empuja contra los escalones de la pared como contra los dientes de un engranaje, y eso le quita momento angular sin que haya rozamiento. Agujero de Ø6 mm, pared lisa, 0.015 ms; momento angular dentro del gas entre el caudal, el radio medio y el tiempo:

   | h (mm) | Cuña (m/s) | 3D (m/s) |
   |---|---|---|
   | 1.5 | 145 | 45 |
   | 1.0 | 146 | 68 |
   | 0.75 | 146 | 73 |

   En la cuña la pared del agujero es redonda y el valor no depende de h. El 3D sube al afinar, pero despacio. No sacar conclusiones de un swirl en la Corrida 3D sin esta comparación.
2. **Un umbral sobre un valor que es cero exacto lo decide el redondeo.** La prueba de 180° contra 90° fallaba porque el estado inicial usaba cos(4θ) > 0 en celdas donde cos(4θ) = 0. En las pruebas, desfasar el patrón.
3. **Dos corridas que se comparan llevan el mismo Δt.** Si cada una elige el suyo, la diferencia mezcla el error del paso con lo que se quiere medir.
4. **Un resultado se lee con su propia malla.** Al volver a mallar, los cuadros viejos se dibujaban con la máscara nueva.
5. **Un promedio sin celdas no es cero.** La Pc se promedia en gas quemado y lento; con la cámara apagada no había ninguna celda y salía 0 psi con 16 psi reales. Ahora se promedia el gas lento.
6. **Antes de los ~0.15 ms la garganta no ve la presión de la cámara.** Una onda tarda eso en recorrerla (L/c). En un arranque, el caudal de garganta se compara con Γ·p₀·A/√(R·T₀) usando la p₀ local: a 0.1 ms eran 170 psi, y no los 263 del fondo.

---

## 15. Inyección líquida y fusión del metal — 2026-12-27

### 15.1 Configuración
- **Líquido** (`gotas.py`): paquetes de gotas con posición, velocidad, tamaño y temperatura, encima de la malla de gas. Después de cada paso de gas se mueven las gotas y lo que pierden (masa, cantidad de movimiento, energía) se le suma a la celda donde están. Las leyes y su origen están en la cabecera del archivo; las propiedades, en `entradas.LIQUIDOS`, y los ajustes, en `entradas.GOTAS`.
- **Una entrada líquida es pared para el gas.** Lo que entra lo ponen las gotas.
- **La energía empieza en el líquido.** El calor de reacción se ajusta para que los líquidos, a la temperatura de su ficha, quemen justo a la Tc del equilibrio. Con gas en las entradas nada cambia: los números son los mismos bit a bit.
- **Fusión** (`src/sim/termico_general.py`): e(T) = ∫c dT + L·f(T), con f de 0 a 1 entre solidus y liquidus. Se avanza e, y T sale de invertirla.

### 15.2 Comprobaciones hechas
- 15 puertas (`python src/combustion/gotas.py --pruebas`, ~1 min): presión de vapor contra tablas; arrastre y ley d² contra su solución; masa, energía y cantidad de movimiento a redondeo; Tc de E85 + N₂O (2123 K) y LH₂ + LOX (3329 K); ebullición súbita del N₂O contra el balance de energía; salida, paredes, cono; y guardar, leer y seguir, bit a bit.
- Fusión contra la solución de Neumann: el frente queda a menos de 0.3 celdas (4.6, 2.2 y 0.7 % con h = 1, 0.5 y 0.25 mm).
- LH₂ + LOX, los dos líquidos y con giro en el LOX, cuña de 22 mil celdas, 3 ms en Modal: estable, 0.04 USD.
- Cuña contra 3D con líquido: 4 agujeros, N₂O 0.10 kg/s y E85 0.04 kg/s. Hasta los 2 ms coinciden al 1 %. A los 4 ms el 3D da 13 % más de Pc, igual con h = 0.5 que con h = 1 mm. A los 14 ms (h = 1 mm) la diferencia bajó a 6 % en Pc y empuje, y a 2 % en lo que se evapora; ninguna de las dos había llegado al 1 % de régimen. **Ese 6 % está sin explicar.** Con h = 1 mm, el conducto central mide 32.0 mm² en vóxeles y 28.3 en la cuña, que puede ser parte.

### 15.3 Lecciones
1. **Un arranque a punto de apagarse amplifica cualquier diferencia.** Los reactivos fríos casi apagan la cámara a los ~2.7 ms y después se recupera sola: más caliente, más evaporación, más calor. Dos corridas que se recuperan con 0.6 ms de diferencia parecen dos motores distintos si se comparan a los 4 ms. Con líquido, simular al menos 10 ms y comparar cerca del régimen.
2. **Una explicación que cuadra no está probada.** La diferencia entre la cuña y el 3D parecía venir de que la cuña obliga a que los sectores sean iguales (en el 3D la asimetría medida era de 4 a 14 %). Se probó con la misma malla en 4, 2 y 1 sectores: Pc 32.5, 32.6 y 32.7 psi. No era eso.
3. **Una gota se atasca en los escalones.** Con la pared hecha de celdas, quitarle la velocidad de la coordenada tapada la dejaba quieta en cada escalón del cono: el 7 % del E85 estaba parado. Ahora pierde la velocidad que va contra la normal del CAD y resbala. Aquí cambió la Pc menos de 1 %, pero sin eso el líquido se acumula en el convergente.
4. **El tamaño de gota manda en una cámara corta.** t = d²/K: con K ≈ 0.9 mm²/s, el E85 de 62 µm tarda ~4 ms y a 26 m/s necesita ~110 mm. La cámara de prueba mide 55 mm: a los 14 ms, un tercio del caudal sale sin evaporar y la Pc es de 43 psi, contra más de 56 con vapor. Antes de sacar conclusiones, medir o pedir el D32 del inyector.
5. **La energía no se puede soltar de golpe.** Evaporar en un paso todo el N₂O sobrecalentado da golpes de presión de una celda. Hace falta una rapidez finita (Adachi).

## 16. Malla 3D adaptativa y refrigeración con líquido — 2026-12-27

### 16.1 Configuración
- **Malla** (`src/app/mallador_arbol.py`, ajustes en `entradas.MALLA_ADAPTATIVA`): octree con lado H₀/2^l, relación 2:1 entre vecinas, 8 celdas a través de cada conducto. Un hueco con menos de 2 celdas a través se cierra. La garganta se compara con el CAD y se rehace si se aparta más de 2 %.
- **Solver** (`src/combustion/cfd_arbol.py`): el mismo esquema que el uniforme, con los flujos en las caras finas. Con celdas iguales da el mismo dU/dt a 6·10⁻¹⁶.
- **Seguir al flujo** (`--seguir 1.0`): cada 100 pasos parte donde el salto relativo de una vecina a la de enfrente pasa de 0.12 y junta por debajo de un cuarto de eso.
- **Refrigeración** (`src/sim/refrigeracion.py`, ajustes en `entradas.REFRIGERACION`): el líquido se marcha a lo largo del canal en cada paso del térmico, como casi permanente: cruza el canal en milisegundos y la pared tarda segundos.

### 16.2 Comprobaciones hechas
- Puertas: `python tests/pruebas_arbol.py` (8 grupos: `sigue choque igual cerrada lineal sod onda entrada`), `src/sim/refrigeracion.py --pruebas`, `src/sim/termico_general.py --pruebas` (7 casos).
- Adaptativa contra uniforme, motor de prueba con garganta de Ø14 mm, 0.5 ms desde 100 psi (Pc en psi):

  | Malla | garganta contra el CAD | 0.1 ms | 0.2 | 0.3 | 0.4 | 0.5 | tardó |
  |---|---|---|---|---|---|---|---|
  | uniforme 1 mm | +1.7 % | 92.77 | 82.16 | 72.99 | 67.56 | 63.66 | 546 s |
  | uniforme 2 mm | −16.4 % | 93.84 | 85.24 | 79.49 | 74.40 | 70.35 | 36 s |
  | adaptativa 2 → 1 mm, garganta sin corregir | −16.4 % | 93.84 | 85.53 | 78.03 | 73.39 | — | — |
  | adaptativa 2 → 1 mm, garganta corregida | +1.7 % | 92.76 | 82.20 | 73.05 | 67.17 | 63.68 | 127 s |

  El empuje a 0.5 ms queda en 81.4 N contra 84.4 (−3.6 %).
- Motor con camisa (`cad/demo/motor_refrigerado.step`), 304, 4 s encendido, el mismo gas (2D, 1 ms, aún sin régimen):

  | Etanol | lado del gas | exterior | sale a | presión | calor |
  |---|---|---|---|---|---|
  | sin líquido | 970 K | 931 K | — | — | — |
  | 0.094 kg/s | 944 K | 820 K | 304 K | 600 → 599 psi | 1.4 kW |
  | 2.0 kg/s | 641 K | 394 K | 300 K | 600 → 311 psi | 7.4 kW |

  Con todo el combustible del motor (0.094 kg/s) casi no enfría: en una camisa de 1.5 mm va a 0.55 m/s, laminar. Enfriar pide velocidad, no solo caudal: h ∝ u^0.8/D_h^0.2, así que hacen falta canales angostos.

### 16.3 Lecciones
1. **Que dos mallas coincidan no prueba que estén bien.** La adaptativa daba lo mismo que la uniforme de 2 mm porque las dos tenían la garganta 16 % más chica. Lo que pesa en la Pc es A_t, y hay que medirla.
2. **Una holgura del CAD es un desvío de gas.** Entre un inserto de garganta y su carcasa había 0.19 mm: 23 mm², el 4.5 % de la garganta. En el motor la tapa el O-ring, que no está en el CAD. Por eso se cierra.
3. **Mojado es lo que ve el gas, no lo que está cerca.** Buscar gas a menos de 3.9 mm contaba la cara de afuera de una camisa, al otro lado de una pared de 2 mm: 54 a 62 % más área y más calor. Ahora la línea entre la cara y el gas no puede cruzar metal.
4. **Las caras del CAD no siempre están orientadas hacia afuera.** Un área calculada con ½∮ r×dr se cancelaba a medias. Contar cruces (par o impar) no depende de la orientación.
5. **En CPU, escribir disperso en un arreglo cuesta ~40 ns por número.** Rellenar de más las listas de los cambios de tamaño hacía el paso 7 veces más lento (131 contra 19 ms). Cambiarlas por lecturas de tablas fue peor en mallas grandes (1400 contra 780 ms): se midió con el motor real antes de elegir.
6. **Si el número de celdas cambia durante la corrida, no sirve para reconocer la malla.** "Traer resultados" rechazaba corridas buenas. Se compara `celdas_malla`, la del CAD.

7. **Una entrada a presión daba menos caudal cuanto más vacío había adentro.** El Mach salía de la presión interior sin límite: arrancando en aire, Mach 2.5 y 52 % menos caudal que el sónico. Además no se recuperaba, porque en una entrada supersónica lo de adentro ya no influye. Se vio con 400 psi afuera y 27 psi en la cara. Ahora un tubo recto da el caudal sónico a 0.1 % (puerta en `cfd_general_3d.py --pruebas`). **Corridas afectadas:** las de entrada a presión en las que la «p» de una entrada quede muy por debajo de la mitad de su p₀; por ejemplo, la 2D de `demo_motor_3ms` («Entrada O», 18 a 31 psi). Hay que repetirlas. Los solvers del motor de `entradas.py` (`cfd_axi.py`, `cfd_cuna.py`, `cfd_3d.py`) usan la misma fórmula, pero arrancan con la cámara llena y no llegan a ese caso.
8. **La Pc de la serie puede no ser la de la cámara.** Se promedia el gas quemado y lento; si todavía no hay, todo el gas lento del motor, y ahí entra la alimentación, que ocupa poco pero está a mucha más presión que la cámara. En una corrida la serie subía a 38 psi y caía a 19 a los 2.7 ms; la cámara, medida en los cortes, iba de 14 a 19 psi sin saltos. **Corregido (§17.1):** ahora se promedia el gas lento cuya presión está a menos de 25 % de la mediana por volumen. Las series de corridas anteriores conservan el número viejo.
9. **«Celdas por paso» no manda si el tope de finura es menor.** Se pidieron 12 celdas, pero con h = 1 mm y 2 niveles finos la celda mínima es 0.25 mm: 8 en un orificio de 2 mm.

### 16.4 Costes (float64)
- Un motor con orificios finos: 756 mil celdas de 0.25 a 4 mm, se malla en ~22 s, 2.6 GB de RAM, ~0.8 s por paso en la laptop (8 núcleos).
- La celda más fina fija el Δt de todas: con gas caliente, ~35 ns a 0.25 mm. Son unos 28 mil pasos por ms: 6 h por ms en la laptop.
- En una A100, la adaptativa cuesta ~30 ns por celda y paso; la uniforme, ~11.6. Con 1.27 millones de celdas, 38 ms por paso. Con 1.02 millones: 93,260 pasos a 24.3 ms (~24 ns por celda y paso), 41 min, 1.66 USD.

## 17. Pared cortada, giro y líquido en lámina — 2026-12-27

### 17.1 Configuración
- **Pared cortada** (`src/app/cortes.py`, `entradas.MALLA_ADAPTATIVA["cortar"]`): solo en la 3D adaptativa. Cada celda de la pared guarda qué fracción de su volumen es gas y qué fracción de cada cara está abierta, según el plano del CAD que la cruza. La pared de la celda sale de cerrar el volumen: en una celda con presión uniforme la suma de presión × área por todos sus lados tiene que dar cero, así que el área de la pared (con su dirección) es lo que le falta a las caras abiertas para sumar cero. Por eso el gas quieto se queda quieto a redondeo.
- **Celdas muy chicas:** con menos de medio volumen se funden con su vecina (comparten estado). Si no, el Δt lo fijaría la astilla más chica.
- **La 3D uniforme sigue en escalera.** Para ver giro, usar la adaptativa.
- **Presión de cámara:** mediana por volumen del gas lento, y el promedio de lo que está a ±25 % de ella. Los conductos también tienen gas lento, pero poco volumen: no pueden mover la mediana. No hace falta reconocer qué es la cámara.
- **Lámina** (`lam` en una entrada líquida, mm): las gotas salen solo por el anillo de afuera de la cara, con ese grosor (lo menos, una celda). Es como sale un líquido con giro: la centrífuga lo aplasta contra la pared y deja un hueco de gas.
- **Arrastre con mucho líquido:** las gotas van hacia la velocidad común u\* = (M_g·u + Σm·k·v)/(M_g + Σm·k), con k = 1 − exp(−Δt/τ), y no hacia la del gas. Sale de igualar el momento que ganan las gotas con el que pierde el gas.
- **Campo «Giro»** en Resultados y en los videos: velocidad alrededor del eje. La escala está en `entradas.RENDER["giro_escala"]`.

### 17.2 Comprobaciones hechas
- `python tests/pruebas_arbol.py giro`: giro que queda tras una vuelta en un tubo liso, 55 % con 8 celdas de diámetro y 81 % con 16; en escalera, 3 % con 8. Tubo inclinado 29°: 58 %. Masa y energía a 2·10⁻¹⁶; gas quieto, residuo 5·10⁻¹⁴.
- `cortada_sigue`: al seguir al flujo las celdas de la pared no se parten; el estado cambia 6·10⁻¹⁶.
- Pc con los conductos a 390 psi y la cámara a 16: 16.43 psi en 3D (16.43 exacto) y 16.00 en 2D (16.00; el promedio de todo el motor daba 46.55).
- Las mallas y corridas anteriores (sin cortar) abren y siguen igual.

### 17.3 Lecciones
1. **Una pared en escalera frena el giro aunque no haya rozamiento.** Cada escalón es una cara plana contra la que choca el gas que gira, y la presión de ese choque empuja en contra. En una corrida, el giro caía a menos de un tercio antes de llegar a la cámara. Con la pared cortada y la misma malla, el giro a media cámara sale 3 veces mayor, y cada paso cuesta 30 % más.
2. **Reflejar la velocidad con la normal del CAD, sin cortar las celdas, no sirve.** Conserva más giro (56 % con 16 celdas) pero pierde de 5 a 9 % de la masa: la cara sigue siendo plana y la normal no.
3. **Lo que no se pinta no se ve.** Una corrida sí tenía remolino en la cámara, pero solo se guardaban a la vista T, p, Mach y productos, y el giro es una parte chica del Mach.
4. **Para comparar el giro de dos corridas hay que dividir por lo que meten los inyectores.** El flujo de momento angular crece con el caudal: siete veces más puede ser solo que pasa ocho veces más masa.
5. **Con mucho líquido en una celda, el arrastre explícito revienta.** Las gotas pesaban más que el gas de su celda y en un paso lo aceleraban por encima de su propia velocidad: 4700 m/s a los 3 µs. Con la velocidad común no puede pasar.
6. **Una pared en escalera también estrangula los orificios.** Con el mismo motor y la misma malla, cortar la pared subió 70 % el caudal de oxidante. Un coeficiente de descarga bajo puede ser de la malla y no del inyector.
7. **Las posiciones de los cortes transversales se leen de `serie.json` → `info.corte`.** Recalcularlas al cargar la malla da otras, porque dependen de qué celdas son pluma, y se le pone a un corte la posición de otro.

## 18. Motor completo con sus orificios y el caudal real — 2026-12-28

### 18.1 Configuración
- Motor Mojave Sphinx con su inyector: un orificio de N₂O de Ø5.1 mm en el eje y uno de E85 de Ø3.45 mm a 15.24 mm. 3D uniforme, h = 1 mm, 2.20 millones de celdas, recinto de 200 mm de largo y 55 mm de radio.
- Entradas de vapor por caudal (`in_m`) en los puertos: 0.764 kg/s de N₂O y 0.364 kg/s de E85 a 300 K (O/F 2.1). Cámara llena de gas quemado a 255 psi en t = 0. D_t = 0.05 m²/s, τ = 0.3 ms, CFL 0.4.
- 5 ms en 48 167 pasos: 23.6 min de una A100 en Modal, unos 0.95 USD. Cada cuadro entero pesa 34 MB; 101 cuadros, 3.4 GB.

### 18.2 Qué pasó
- La cámara baja de 255 a 106 psi en 1.1 ms, porque los conductos del inyector empiezan vacíos y tardan en llenarse. Después sube: 219 psi de media entre 3 y 4 ms, 248 entre 4.5 y 5.
- **A los 5 ms no está en régimen.** Llega a 255 psi, pero sigue subiendo a 25 psi/ms. Que ese valor coincida con el del motor real es casualidad del instante: no valida nada.

### 18.3 Lecciones
1. **El caudal sale de la presión que se quiere, con la c\* real.** En la garganta c\* = Pc·A_t/ṁ por definición, así que ṁ = Pc·A_t/c\*. Con la c\* ideal salen 0.63 kg/s; el motor real, que mezcla mal (rendimiento de c\* 0.6), gasta 1.13 kg/s. En la simulación los propelentes tampoco se mezclan del todo: con el caudal ideal la cámara se vacía.
2. **Un caudal de vapor no se impone en la cara del orificio, sino aguas arriba.** De ṁ = ρ·V·A con el área del orificio y la presión de la cámara sale Mach 4: energía que nadie puso. En los puertos, más anchos, entra subsónico y el gas se acelera dentro del inyector. La presión del puerto sube sola hasta la que hace falta (aquí, unos 2200 y 2900 psi: es vapor, mucho menos denso que el líquido real).
3. **Con líquido hacen falta más de 10 ms.** Con 0.63 kg/s de gotas la cámara cae a 24 psi a los 3.2 ms y a los 5 ms solo va por 35: primero hay que evaporar.
4. **D_t manda en cuánto se quema.** Con 0.01 m²/s casi todo es lo que resuelve la malla; un chorro redondo libre tiene ν_t ≈ 0.016·√(J/ρ) (Schlichting, con J el flujo de momento), que aquí pasa de 0.1. Con 0.05 la cámara queda ~25 % más alta que con 0.01 en pruebas de 2 mm.
5. **Bajar los cuadros tarda más que calcularlos** si la conexión es lenta. No cuesta: la GPU se suelta al terminar. Las gráficas en vivo no esperan a los cuadros; la serie local solo cuenta los que ya llegaron.

## 19. Corridas más rápidas y cuadros más chicos — 2026-12-28

### 19.1 Qué cambió
- **Sin GPU, el paso va compilado** (`compilado.py`, numba) en 2D, cuña y 3D uniforme, con o sin gotas (las gotas siguen en JAX). La malla adaptativa y la GPU siguen en JAX. `MOTOR_JAX=1` obliga a usar JAX.
- **Los cuadros van redondeados y por diferencias** (`cuadros.py`).
- **Guardar va en otro hilo** (3D y cuña): mientras se comprime un cuadro, la GPU sigue. En la corrida de §18, 1415 s de los que solo 1204 s fueron pasos (48 167 × 0.025), ese 15 % era la GPU esperando al disco. Lo que se gana en Modal está calculado, no medido.

### 19.2 Medido (laptop de 8 núcleos, float64, el mismo día)
| Caso | Celdas | JAX | Compilado |
|---|---|---|---|
| 2D | 16 mil | 25.7 ms por paso | 2.4 ms |
| 2D, corte plano | 91 mil | 317 ms | 12 ms |
| 3D uniforme | 305 mil | 338 ms | 44 ms |
| 3D uniforme | 2.2 millones | 2650 ms | 180 a 250 ms, según lo caliente que esté el procesador |
| 3D con gotas | 37 mil | 45 ms | 16 ms |

- Memoria: 5.2 GB de pico con 2.2 millones de celdas, contra 4.7. O sea 0.6 GB más 2.1 kB por celda.
- Un cuadro de 2.2 millones de celdas: de 34 a 11 MB. En el visor, ningún color cambia más de 1 nivel de 255.
- Convertir ocho corridas viejas (1233 cuadros, 2D y 3D, con y sin gotas): de 4.5 a 1.4 GB. En las imágenes de cortes, un color cambia a lo sumo 5 niveles de 255: entre dos tonos vecinos del mapa puede haber varios.

### 19.3 Comprobaciones
- 40 pasos desde el mismo estado, con los cuatro tipos de contorno, las tres salidas, roce y calor de pared, cuña, 2D con anillos parciales y corte plano: diferencia ≤ 7·10⁻¹⁵ (`cfd_general_3d.py --pruebas`).
- Con gotas, iguales hasta ~30 pasos; después se separan (10⁻³ a los 100). No es un error: JAX contra sí mismo, con el arranque movido 10⁻¹⁵, se separa lo mismo. Un redondeo decide en qué celda cae una gota, y desde ahí todo cambia. Los globales (Pc, ṁ, empuje) no lo notan.

### 19.4 Lecciones
1. **En un procesador manda la memoria, no las cuentas.** JAX escribe cada resultado intermedio de toda la malla: el flujo HLLC solo costaba 360 ciclos por cara, y 79 si se suma todo a una salida, con las mismas cuentas. Resolver cada cara de una vez es lo que da el salto.
2. **Las celdas en ladrillos de 16×16×16 y cada variable en su fila de 256 caras.** Lo primero hace que las vecinas estén en la caché; lo segundo deja al compilador hacer cuatro caras a la vez (26 → 12 ns por cara), siempre que las filas estén en un solo vector: con un arreglo por variable no puede descartar que se pisen, y no lo hace.
3. **Un `max` puede tragarse un NaN.** El 2D detecta que divergió porque el NaN llega al Δt. En el compilado hay que propagarlo a mano; hay una puerta para eso.
4. **El paso de redondeo se elige contra la escala de color más estrecha**, no contra el valor típico: 0.25 m/s sobraba para la velocidad del chorro y movía 3 niveles el giro, que se pinta de −50 a 50 m/s. Con 0.1 es 1.
5. **Dos físicas escritas dos veces se separan solas.** Si se toca `fisica()` o `fantasma()`, hay que tocar `compilado.py`; la puerta de comparación falla si se olvida.
