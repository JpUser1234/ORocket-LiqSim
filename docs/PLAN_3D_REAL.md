# Plan: 3D real (vuelta completa de 360°) — `cfd_3d.py`

**Estado (2026-12-25): hecho.** La corrida de 2 ms terminó en Modal (81 instantes, `results/cfd_3d_modal/`), arrancando desde la cuña a 5 ms. El resultado está en `CONFIGURACION_Y_LECCIONES.md` §9.1 y al final de este documento. Lo que sigue es el plan tal como se escribió el 2026-12-21, con la bitácora de las corridas al final.

## 1. Qué aporta frente a la cuña
La cuña de 30° solo admite patrones que se repiten 12 veces por vuelta (m = 12, 24…). La vuelta completa admite todos los modos, en particular:
- **m = 1:** el chorro se desplaza o "aletea" de lado. Es el único modo con velocidad no nula sobre el eje.
- **m = 2:** el chorro se ovaliza.
- **Modos helicoidales:** la combinación de m = 1 con una fase que avanza en x.

En chorros sobreexpandidos con discos de Mach, el m = 1 y el m = 2 son los modos de "screech" y de aleteo conocidos. **El interior del motor seguirá siendo axisimétrico**, porque la geometría lo es y la salida supersónica aísla la tobera del chorro. Lo que cambia es la pluma.

## 2. Diseño (qué cambia en el solver y por qué)
Es la misma función `cfd_cuna.construir`, con Θ = 2π y dos opciones nuevas. Con los valores por defecto, la cuña da exactamente lo mismo que antes (comprobado bit a bit: mismo dt, ΔU = 0).

1. **`eje="opuesto"`.** Bajo el eje, la celda fantasma es la del lado opuesto (θ + π), con (v, w) → (−v, −w).
   - Por qué: una recta que cruza el eje pasa de θ a θ + π, y allí la base cilíndrica apunta al revés.
   - En la cuña, el espejo era válido porque los modos m = 12k no tienen velocidad lateral en el eje.
2. **`delta_min`: filtro de Fourier en θ en los anillos cercanos al eje**, en vez del promedio de la cuña. Es la técnica de los modelos atmosféricos en los polos.
   - En el anillo de radio r se conservan los modos m ≤ m_max = max(1, ⌊π r/Δ_min⌋).
   - **De dónde sale:** un modo m necesita al menos 2m puntos por vuelta (Nyquist). Su separación efectiva es 2πr/(2m) = πr/m. Pedir πr/m ≥ Δ_min da m_max.
   - **Paso de tiempo:** en los anillos filtrados se usa el ancho efectivo πr/m_max, que es ≥ Δ_min. Los modos de longitud menor, que serían inestables con ese dt, se eliminan tras cada etapa RK.
   - **Por qué no basta el promedio de la cuña:** el promedio solo deja m = 0 y borraría el aleteo (m = 1).
   - **Conservación:** el modo m = 0 (la media del anillo) no se toca, así que la masa de cada anillo se conserva exactamente.
3. **Arranque desde la cuña.**
   - El estado final de la cuña (8 celdas de 3.75°) se pasa al Δθ elegido promediando celdas, y se repite 12 veces.
   - Se añade una perturbación **modal y suave** (lección 9) en los modos m = 1–4, en la capa de mezcla: v' = ε|V|cos(mθ+φ), w' = −ε|V|sin(mθ+φ). Para m = 1 es exactamente un viento lateral uniforme, que cruza el eje sin discontinuidad.
4. **Diagnóstico nuevo: "descentrado".** Es el desplazamiento lateral máximo (en x) del centroide de los productos, y mide directamente el crecimiento del modo m = 1.

## 3. Pruebas de puerta (`python cfd_3d.py --pruebas --nt 48`)
| Prueba | Qué comprueba | Resultado (N_θ = 48) |
|---|---|---|
| Equilibrio | Gas en reposo uniforme no se mueve | 2.1·10⁻¹² |
| Consistencia 2D | Un estado axisimétrico da el mismo rhs que `cfd_axi.py` | 8.5·10⁻¹¹ |
| Rotación | Girar el estado k celdas conmuta con avanzar (incluye la celda opuesta del eje) | 0 |
| Espejo | θ → −θ conmuta con avanzar | 1.9·10⁻¹⁵ |
| **Viento lateral** | Un flujo lateral uniforme que **cruza el eje** se conserva. Residuo de masa en unidades de ρU/Δr | 5.0·10⁻³ en todo el chorro; **2.5·10⁻³ en los 3 anillos del eje** |
| Filtro: masa | El filtro conserva la masa de cada anillo | 1·10⁻¹⁶ |
| Filtro: axisimétrico | El filtro no toca un estado axisimétrico | 2·10⁻¹⁶ |

**Cómo se encontró y entendió el error junto al eje.** Sin filtrar, el residuo del viento lateral en el anillo 0 es grande: 0.22 con N_θ = 16, 0.11 con 32, 0.074 con 48. Crece como 1/r y baja solo como Δθ.
- **Causa:** el limitador minmod recorta la pendiente en los máximos de la senoide en θ. Eso genera armónicos altos.
- **Por qué no importa:** el filtro los elimina. El residuo proyectado en los modos conservados baja como Δθ²: 0.013 → 0.005 → 0.0025. Es de segundo orden, como en el resto de la malla.
- (La primera versión de la prueba daba 7.6 por un error de índices en la propia prueba, que medía cerca del borde de entrada. Se corrigió.)

## 4. Coste (medido con `--banco`, con la CPU compartida con la cuña y el barrido térmico)
| N_θ | Δθ | Celdas | Memoria | dt | Coste medido | Estimado con la CPU libre |
|---|---|---|---|---|---|---|
| 24 | 15° | 1.10 M | 2.3 GB | 47 ns | 13.8 h/ms | ~7 h/ms |
| **48** | **7.5°** | **2.19 M** | **~4.5 GB** | **~47 ns** | — | **~14 h/ms** |
| 96 | 3.75° (como la cuña) | 4.39 M | ~9 GB | ~37–47 ns | — | ~28–35 h/ms (justo de memoria) |

- **Referencia:** la cuña con la CPU libre cuesta ~1.0 µs por celda y paso.
- **Recomendación: N_θ = 48 durante 2 ms, unas 28 h.**
  - Por qué 48: 7.5° basta para los modos m = 1–6, que tienen 8 celdas o más por longitud de onda, y deja memoria libre.
  - Por qué 2 ms: es el tiempo que tardan en crecer y saturar los modos sembrados. En la cuña, m = 12 saturó en ~0.45 ms, y los modos bajos crecen algo más despacio.

## 5. Corrida prevista en la laptop (al final se hizo en Modal)
```bash
cd src/combustion    # desde la carpeta del proyecto
P=~/.venvs/heat/bin/python
$P cfd_3d.py --pruebas --nt 48                    # puertas (~5 min)
$P cfd_3d.py --banco 10 --nt 48                   # coste real con la CPU libre (~3 min)
nohup $P cfd_3d.py --nt 48 --t-fin-ms 2.0 --dt-guardar-ms 0.025 > ../../results/cfd_3d/corrida.log 2>&1 &
```

**Comprobaciones durante la corrida (puerta 5):**
- ṁ, F y Pc iguales a la cuña.
- M_lejos < 0.5.
- "descentrado" que crece de forma exponencial y luego satura (no de golpe, que indicaría un problema en el eje).
- Sin DIVERGIÓ.

## 6. Riesgos
- **El filtro y las ondas de choque:** un filtro espectral no es TVD y puede dar pequeñas oscilaciones (Gibbs) si una onda de choque no axisimétrica cruza el núcleo (r < 4.9 mm). `prim` ya acota ρ y p. Si aparecieran oscilaciones, subir Δ_min (más filtro) o bajar el CFL.
- **Memoria:** con N_θ = 96 no cabe junto a otros programas. No usarlo sin cerrar todo lo demás.
- **Disco:** 62 MB por instante en float32. Con 80 instantes, ~5 GB.

## 7. Pendiente de decidir (usuario)
- **Alcance del "3D real":**
  - (a) la vuelta completa con el perfil axisimétrico, que es lo que hay aquí;
  - o (b) además, el patrón real del inyector (orificios discretos) o la geometría no axisimétrica del CAD.
- (b) haría el interior 3D y daría vetas calientes en la pared. Eso es lo que más afecta al calor, según el barrido de sensibilidad (O/F local).

## Correr en Google Colab (GPU)
- `src/remote/empaquetar.py` arma `results/motor_cfd.zip` (código + estado de la cuña + último instante del 2D, ~16 MB). Volver a generarlo si cambian el código, `entradas.py` o la cuña.
- `src/remote/correr_3d_colab.ipynb`: monta Drive, instala JAX con CUDA, repite las pruebas de puerta, mide el banco y corre con salida en Drive (`motor_cfd/cfd_3d/`), retomando con `--continuar` tras un corte.
- `cfd_3d.py` revisa los NaN en el dispositivo (no copia el estado a la CPU cada 50 pasos) y guarda `reinicio.npz` / `inst_*.npz` de forma atómica (temporal + renombrar), para que un corte de sesión no deje un reinicio corrupto.
- **2026-12-24, primera prueba en Colab (T4, JAX 0.12.1, float64):** las 8 pruebas de puerta dan lo mismo que en la CPU (equilibrio 2.07e-12, consistencia 2D 8.48e-11, rotación 0, espejo 1.8e-15, viento lateral 4.95e-3 / 2.49e-3 en el eje, filtro 1e-16). El banco y la corrida fallaron al arrancar JAX: Colab trae su propio plugin CUDA (jax_cuda13 0.11.1) y quedaban dos plugins de versiones distintas. La celda 3 del notebook ahora desinstala todos los plugins y deja uno solo; las celdas 4–6 usan `JAX_PLATFORMS=cuda` para no caer a CPU sin avisar.
- **2026-12-24, primera corrida en Colab T4:** banco 0.275 s/paso → 1.6 h por ms simulado. Llegó a 0.652 ms (27 instantes, ~66 min) y se detuvo porque una escritura en Google Drive falló (`FileNotFoundError` en `tmp_inst_0027.npz`); el reinicio quedó sano. `guardar()` ahora escribe en disco local, copia con reintentos y, si aun así falla, avisa y sigue. Física hasta 0.65 ms: caudal, empuje y Pc exactos; el modo m = 1 crece (descentrado 0 → 5.4 mm), |w|máx hasta 840 m/s, M_lejos 0.26 → 0.40 (en x ≈ 223 mm, r ≈ 151 mm: la lámina radial del chorro llega al campo lejano). La estructura donde el chorro se abre bajó de x ≈ 350 a ≈ 230 mm y el gas del chorro se mezcla mucho antes que en la cuña. Figuras: `docs/images/study/cfd_3d_parcial_*.png`.
- **2026-12-25, Modal (`src/remote/remoto_modal.py`, A100-SXM4-40GB):** las 8 pruebas de puerta idénticas a CPU y T4; banco 0.024 s/paso (11.5× la T4, ~0.14 h ≈ 8.5 min por ms simulado; 2 ms ≈ 17 min ≈ 0.6 USD sin contar el guardado). El diagnóstico del banco coincide dígito a dígito con el de la T4.
- **2026-12-25, divergencia y limitador de positividad:** la primera corrida en Modal divergió en t ≈ 0.90 ms junto al eje (r ≈ 3 mm, j = 4–5, x ≈ 92 mm, presión en el piso de 100 Pa). Causa: el filtro de Fourier del núcleo es un recorte espectral (núcleo de Dirichlet, con lóbulos negativos); con el chorro descentrado ~7 mm el disco de Mach corta los anillos de lado y el rebote de Gibbs deja energía interna negativa. Arreglo: `positivo()` en `cfd_cuna.construir` (Zhang–Shu): por anillo, U = Ū + θ(U_f − Ū) con el mayor θ ∈ [0, 1] que deja ρ, especies y p ≥ ε en todas las celdas; un θ por anillo conserva exactamente lo que conserva el anillo. Prueba nueva `choque_*`: p mínima sin limitador −3·10⁴ (relativa a la del chorro), con limitador +0.44, conservación 1e-16; las 8 pruebas anteriores no cambian. `remoto_modal.py`: no reintenta si el solver diverge y `--nuevo` usa un id por llamada.
- **2026-12-25, corrida completa en Modal:** 2.0008 ms, 81 instantes, 993 s, sin divergir (`results/modal_correr3.log`). ṁ, F y Pc iguales a la cuña en todos los instantes. El descentrado sube de 0 a ~16 mm en 1.2 ms y desde 1.55 ms oscila entre 13 y 18 mm: el modo m = 1 se saturó. M_lejos < 0.5 salvo un instante (0.503 a 1.20 ms; gas del chorro, no un fallo del borde). El limitador de positividad actuó entre 0.85 y 1.43 ms en unas pocas celdas junto al eje. Videos: `renders/3D/vuelta3d_{mach,T,p}_{limpio,anotado}.mp4`.
- **2026-12-25, O/F y geometría:** `cfd_3d.py` y `cfd_cuna.py` aceptan `--of` y comprueban que el estado de partida sea del mismo gas y de la misma malla (`CONFIGURACION_Y_LECCIONES.md` §9.3).
