# Programa del motor

Programa de escritorio: importas un STEP de cualquier motor, defines dónde está el gas y qué es cada cara, mallas y
corres el CFD, el térmico de la pared y los videos. Todo corre en tu laptop y se ve en su propia ventana; el CFD también se puede
mandar a Modal o a Colab.

## Cómo abrirlo

```bash
cd ORocket-LiqSim
./programa/iniciar.sh                 # abre la ventana
./programa/iniciar.sh --menu          # una vez: añade "Motor CFD" ("Engine CFD" en inglés) al menú de aplicaciones
./programa/iniciar.sh --navegador     # en el navegador (http://127.0.0.1:8765)
./programa/iniciar.sh --servidor      # solo el servidor
./programa/iniciar.sh --puerto 8800   # otro puerto
```

- **Teclas:** F11 pantalla completa, F5 recargar, Ctrl + / − / 0 tamaño, Ctrl+Q cerrar.
- **Al cerrar** se cancelan las corridas en marcha; la ventana avisa y pregunta antes. Ctrl+C en la terminal cierra sin
  preguntar.
- **Si ya estaba abierto**, la segunda ventana usa el mismo servidor, y cerrarla no cancela nada.
- **Si quedó viva una versión anterior** (o no responde), la ventana lo dice y ofrece "Cerrarla y continuar".
- **Al importar**, la pantalla de carga dice en qué paso va y cuánto lleva, y deja cancelar o abrir el modelo sin fusionar.
- La ventana necesita Qt: `pip install PySide6` (~670 MB, sin administrador). Sin él se abre el navegador.
- Las corridas locales usan `numba` (`pip install numba`). Sin él también corren, de 8 a 20 veces más lento. La primera corrida tarda unos 10 s más: ahí se compila, y queda guardado.

**Cómo está hecho.** Un servidor local de Python hace el trabajo. gmsh va en un proceso aparte (`obrero.py`): si una operación
no termina, se mata ese proceso y el programa sigue. La ventana (`ventana.py`) muestra la interfaz de `programa/web` con el
motor web de Qt. Por eso la misma interfaz sirve en la ventana y en el navegador.

**Ayuda.** Los «?» junto a cada rótulo dicen qué poner en cada campo: salen al pasar el ratón, con clic o con el tabulador, y Esc los cierra. De dónde sale
cada ecuación está en [`ECUACIONES.md`](ECUACIONES.md) ([en inglés](EQUATIONS.md)).

**Idioma.** **ES | EN**, arriba a la derecha, cambia toda la interfaz: rótulos, ayudas, avisos, registros, y lo que se escribe en las figuras, los videos
y el cuaderno de Colab de ahí en adelante. Se guarda en `preferencias.json`; sin elegir, usa el idioma del sistema (español, o inglés si es cualquier otro). Con
`MOTOR_IDIOMA=en` delante de un comando se fuerza solo para esa vez. Los nombres que escribes tú no se traducen. Para cambiar o añadir textos, ver
[Traducir la interfaz](#traducir-la-interfaz).

**Borrar proyectos o liberar espacio.** El botón **Proyectos**, arriba, enseña cuánto pesa cada uno. Clic en su nombre
para ver sus partes (corridas, mallas, videos, térmico…): "Borrar lo marcado" quita solo esas y deja la geometría y los contornos.
"Borrar…" quita el proyecto entero. Los dos preguntan antes y no se pueden deshacer. Un proyecto con una corrida en marcha no se puede borrar.

## Flujo

1. **Importar.** Arrastras un `.step`/`.stp` al visor, o usas "Motor de prueba". gmsh lo lee, fusiona los cuerpos y
   clasifica cada cara por su forma (plano, cilindro, cono, toro, B-spline…), no por la etiqueta del CAD.
   Si el CAD no trae un orificio, "Dividir la cara" imprime un anillo o disco sobre una cara plana.
   - Si los cuerpos no se fusionan en 60 s, el modelo se abre **sin fusionar**: se puede ver, pero no sacar el gas
     (ver [Ensambles con roscas modeladas](#ensambles-con-roscas-modeladas)).
   - **Eje.** El programa propone el eje respecto al que más área es de revolución, y aquí lo cambias: ver
     [Elegir el eje](#elegir-el-eje).
2. **Volumen de gas.** Eliges la semilla (clic en una cara de la cavidad) y tapas las aberturas con discos sacados de
   los bordes circulares de las caras. gas = caja − sólido, partido por las tapas. El resultado dice si queda
   cerrado o si hay una fuga.
   - **Recinto (pluma), opcional.** Es un cilindro de aire que empieza en la boca de la tobera. El motor se cierra primero
     con todas las tapas y el recinto se pega después, así que nunca envuelve al motor ni entra por los puertos.
   - En el visor, **Pluma** muestra u oculta el recinto. El volumen del motor y el de la pluma se dan por separado.
3. **Contornos.** Qué es cada cara:
   - **Tapas · entradas y salidas:** cada tapa es una cara del gas. En su menú eliges el grupo, o "＋ Nueva entrada" /
     "＋ Nueva salida". Por ejemplo: Tapa 2 → salida, Tapa 1 → entrada 1, Tapa 3 → entrada 2.
   - **Caras de la pared:** clic en el visor suma o quita, y se agrupan igual (por ejemplo, un anillo impreso en la cara del
     inyector).
   - La tapa de la boca con recinto está **abierta**: el gas la cruza. La condición de su grupo se aplica en el borde
     exterior del recinto.
   - Si un grupo usa la pared de metal que rodea a una tapa, sale un aviso y el botón **"Usar las tapas en lugar de esas
     paredes"** lo corrige.
   - Cada grupo lleva sus parámetros (ṁ, p₀, T, propelente, giro…).
4. **Modo y malla.** Te dice qué modos admite la geometría y malla:
   - **2D axisimétrico:** celdas cuadradas en (s, r) sobre el corte meridiano. Es lo que lee la Corrida 2D. Una tapa fuera del
     eje entra como un [anillo equivalente](#tapas-fuera-del-eje-en-2d).
   - **2D plano:** la misma Corrida 2D, pero sobre un corte de la pieza que eliges tú, a los dos lados del eje y sin suponer
     simetría: ver [2D plano](#2d-plano-un-corte-sin-simetría).
   - **Cuña:** un sector de 360°/k cuando la pieza se repite k veces por vuelta: ver [Cuña periódica](#cuña-periódica).
   - **3D adaptativa:** cubos finos en los conductos angostos y gruesos en la pluma. Es lo que lee la Corrida 3D; sirve para cualquier
     geometría, con eje o sin él: ver [Malla adaptativa](#malla-adaptativa).
   - **3D uniforme:** todos los cubos iguales. También la lee la Corrida 3D, pero con un inyector fino se vuelve enorme.
   - **Tetra:** tetraedros de gmsh con un grupo físico por contorno. Es para **exportar** a otros programas (`.msh` 2.2 y
     `.vtu` para ParaView): las corridas de aquí no la usan. Se mide la calidad de todos los tetraedros y se avisa de cuántos
     quedan por debajo de 0.1 (0 = aplastado, 1 = regular).
   - **Malla vieja.** Si después de mallar cambias el gas o las caras de un grupo, el programa lo dice y no deja correr
     hasta volver a mallar. Cambiar una presión, un caudal o una temperatura **no** obliga a mallar: se leen al lanzar.
5. **Reacción → Editar.** Ventana encima del programa con la biblioteca de reacciones de `entradas.py` y cuatro pestañas:
   reactivos, reacción, energía, y productos con radiación. O/F, Pc y τ se editan ahí y el equilibrio se recalcula solo
   (unos 5 s). Esc o un clic fuera la cierra.

   | Reacción | Equilibrio | CFD |
   |---|---|---|
   | E85 + N₂O, etanol + N₂O, Jet-A + O₂ (gas) | sí | sí |
   | LH₂ + LOX, y cualquiera con un propelente a menos de 150 K | sí | sí, si ese propelente [entra líquido](#inyección-líquida) |
   | Personalizada | sí | sí, si se conoce el cp de sus vapores |

   **＋ Personalizada** arma una reacción con propelentes de la lista o escritos a mano (fórmula, temperatura y entalpía de
   formación). Se calcula antes de guardarla, y queda en `reacciones_usuario.json` para todos los proyectos.

6. **CFD · Corrida 2D → Ejecutar.** `combustion/cfd_general.py` corre en segundo plano con prioridad baja. La vista
   se actualiza sola con el campo (T, p, Mach, productos) y las gráficas (Pc, presión de alimentación por entrada,
   empuje, caudales, T máx).
   **CFD · Corrida 3D** hace lo mismo con `combustion/cfd_general_3d.py` sobre los vóxeles: muestra dos cortes a lo
   largo del motor y tres transversales. Cuesta mucho más que el 2D; los tiempos están en
   `combustion/CONFIGURACION_Y_LECCIONES.md` §12. **CFD · Corrida cuña** es ese mismo solver en un sector.
   - Las tres corridas son independientes: cada una guarda su resultado y una copia de la malla con la que se hizo. Volver a
     mallar no cambia los resultados que ya hay.
   - **Pc** es el promedio en el gas quemado y lento (Mach < 0.3). Si la cámara está apagada no hay gas así, y se promedia todo
     el gas lento.
   - Con recinto, el empuje y el caudal del motor se miden **en la boca**. En el borde del recinto se sumaría el aire que
     el chorro empuja mientras arranca.
   - **Parar en régimen** (activado). La masa de gas dentro cambia según dm/dt = ṁ_entra − ṁ_sale; en régimen los dos son
     iguales. La corrida se detiene sola cuando difieren menos del 1 % y la Pc cambia menos del 1 % durante un tiempo de
     residencia, m/ṁ (lo que tarda el gas en renovarse).
   - **Dónde correr:** botón Ejecutar → [Local, Colab o Modal](#correr-fuera-de-la-laptop).
7. **Térmico.** Cuánto se calienta la pared: ver [más abajo](#térmico-de-la-pared).
8. **Render → Videos.** ParaView hace el video del gas (2D, cuña o 3D) o de la pared, con un cuarto del motor quitado (la mitad si
   el 2D es plano). Queda en mp4
   para compartir y en webm, que es el que se reproduce en la ventana.
9. **Resultados.** Recorres los cuadros guardados con la barra de tiempo (2D, cuña o 3D), en **3D** o en **Cortes**: ver
   [Ver el gas en 3D](#ver-el-gas-en-3d).

### Ver el gas en 3D

El motor aparece cortado, con el metal en gris y el campo (T, p, Mach, productos o giro) pintado sobre el corte. El chorro sale en
volumen. Se gira con el ratón, como en el térmico. También se puede abrir durante una corrida, con el botón **3D** de su vista.

- **Mitad** y **Cuarto** cortan a lo largo del eje, y la barra gira el corte. **A través** corta perpendicular al eje, y la barra
  lo mueve de un extremo al otro. **Sin corte** deja el metal como un fantasma y enseña todo el gas de dentro.
- **Volumen** dibuja el gas entero en vez de una rebanada: el chorro si el motor está cortado, y todo el gas con **Sin corte**. Se ve
  transparente lo que está en calma en el campo que miras: frío (T), lento (Mach), a la presión de fuera (p), sin reaccionar
  (productos) o sin girar (giro). La barra de al lado lo hace más o menos denso. Apagado, el chorro sale como una rebanada en el corte
  y **Sin corte** pinta el campo sobre la superficie del gas. Los umbrales están en `entradas.py` → `VISOR_3D`.
  Los cuadros que solo guardaron cortes no lo tienen.
- **Metal** quita o pone el motor. Si el proyecto no tiene STEP, se ve solo el gas.
- En las rebanadas, el aire quieto del recinto (menos de 330 K y Mach menor que 0.1) no se pinta: taparía el chorro.
- El gas se dibuja celda por celda, sin suavizar. Si se ven escalones, son los de la malla.

**Qué se guarda.** En **Tiempo → Guardar en cada cuadro** se elige:

| Opción | Qué permite | Cuánto ocupa |
|---|---|---|
| **Todo el volumen** (por defecto) | cortar cualquier cuadro por donde sea | unos 5 bytes por celda y cuadro: 5 MB por cuadro con un millón de celdas |
| **Solo los cortes** | ver los cortes de siempre; en 3D, solo por esos planos | de 0.5 a 1.5 MB por cuadro, con 0.2 a 1.7 millones de celdas |

El panel calcula el espacio antes de lanzar, y si no cabe en el disco no deja empezar. El 2D siempre guarda todo.

**Corridas viejas.** Las 3D y de cuña hechas antes de esta opción solo guardaron cortes, y así se ven. La excepción es el último
instante: `estado_final.npz` lo tiene entero, y el programa lo arma la primera vez que lo abres (unos segundos). Al terminar lo compara
con los cortes guardados de ese cuadro, y si no coinciden no lo usa.

### Paredes y salidas: qué hace cada opción

Las opciones de siempre (pared adiabática y sin rozamiento, salida a presión estática) dan los mismos números que antes.

- **Pared con rozamiento, a temperatura fija o con la del térmico.** La capa límite mide décimas de milímetro y no cabe en una
  celda. En vez de resolverla, se calcula cuánto calor e impulso se lleva y se le quita a la celda pegada a la pared.
  - Calor: q = h·(T_aw − T_pared), con la misma h de Bartz del térmico.
  - Rozamiento: el remolino que acerca gas caliente a la pared es el que acerca gas rápido, así que h/(ρV·cp) ≈ τ/(ρV²). Con la
    corrección de Colburn por el Prandtl, τ = h·Pr^⅔·V/cp.
  - "La del térmico" lee la temperatura del último cálculo térmico, en el instante en que se apaga el motor (`pared_T.npz`). El
    térmico necesita un CFD: la primera corrida va con la pared adiabática.
- **Salida no reflejante.** Si en el borde se fija la presión, una onda que llega solo puede anularse ahí si vuelve otra igual
  con el signo contrario: un eco. Esta opción copia la presión del gas y la acerca poco a poco a la ambiente. Medido con un
  pulso de 1000 Pa: vuelven 11 Pa, contra 788 Pa con la presión fija. Sirve para el borde del recinto.

### Elegir el eje

Está en el paso 1 y en CFD → Eje. El visor lo dibuja con una línea ámbar. Se puede dar de tres formas:

- **De la lista:** los ejes que tiene la pieza, con el área que gira en torno a cada uno.
- **De una cara o una tapa:** la eliges en el visor y pulsas el botón que aparece. En una tapa, el eje es la recta perpendicular
  que pasa por su centro.
- **A mano:** un punto y una dirección, en las coordenadas del CAD.

Cambia el 2D axisimétrico, la cuña, el sentido del giro (swirl) y la dirección en que se mide el empuje. Hay que volver a mallar.

**De dónde sale el automático.** En una superficie de revolución, la recta perpendicular a la cara en cualquier punto cruza el eje.
El programa busca, cara por cara, la recta que cumple eso, y se queda con la que junta más área.

### 2D plano: un corte sin simetría

El 2D axisimétrico toma medio corte y lo gira: lo que no está en ese corte no existe, y lo que está se vuelve un anillo. El plano
no gira nada. Corta la pieza con un plano y calcula el corte entero, a los dos lados del eje.

- **Dónde cortar.** θ es el giro del plano alrededor del eje; también se puede apartar del eje. Los botones "Pasar por" lo llevan a
  cada cosa que está fuera del eje, y "Ver este corte en el visor" lo enseña sobre la pieza.
- **Qué entradas existen.** Solo las que cruza el plano. La tarjeta marca con ✗ las que se quedan fuera.
- **Fondo L.** El cálculo supone que el corte sigue igual hacia el fondo, como un prisma de profundidad L. Cada celda tiene volumen
  h²·L y caras de área h·L.
  - Vacío: L = V/A_corte, para que el prisma tenga el mismo volumen que el gas del motor.
  - Para tener el área real de garganta: la del prisma es 2·r_t·L y la redonda π·r_t². Si se igualan, L = π·r_t/2.
- **Qué no se puede leer.** En un motor redondo el área crece con el radio al cuadrado (π·r²), y en un prisma solo con la altura
  (2·r·L). Una tobera con relación de áreas 4 pasa a tener 2. El Mach de salida, la Pc y el empuje **no** son los del motor. Sirve
  para ver por dónde va el gas y cómo se mezclan los chorros.
- **Térmico.** No acepta una corrida plana, por lo mismo.

### Cuña periódica

Si al girar la pieza 360°/k todo lo que ve el gas queda igual, basta con calcular un sector: lo que sale por un lado es lo mismo que
entra por el otro. Ve los chorros sueltos y el giro, como el 3D, con unas k veces menos celdas.

- **Qué ángulos valen.** Los calcula la tarjeta con lo que está fuera del eje: 8 agujeros iguales admiten k = 8, 4 y 2. Si todo es de
  revolución vale cualquiera. Al mallar se comprueba con la pieza real, y si no se repite se dice y no se malla.
- **Celdas.** Miden h a lo largo y en el radio. En θ, cada anillo lleva las que hagan falta para que el arco r·Δθ mida ≈ h.
- **Resultados.** Los caudales, la masa y el empuje ya son los de la vuelta completa.
- **Qué no ve.** Un flujo que no se repite aunque la pieza sí: un remolino que se va para un lado, una onda que gira. Para eso, el 3D.

Motor de prueba con 4 agujeros, h = 1 mm, 0.12 ms, las tres corridas a la vez en la laptop:

| Corrida | Celdas | Tiempo (antes de compilar el paso; ahora es menos) | Pc | Empuje |
|---|---|---|---|---|
| 3D completo | 83 mil | 183 s | 229.6 psi | 290 N |
| Cuña de 180° | 44 mil | 162 s | 230.2 psi | 283 N |
| Cuña de 90° | 22 mil | 104 s | 230.2 psi | 283 N |

### Malla adaptativa

**Por qué.** El número de cubos iguales es V/h³. En un motor con orificios finos (1658 cm³ con la pluma) son 106 millones a 0.25 mm y 1658 millones a 0.1 mm. La
adaptativa pone celdas de 0.25 mm solo donde hacen falta, y queda en 0.76 millones.

**De dónde sale el lado de cada celda**

1. Desde la pared se tira un rayo hasta la de enfrente: ese es el ancho w del conducto. Para que quepan n celdas a través, el lado es w/n (n = 8).
2. Al alejarse de la pared, el lado crece g = 0.25 mm por cada mm. Para pasar de h a 2h hay que alejarse h/g = 4h: caben unas 4 celdas de cada tamaño.
3. Dos celdas que se tocan difieren a lo más en un tamaño. Entre una gruesa y sus 4 finas, el flujo se calcula en las 4 caras finas y lo que sale de
   una entra en la otra: la masa se conserva a redondeo.

**La garganta se mide aparte.** En régimen sale lo que entra, y por una garganta sónica pasa ṁ = p_c·A_t/c*. Con el caudal dado, p_c = ṁ·c*/A_t: si la
escalera de cubos deja la garganta 17 % más chica, la presión de cámara sale más alta en esa medida. El mallador compara el área con la del CAD; si se
aparta más de 2 %, rehace esa zona con celdas más finas, y si no alcanza lo dice en el panel.

**Huecos.** Uno con menos de 2 celdas a través no se puede calcular: se cierra y se avisa. Suele ser lo correcto, porque la holgura entre dos piezas
lleva un sello que el CAD no trae. "Cerrar huecos de menos de" cambia el tope.

**La malla sigue al flujo** (casilla en Ejecutar). Cada 100 pasos se parten las celdas donde el gas cambia de golpe (choques, frentes, mezcla) y se
juntan donde está parejo. Nunca queda más gruesa que la malla del CAD.

**Paso de tiempo.** Δt se calcula en cada paso, no solo aquí sino en todas las corridas: nada puede cruzar más de una fracción de celda por paso, así que
Δt = CFL·mín[h/(|u|+|v|+|w|+3c)]. Es el mismo Δt para todo el dominio: lo fija la celda más exigente.

### Inyección líquida

Cada entrada tiene **Fase: vapor o líquido**. Si entra líquida, sale del orificio como gotas que el gas frena, calienta y evapora
(`combustion/gotas.py`). Sirve en las tres corridas, y es la única forma de meter LOX, LH₂ u otro criogénico: en la malla del gas no cabe
un líquido.

- **Qué se pide.** El área del orificio (la que mide el líquido, no la de la cara), la temperatura y el caudal o la presión de alimentación.
  La tarjeta calcula al momento velocidad, presión de alimentación y tamaño de gota, y avisa si algo no cuadra.
- **De la presión al caudal.** Lo que baja la presión se vuelve velocidad: Δp = ½ρV². El orificio deja pasar una fracción Cd ≈ 0.65 de lo ideal,
  así que ṁ = Cd·A·√(2ρΔp).
- **Tamaño de gota.** El gas aplasta la gota con ρ_g·V² y la tensión superficial la sostiene con σ/d. Se rompe cuando el cociente,
  ρ_g·V²·d/σ, pasa de ~12: de ahí sale la mayor que sobrevive. Es una estimación de orden de magnitud. **Si tienes el dato del inyector,
  escríbelo:** el tamaño decide cuánto alcanza a evaporarse.
- **Cuánto tarda en evaporarse.** El vapor sale por la superficie (∝ d²) a través de una capa de espesor ∝ d: se pierde masa ∝ d. Como la masa
  es ∝ d³, d² baja en línea recta: t = d²/K. Con K ≈ 0.9 mm²/s, una gota de etanol de 60 µm tarda unos 4 ms; a 26 m/s recorre 100 mm.
- **Cuánto simular.** El líquido frío casi apaga la cámara al principio y luego se recupera. Con vapor bastan ~4 ms; con líquido hacen falta 10 o más.
- **Qué se ve.** Los puntos blancos son gotas. Las gráficas separan lo que se evapora de lo que escapa sin evaporar por la tobera.
- **Qué no hace.** Choques entre gotas, rotura después de salir, película de líquido en la pared, ni hervor dentro del orificio: con N₂O a su
  presión de vapor, el caudal calculado con la presión sale mayor que el real. Los videos no dibujan las gotas.

Probado con 15 puertas (`python combustion/gotas.py --pruebas`): masa, energía y cantidad de movimiento de gotas + gas se conservan a redondeo;
arrastre y ley d² contra su solución; los líquidos quemados dan la Tc del equilibrio con E85 + N₂O y con LH₂ + LOX.

### Tapas fuera del eje en 2D

El 2D no tiene θ: un puerto lateral no existe en el corte. Se reparte en un anillo del mismo radio y la misma área.
Desenrollado, un anillo de radio r y ancho w es una tira de largo 2π·r, así que A = 2π·r·w, y w = A/(2π·r).

- **Qué área.** La del orificio con que el conducto llega a la cámara, no la de la tapa: es la que limita el caudal
  (ṁ = ρ·V·A). En el motor de prueba, la Tapa 3 mide 55.9 mm², pero su conducto llega a la cámara con 9.35 mm² (Ø3.45).
- **Anillos más finos que una celda.** Ese anillo mide 0.10 mm. La cara de la celda se abre solo en la fracción que le toca
  (el resto es pared): el caudal y el empuje del chorro son los reales, pero el chorro sale más ancho.
- **Qué se pierde.** Los chorros sueltos: en 2D sale una lámina y la mezcla es distinta. Para eso están el 2D plano, la cuña y el 3D.
- **Qué no entra.** Una tapa inclinada respecto del eje (ni axial ni radial). Al mallar lo avisa; usa el 3D.

## Correr fuera de la laptop

Ejecutar → **Modal** o **Colab** manda la geometría importada con sus contornos, su malla y su reacción. El código viaja con
cada corrida (`remoto/paquete.py`), así que usa lo mismo que hay en la laptop al lanzarla.

- **Modal** (`remoto/modal_general.py`). Eliges GPU y un tope de gasto en USD. Las tarifas se leen de tu cuenta, y el tope se
  convierte en segundos: USD ÷ (USD por segundo). El propio contenedor se detiene al llegar. Los cuadros bajan según salen;
  con una conexión lenta siguen bajando después de terminar, ya sin gastar GPU. Si
  cierras el programa, la corrida sigue en Modal y se vuelve a enganchar al abrir el proyecto.
- **Colab** (`remoto/colab_general.py`). Hace un cuaderno `.ipynb` con todo dentro: lo subes, eliges GPU T4 y pulsas "Ejecutar
  todo". Guarda en Drive cada pocos minutos; si la sesión se corta, se vuelve a ejecutar y sigue. Al final descarga un `.zip`
  que se recibe con "Traer resultados". Colab gratis no deja arrancar un cuaderno desde otro programa.
- **Probado de verdad en Modal** (A100 de 40 GB, 26-12-2026):

  | Corrida | Celdas | Simulado | Tardó | Costó |
  |---|---|---|---|---|
  | 3D, demo | 1.66 millones | 3 ms | 7 min | 0.28 USD |
  | 3D, 4 agujeros, vapor | 662 mil | 4 ms | 9 min | 0.37 USD |
  | Cuña de 90°, lo mismo | 174 mil | 4 ms | 3 min | 0.13 USD |
  | 3D, 4 agujeros, líquido | 662 mil | 4 ms | 9 min | 0.38 USD |
  | Cuña de 90°, lo mismo | 174 mil | 4 ms | 4 min | 0.15 USD |
  | 3D, orificios finos, malla adaptativa (27-12-2026) | 1.02 millones | 5 ms | 41 min | 1.66 USD |
  | Lo mismo con pared cortada, malla más gruesa | 433 mil | 3 ms | 17 min | 0.67 USD |
  | 3D uniforme, motor con su inyector, vapor (28-12-2026) | 2.20 millones | 5 ms | 24 min | 0.95 USD |
  | Adaptativa con pared cortada, los dos propelentes líquidos | 490 mil | 7.4 ms | 50 min | 2.00 USD |

- **Sin probar en una GPU real:** Colab. Está probado con un cuaderno simulado en la laptop.
- `remoto/remoto_modal.py` y `colab/correr_3d_colab.ipynb` son los de antes: solo corren el motor de `entradas.py`.

## Térmico de la pared

`sim/termico_general.py` calcula cuánto se calienta el metal durante el encendido y después. Necesita un CFD del proyecto: 2D axisimétrico, cuña
o 3D.

- **Material por cuerpo**, elegido a mano en el panel. La biblioteca está en `entradas.MATERIALES`.
- **Malla.** Cubos (vóxeles) sobre cada cuerpo del STEP por separado: no hace falta fusionarlos. La masa y el área mojada se
  corrigen para que sean las del CAD, no las de la escalera de cubos.
- **Calor que entra.** Bartz con el gas local, más la radiación de H₂O y CO₂. Se usa el gas del último instante del CFD y se deja
  fijo: el gas llega a régimen en ~1 ms y la pared tarda segundos.
- **Calor que sale.** Convección y radiación al aire por fuera. Entre dos piezas que se tocan se puede poner una resistencia de
  contacto.
- **Fusión.** Entre el solidus y el liquidus el calor que entra se gasta en fundir (calor latente L) y la temperatura casi no sube. Por eso se
  avanza la energía de cada celda, e(T) = ∫c dT + L·f, y la temperatura sale de ahí. f es la fracción líquida.
- **Resultado.** Visor 3D con corte, barra de tiempo, temperatura máxima de cada cuerpo contra la de su material, gramos fundidos y balances.

Comprobado (`--pruebas` y comparación con el térmico de perfil de `sim/`):

| Prueba | Diferencia |
|---|---|
| Tubo con calor por dentro, contra la solución exacta | ≤ 1 % |
| Balance de energía | ~10⁻¹⁶ |
| Frente de fusión, contra la solución exacta de Neumann | 0.2 celdas |
| Motor de prueba con la misma sección que el térmico de perfil, h = 1 mm | ±0.5 % |
| Motor de prueba con el STEP real, en el tubo | 0.3 % |
| Lo mismo, en la garganta | 5 a 8 % más caliente: el STEP tiene ranuras y huecos que el perfil no tiene |
| Tamaño del vóxel, T máxima | 1040 K a 2 mm, 1000 K a 1 mm, 990 K a 0.75 mm |

**Límites.** El metal fundido se queda en su sitio y sigue tapando al de atrás; en el motor el gas se lo lleva. Desde que empieza a fundir, el
resultado es lo menos que puede pasar. Dos piezas separadas por menos de un
vóxel cuentan como en contacto; el panel dice cuánta pared queda así. Si el CFD no llegó a régimen, avisa.
**Datos de materiales sin contrastar con una fuente:** el 6061-T6, el solidus de 316 y 1010, y las temperaturas de resistencia,
salvo la del 304. El calor latente del Inconel, del 1010 y de los aluminios es el del metal puro que los forma.

## Refrigeración

Un canal con líquido es **otro volumen**, separado del gas por el metal. El calor sale del gas, cruza la pared y se lo lleva el líquido.

1. **Geometría → Tapas:** tapa la entrada y la salida del canal.
2. **Refrigeración → Canales con líquido:** "＋ Canal", y clic en una pared del canal para decir cuál es. Se saca el volumen igual que el del gas.
3. Elige por qué tapa entra y por cuál sale, el líquido, el caudal, la temperatura y la presión.
4. **Térmico → Calcular.** Salen la temperatura y la presión a lo largo del canal, la película h, el calor y la pared contra la ebullición.

Para probar: `cad/demo/motor_refrigerado.step`, un motor con camisa de 1.5 mm y pared caliente de 2 mm.

**De dónde salen las ecuaciones** (`sim/refrigeracion.py`)

- **Recorrido y sección.** Se resuelve ∇²φ = 0 dentro del canal, con φ = 0 en la entrada y 1 en la salida: es el camino que seguiría un flujo sin
  viscosidad. Por cada tajada entre φ y φ + dφ pasa el mismo caudal Q, y de ahí el largo Δs = Σ|∇φ|·V/Q y el área A = Q·Δs/Δφ. Los rincones
  sin salida no cuentan, porque ahí ∇φ = 0. Sirve para cualquier forma de canal.
- **Película.** h = Nu·k/D_h, con D_h = 4A/P: es el diámetro del tubo redondo que tiene la misma razón de área a perímetro.
  Nu es de Gnielinski si el flujo es turbulento, y 4.36 si es laminar.
- **Cuánto se calienta.** En un tramo, ṁ·c·dT_b = h·P·(T_w − T_b)·ds. Al integrar, T_sale = T_w − (T_w − T_entra)·e^(−hPΔs/ṁc). Se avanza en
  entalpía y no en temperatura: así, al hervir, la temperatura se queda quieta mientras entra calor.
- **Presión.** Δp = f·(Δs/D_h)·ρu²/2 por el roce (f de Haaland), más lo que cuesta acelerar el líquido.

**Líquidos:** agua, etanol (vale para E85), metanol, RP-1, tolueno, propano, butano, etano, amoníaco, metano, oxígeno e hidrógeno, de 5 a 200 bar
(`combustion/refrigerantes.npz`, hecho con CoolProp).

**Límites**

- Si la pared pasa la temperatura de ebullición, avisa. No calcula la **crisis de ebullición**, cuando el vapor forma una capa que aísla y la pared se dispara.
- El líquido se trata como una corriente media por sección. No ve remolinos ni si un canal en paralelo recibe menos caudal.
- El **N₂O** no está: CoolProp no trae su viscosidad ni su conductividad.

| Prueba (`--pruebas`) | Diferencia |
|---|---|
| Recorrido y sección: tubo recto, dos en paralelo, rama muerta, codo en U | ≤ 2 % |
| Tubo con gas dentro y líquido por fuera, contra el circuito térmico exacto | 1.1 % en lo que se calienta el líquido |
| Calor que da el gas = calor que recoge el líquido | 4·10⁻⁵ |

## Dónde queda todo

`proyectos/<nombre>/`:

| Archivo | Qué es |
|---|---|
| `modelo.step` | copia del STEP importado |
| `modelo_fusionado.brep`, `modelo_sin_fusionar.brep` | solo si el STEP trae varios cuerpos: ya fusionados, o sin fusionar si se pasó de 60 s. Evita repetirlo al abrir |
| `proyecto.json` | divisiones, eje, corte del 2D plano, tapas, semilla, grupos con sus parámetros, recinto, ajustes (se guarda solo) |
| `gas.json`, `gas_seccion.json`, `gas_superficie.npz` | último volumen de gas, su corte meridiano y su superficie |
| `malla_2d.npz/.png/.json`, `malla_3d.*`, `malla_cuna.*`, `malla_tetra.msh/.vtu/.json` | mallas |
| `cfd/serie.json` | historia de la corrida (y ajustes); `cfd/campos/f_XXXX.npz`, los cuadros; `cfd/estado_final.npz`, para continuar; `cfd/malla.npz` y `cfd/gas_seccion.json`, la malla y el corte con que se hizo |
| `cuerpos.json`, `malla_solido.npz` | cuerpos del STEP y su malla de vóxeles para el térmico |
| `termico/`, `pared_T.npz` | resultado del térmico, y la temperatura de la pared al apagar (la lee el CFD) |
| `render/` | videos, con su portada y sus ajustes |
| `modal.json`, `colab/` | la corrida de Modal en marcha y los cuadernos hechos |
| `cfd3d/`, `cfdcuna/` | lo mismo para la Corrida 3D y la de cuña. Cada cuadro lleva los cortes y, si se guarda [todo el volumen](#ver-el-gas-en-3d), un valor por celda (tabla de abajo). `volumen_final.npz` es el último instante de una corrida que solo guardó cortes; se puede borrar, se vuelve a armar |
| `vol_<canal>.npz/.json` | volumen de cada canal de refrigeración |
| `*.log` | registro de cada trabajo, siempre en español: se traduce al mostrarlo |

Dentro de un cuadro `f_XXXX.npz` con todo el volumen, un valor por celda en el orden de `malla.npz`:

| Nombre | Qué es |
|---|---|
| `vol_T`, `vol_p`, `vol_M` | temperatura [K], presión [kPa] y Mach |
| `vol_u`, `vol_v`, `vol_w` | velocidad [m/s] en x, y, z del CAD; en la cuña, axial, radial y de giro |
| `vol_Yo`, `vol_Yf`, `vol_Yp` | fracción en masa de oxidante, combustible y productos; el resto es aire |
| `vol_liq`, `gota_X`, `gota_m`, `gota_n`, `gota_T`, `gota_v`, `gota_g` | con líquido: kg de líquido por m³, y de cada paquete su posición [mm], masa, número de gotas, temperatura, velocidad y propelente |
| `vol_ijk`, `vol_nivel` | si la malla sigue al flujo: sitio y tamaño de cada celda en ese cuadro |

**Cómo se comprimen** (`combustion/cuadros.py`). Los últimos dígitos de un número son ruido, y el ruido no se comprime. Por eso cada campo se redondea a un paso más fino que un
color de la pantalla (1 K, Mach 0.002, 0.1 m/s, 1/1024 de fracción; la presión, a 0.05 % de su valor), se guarda la diferencia con la celda anterior, que casi siempre es la
de al lado, y el zip hace el resto. Un cuadro de 2.2 millones de celdas pasa de 34 a 11 MB. El estado para continuar (`estado_final.npz`) va sin redondear.

- **Leerlos desde Python:** `cuadros.leer("campos/f_0010.npz")["vol_T"]`. Abre también los cuadros de antes. Con `np.load` a secas se ven los trozos, no los campos.
- **Una corrida vieja**, 2D o 3D, se pasa a este formato con `python combustion/cuadros.py --compactar proyectos/MOTOR/cfd3d` (admite varias carpetas). Comprueba cada cuadro antes de sustituirlo y, si se corta, basta con repetirlo. Lo redondeado no se recupera.
- **Sin redondear:** `CFD["volumen_tipo"]` en `entradas.py`: `"float16"` (3 veces más grande) o `"float32"` (8 veces).

En la carpeta del programa: `preferencias.json` (el idioma) y `reacciones_usuario.json` (tus reacciones). Ninguno se sube al repositorio.

## Piezas

Cómo encajan, qué hace el solver por dentro y qué hay que cambiar a la vez al añadir algo: [`documentos/ARCHITECTURE.md`](../documentos/ARCHITECTURE.md) (en inglés).

| Archivo | Papel |
|---|---|
| `programa/iniciar.py` | arranque: ventana, navegador o solo servidor |
| `programa/ventana.py` | la ventana de Qt y la entrada del menú |
| `programa/servidor.py` | servidor HTTP (biblioteca estándar) y API JSON |
| `programa/obrero.py` | el proceso aparte donde corre gmsh, que se puede cortar |
| `programa/geom.py` | sesión de gmsh: importar, caras, bordes, semilla, gas, corte |
| `programa/trabajos.py` | trabajos largos como subprocesos con `nice`, registro y progreso |
| `programa/mallador.py` | mallas 2D, 3D, de cuña (`--tipo cuna --k 4`) y tetra (se puede correr solo: `python -m programa.mallador --proyecto … --tipo 2d --h 0.5`) |
| `programa/mallador_arbol.py` | la malla 3D adaptativa (`--tipo 3d --h 1 --adaptativa --finos 2 --gruesos 2`) |
| `programa/garganta.py` | área de la garganta en la malla contra la del CAD |
| `combustion/arbol.py`, `cfd_arbol.py` | celdas de distinto tamaño: numeración, vecinas, solver, y partir y juntar durante la corrida (`pruebas_arbol.py`: puertas) |
| `sim/refrigeracion.py` | el líquido a lo largo del canal (`--pruebas`) |
| `combustion/tablas_refrigerantes.py`, `refrigerantes.npz` | propiedades de los refrigerantes, y el programa que las hizo |
| `geometria/fusionar.py` | fusiona los cuerpos del STEP en un proceso aparte, con límite de tiempo |
| `combustion/cfd_general.py` | CFD 2D, axisimétrico con giro o plano, sobre la malla de celdas (se puede correr solo; `--reaccion ETANOL_N2O` cambia la reacción) |
| `combustion/propelentes.json` | entalpías de propelentes (NASA CEA) y cp de vapores (NASA-7, de Cantera) para las reacciones personalizadas |
| `programa/gas_vista.py` | el gas para el visor 3D: corta el volumen por cualquier plano, lo pasa a la rejilla del dibujo en volumen, lo lleva a la superficie y arma el último instante de las corridas viejas |
| `sim/termico_general.py`, `programa/termico_vista.py` | el térmico, y lo que se le manda de él al visor |
| `sim/render_general.py`, `sim/render_escena.py` | videos con ParaView |
| `remoto/paquete.py`, `modal_general.py`, `colab_general.py` | correr en Modal o Colab |
| `combustion/cfd_general_3d.py` | CFD 3D sobre los vóxeles, o de la cuña con `--cuna` (`--pruebas`: puertas; `--banco 20`: mide cuánto va a tardar) |
| `combustion/malla_cuna.py` | las celdas de la cuña: numeración, vecinas, áreas y volúmenes |
| `programa/web/app.js`, `geo.js` | la ventana principal; los cuatro pasos de geometría y contornos |
| `programa/web/ventanas.js` | las ventanas de encima: reacción y Ejecutar |
| `programa/web/proyectos.js` | la ventana Proyectos: tamaños, liberar espacio y borrar |
| `programa/web/termico.js`, `videos.js` | paneles del térmico y de los videos |
| `programa/web/refri.js` | panel de los canales con líquido y sus resultados |
| `programa/web/visor.js` | el visor 3D (sólido, gas, pluma, tapas, cortes) |
| `programa/web/visor_campo.js`, `gas3d.js` | el mismo visor con los campos del CFD sobre el corte, y sus botones |
| `programa/web/volumen.js` | el gas en volumen: suma color a lo largo de cada línea de visión, en la tarjeta gráfica |
| `programa/web/idioma.js`, `programa/idioma.py` | la traducción: en la interfaz, y en lo que Python escribe o dibuja por su cuenta |
| `programa/web/idiomas/en.json` | los textos en inglés |
| `programa/revisar_idioma.py` | dice qué textos faltan por traducir y cuáles sobran |
| `programa/web/vendor/` | Preact + htm, three.js y las letras, copiados: la interfaz no usa internet |

### Traducir la interfaz

El texto en español del código es la clave, y `programa/web/idiomas/en.json` guarda su traducción. Lo variable se marca con `{0}`, `{1}`…: «Malla {0} · {1} celdas».

1. En la interfaz, el texto dentro de html`…` se traduce solo. Una cadena suelta va dentro de `tx('…')`.
2. En Python, los errores, avances y registros se escriben normal, en español: la interfaz los reconoce por su forma. Lo que no pasa por ella (figuras, videos, la
   ventana de Qt) usa `T("…", valores)` de `programa/idioma.py`.
3. Corre `python programa/revisar_idioma.py`: lista lo que falta y lo que sobra, y termina con error si falta algo.
4. Con `?idioma=xx` al final de la dirección, en el navegador, lo traducido sale entre ⟦ ⟧ y lo que se escapó queda a la vista.

Si falta una traducción, sale el español; no se rompe nada.

## Pendientes

| Qué | Estado | Mientras tanto |
|---|---|---|
| **Manuales en inglés** | ya están la interfaz, el README de la portada, las ecuaciones (`EQUATIONS.md`) y la guía del código (`documentos/ARCHITECTURE.md`); este manual y los de `combustion/` siguen en español | — |
| **Primera corrida real en Colab** | probado solo simulado | Modal o local |
| **Crisis de ebullición** en los canales | solo avisa de que la pared pasa la temperatura de ebullición | subir caudal o presión hasta que no salga el aviso |
| **CFD del líquido refrigerante** | el líquido se calcula como una corriente media por sección | para repartos entre canales, un canal por corrida |
| **N₂O como refrigerante** | faltan su viscosidad y su conductividad | — |
| **Malla adaptativa compilada para el procesador** | la uniforme, la cuña y el 2D ya; la adaptativa sigue en JAX, unas 10 veces más lenta por celda en la laptop | uniforme en local, o la adaptativa en Modal |
| **Exprimir la GPU** | sin medir: hace falta una prueba corta en Modal | — |
| **Paso de tiempo local** (celdas gruesas con Δt mayor, como en Fluent) | sin empezar: hoy la celda más fina fija el Δt de todas | "Lo más fino" un nivel arriba duplica el paso |
| **Que el gas se lleve el metal fundido** | el líquido se queda en su sitio | leer desde cuándo funde |
| **Gotas en los videos y en 3D** | se ven sobre los cortes de Resultados; cada cuadro ya guarda la posición de los paquetes, falta dibujarlos como puntos | — |
| **Película de líquido en la pared** (film cooling) | la gota resbala por la pared, pero no la enfría | — |

### Límites que no son botones

- **Giro (swirl) en la dirección de entrada:** con gas, solo en entradas de caudal (ṁ), no en las de presión total; con líquido, en las dos. En 2D, con "Componentes", la parte radial
  no inclina el chorro: sale normal a la cara, con su giro. La cuña y el 3D sí usan las tres componentes.
- **Giro en la Corrida 3D:** usa la malla adaptativa. Corta las celdas de la pared según el CAD y, tras una vuelta en un tubo liso, conserva
  el 55 % del giro con 8 celdas de diámetro y el 81 % con 16. La uniforme tiene la pared en escalera y conserva el 3 % con 8. Míralo
  con el campo "Giro" de Resultados (`combustion/CONFIGURACION_Y_LECCIONES.md` §17).
- **Inyector con giro y líquido:** las gotas no pueden llenar un conducto. Pon la tapa donde sale el líquido, con su velocidad (axial y tangencial)
  y el grosor de la lámina.
- **Tetra con recinto:** no se malla; el botón se apaga. Quita el recinto o usa el 3D.
- **ε_g y q_rad** de la ventana de reacción usan el diámetro de cámara de `entradas.py`, no el del modelo importado.
- **Rozamiento y calor de la pared en el CFD:** son una correlación (Bartz + Colburn), no una capa límite resuelta: no ven un
  desprendimiento ni un punto de remanso.

### Ensambles con roscas modeladas

Un ensamble con las hélices de las roscas dibujadas las trae como caras. Fusionar los cuerpos puede no terminar, y el gas se saca restando
justo ese sólido. El programa lo abre sin fusionar para poder verlo, y al pedir el gas sale un mensaje que lo explica.

**Qué hacer.** Exportar el modelo con cilindros lisos en lugar de roscas (en SolidWorks, suprimir la operación de rosca o
usar rosca cosmética) y volver a importarlo.
