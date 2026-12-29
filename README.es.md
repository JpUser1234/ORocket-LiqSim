# ORocket-LiqSim

[English](README.md) · **Español**

**Importa el STEP de un motor cohete de propelente líquido, di por dónde entra y sale el gas, y simula la combustión, el empuje y el calor en la pared.** Todo desde una ventana, en tu computadora o en una GPU alquilada.

![Número de Mach en un motor cohete simulado en 3D](documentos/img/es/mach.gif)

*Mach del gas en el motor Mojave Sphinx, con E85 y N₂O: vuelta completa en 3D, 2.19 millones de celdas y 2 ms simulados en 17 minutos de GPU. Flujo calculado y renderizado con el código de este repositorio.*

## Qué hace

- **Importa cualquier `.step`**, en una pieza o en varias. No adivina qué es cada cara: tú lo eliges haciendo clic en el modelo.
- **Saca el volumen de gas solo.** Tapas las aberturas, señalas un punto de la cavidad y el programa separa el gas del metal; si queda una fuga, te lo dice.
- **Malla en 2D, en cuña o en 3D adaptativa**: celdas finas en los orificios y la garganta, gruesas donde sobra espacio.
- **Resuelve flujo compresible con combustión**, con propelentes en gas o en gotas que se evaporan, giro, mezcla turbulenta, y pared con calor y rozamiento.
- **Calcula la química**: equilibrio, temperatura de cámara, c\* e Isp para E85, etanol, Jet-A, LH₂ y las mezclas que tú armes.
- **Calienta la pared**: temperatura del metal en el tiempo, radiación del gas, fusión y canales de refrigeración con líquido.
- **Muestra los resultados sobre el propio motor**: gíralo, córtalo por donde quieras, mira el chorro en 3D y reproduce la temperatura, la presión, el Mach, el giro o los productos en el tiempo.
- **Hace videos** en 3D del gas y de la pared.
- **Corre donde quieras**: en tu CPU, en Google Colab o en una GPU de Modal con un tope de gasto que pones tú.
- **Habla español e inglés.** Se cambia arriba a la derecha, en **ES | EN**.

## Cómo se ve

![Temperatura del gas en el mismo motor](documentos/img/es/temperatura.gif)

*La temperatura en la misma simulación. Adentro el flujo es axisimétrico; el chorro no, y eso solo se ve en 3D.*

### El inyector también se simula

![Chorro del inyector del Mojave Sphinx entrando a la cámara](documentos/img/es/inyector.gif)

*Arranque del mismo motor con su inyector: los propelentes entran como vapor a 300 psi por los puertos del STEP, pasan por los orificios y salen a Mach ~3 hacia la cámara, que empieza llena de aire. 1.66 millones de celdas y 3 ms simulados en 7 minutos de GPU (0.28 USD). Es solo el arranque: a los 3 ms la cámara apenas empieza a tomar presión.*

### El programa

![Contornos](documentos/img/es/contornos.png)

*Contornos: cada tapa es una entrada, una salida o una pared, y tú decides cuál.*

![Mach sobre el motor cortado, con el chorro en 3D](documentos/img/es/visor3d.gif)

*Resultados sobre el propio motor: se gira, se corta y se reproduce. Aquí, el Mach durante 5 ms con un cuarto del motor quitado. El gas lento se ve transparente, así que el chorro enseña su forma real. Los propelentes entran como vapor al caudal del motor real (1.13 kg/s, O/F 2.1) en una cámara que empieza encendida; a los 5 ms su presión todavía sube. 2.2 millones de celdas, 24 minutos de GPU (0.95 USD).*

![Temperatura del gas dentro del motor transparente](documentos/img/es/visor3d_vuelta.gif)

*El último instante de la misma corrida sin corte: el metal se vuelve transparente y el gas enseña su temperatura. El gas frío no se ve.*

![Resultados](documentos/img/es/resultados.png)

*Los mismos resultados en cortes planos, a lo largo y a través.*

![Pared del motor con refrigeración](documentos/img/es/termico.png)

*Temperatura de la pared de un motor de prueba con camisa de etanol, 4 s encendido. Los «?» explican cada campo.*

![Ventana de reacción](documentos/img/es/reaccion.png)

*Propelentes, O/F y energía, con el equilibrio químico recalculado al momento.*

## Instalación

Desarrollado y probado en Linux con Python 3.14. En Windows y macOS no se ha probado.

```bash
git clone https://github.com/JpUser1234/ORocket-LiqSim.git
cd ORocket-LiqSim
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./programa/iniciar.sh
```

- `./programa/iniciar.sh --menu` lo añade al menú de aplicaciones como «Motor CFD». Con `--navegador` se abre en el navegador en vez de en su ventana.
- Abre en el idioma de tu sistema: en español si es el que usas, y si no en inglés.
- Los videos necesitan [ParaView](https://www.paraview.org) (`pvbatch`) y `ffmpeg` instalados en el sistema.
- Para usar Modal: `.venv/bin/pip install modal` y `.venv/bin/python -m modal setup`.

## Primeros pasos

1. **Importar.** Arrastra tu `.step` a la ventana, o pulsa **Motor de prueba**.
2. **Volumen de gas.** Elige una cara de dentro del motor y crea una tapa en cada abertura, hasta que diga **CERRADO**.
3. **Contornos.** Di qué es cada tapa y pon su caudal o su presión.
4. **Modo y malla.** Empieza con **Mallar 2D**: tarda segundos y enseña si todo está bien puesto.
5. **Corrida 2D → Ejecutar.** Los campos y las gráficas se actualizan mientras corre.
6. Cuando convenza, repite en 3D, calcula la **Pared del motor** y haz el **Video**.

El manual completo está en [`programa/README.md`](programa/README.md).

## Cuánto tarda y cuánto cuesta

| Corrida | Celdas | Dónde | Tiempo |
|---|---|---|---|
| 2D, h = 0.5 mm | 16 mil | laptop de 8 núcleos, sin GPU | ~45 s por ms simulado |
| 3D uniforme, h = 1 mm | 300 mil | laptop de 8 núcleos, sin GPU | ~7 min por ms simulado |
| 3D de vuelta completa, 2 ms (la de arriba) | 2.19 millones | Modal, A100 | 17 min |
| 3D uniforme con el inyector del Mojave Sphinx, 3 ms | 1.66 millones | Modal, A100 | 7 min, 0.28 USD |
| 3D uniforme con el mismo inyector a caudal completo, 5 ms | 2.20 millones | Modal, A100 | 24 min, 0.95 USD |
| 3D adaptativa, 5 ms | 1.02 millones | Modal, A100 | 41 min, 1.66 USD |
| 3D adaptativa con gotas, 7.4 ms | 490 mil | Modal, A100 | 50 min, 2.00 USD |

## Qué tan confiable es

Los solvers traen pruebas que se corren con un comando. Algunas:

| Comprobación | Resultado |
|---|---|
| Tubo de choque de Sod contra la solución exacta (3D) | error medio 0.0043 |
| Masa y energía en una caja cerrada | constantes a redondeo |
| Paso compilado para el procesador (numba) contra el de GPU (JAX), mismo arranque, 40 pasos | iguales en 14 cifras |
| Cuña contra 3D completo, el mismo motor en una GPU | Pc a 1 %, empuje a 0.3 % |
| Malla adaptativa contra uniforme | Pc a 0.6 % o menos y empuje a 3.6 %, 4 veces más rápido |
| Calor y rozamiento en un cono contra la integral a mano | −0.4 % y −1.3 % con h = 0.25 mm |
| Frente de fusión del metal contra la solución de Neumann | 0.7 % con h = 0.25 mm |

**Lo que no hace, o no está comprobado:**

- **No se ha comparado con un encendido real.** Falta una medida de presión de cámara o de empuje.
- La capa límite no se resuelve: el calor y el rozamiento en la pared son correlaciones (Bartz y Colburn), con ±30 % de margen.
- El tamaño de gota es una estimación si no pones una medida, y el encendido es ideal: no dice si el motor prende.
- Con líquidos, la cuña y el 3D difieren un 6 % en una prueba, sin explicar todavía.
- Colab solo se ha probado simulado; Modal, con corridas reales.
- En los canales avisa de que el líquido puede hervir, pero no calcula la crisis de ebullición.

Sirve para comparar diseños y entender el flujo. **No lo uses como única base para decidir si un motor es seguro.**

## Cómo está organizado

| Carpeta | Qué hay |
|---|---|
| `programa/` | la ventana, el servidor local, la lectura del STEP y los malladores |
| `combustion/` | química y solvers del flujo (2D, cuña, 3D, malla adaptativa, gotas), en [JAX](https://github.com/jax-ml/jax) para la GPU y compilados con [numba](https://numba.pydata.org) para el procesador |
| `sim/` | temperatura de la pared, refrigeración, radiación y videos |
| `remoto/`, `colab/` | correr en Modal y en Google Colab |
| `geometria/` | análisis del CAD |
| `cad/demo/` | motores de prueba |
| `entradas.py` | propelentes, materiales y valores por defecto, en un solo archivo |

Documentos:

- [`documentos/ARCHITECTURE.md`](documentos/ARCHITECTURE.md): cómo funciona el código por dentro, cómo ampliarlo y cómo tener una copia privada (en inglés).
- [`programa/README.md`](programa/README.md): manual del programa y lo que falta por hacer.
- [`programa/ECUACIONES.md`](programa/ECUACIONES.md): de dónde sale cada ecuación.
- [`combustion/README.md`](combustion/README.md): la física y el método numérico.
- [`combustion/CONFIGURACION_Y_LECCIONES.md`](combustion/CONFIGURACION_Y_LECCIONES.md): configuración, comprobaciones y errores cometidos.
- [`NOTAS_TECNICAS.md`](NOTAS_TECNICAS.md): el estudio con el que empezó todo, la pared del Mojave Sphinx a 2200 K, con sus datos y supuestos.

## Créditos y licencia

- El motor de prueba y los datos de operación de referencia vienen del **Mojave Sphinx** y de **HalfCatSim**, de [Half Cat Rocketry](https://www.halfcatrocketry.com), publicados bajo la GPL v3.
- Usa [gmsh](https://gmsh.info), [JAX](https://github.com/jax-ml/jax), [numba](https://numba.pydata.org), [ParaView](https://www.paraview.org), [three.js](https://threejs.org), [Preact](https://preactjs.com) y [Qt para Python](https://doc.qt.io/qtforpython). Las licencias de lo que va incluido están en `programa/web/vendor/licencias/`.

Este proyecto se publica bajo la [GPL versión 3 o posterior](LICENSE).
