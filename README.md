# ORocket-LiqSim

**English** · [Español](README.es.md)

**Import the STEP file of a liquid-propellant rocket engine, tell it where the gas enters and leaves, and simulate the combustion, the thrust and the heat going into the wall.** All from one window, on your own computer or on a rented GPU.

![Mach number in a rocket engine simulated in 3D](docs/images/mach.gif)

*Gas Mach number in the Mojave Sphinx engine burning E85 and N₂O: a full 360° 3D run with 2.19 million cells, 2 ms simulated in 17 minutes of GPU time. The flow was solved and rendered with the code in this repository.*

## What it does

- **Imports any `.step` file**, as a single part or an assembly. It never guesses what a face is: you choose by clicking on the model.
- **Extracts the gas volume for you.** Cap the openings, pick a point on the cavity, and it separates the gas from the metal. If there is a leak left, it tells you.
- **Meshes in 2D, as a periodic wedge, or in adaptive 3D**: fine cells in the orifices and the throat, coarse ones where there is room to spare.
- **Solves compressible flow with combustion**, with propellants injected as gas or as evaporating droplets, swirl, turbulent mixing, and walls with heat transfer and friction.
- **Computes the chemistry**: equilibrium composition, chamber temperature, c\* and Isp for E85, ethanol, Jet-A, LH₂ and any mixture you define.
- **Heats the wall**: metal temperature over time, gas radiation, melting, and liquid-cooled channels.
- **Shows the results on the engine itself**: rotate it, cut it anywhere, see the plume in 3D and play temperature, pressure, Mach number, swirl or products over time.
- **Renders 3D videos** of the gas and the wall.
- **Runs wherever you like**: on your CPU, on Google Colab, or on a Modal GPU with a spending cap you set.
- **Speaks English and Spanish.** Switch with **ES | EN** in the top bar.

## What it looks like

![Gas temperature in the same engine](docs/images/temperatura.gif)

*Temperature in the same simulation. Inside the engine the flow is axisymmetric; the plume is not, and only a 3D run shows it.*

### The injector is simulated too

![Jet from the Mojave Sphinx injector entering the chamber](docs/images/inyector.gif)

*Startup of the same engine with its injector: the propellants enter as vapor at 300 psi through the ports in the STEP file, pass through the orifices and reach Mach ~3 as they enter a chamber that starts full of air. 1.66 million cells, 3 ms simulated in 7 minutes of GPU time (0.28 USD). This is only the startup: at 3 ms the chamber has barely begun to build pressure.*

### The program

![Boundaries](docs/images/contornos.png)

*Boundaries: each cap is an inlet, an outlet or a wall, and you decide which.*

![Mach number on the engine cut open, with the plume in 3D](docs/images/visor3d.gif)

*Results on the engine itself: rotate it, cut it and play it. Here, the Mach number over 5 ms with a quarter of the engine removed. Slow gas turns transparent, so the plume shows its real shape. The propellants enter as vapor at the real engine's flow rate (1.13 kg/s, O/F 2.1) into a chamber that starts lit; at 5 ms its pressure is still rising. 2.2 million cells, 24 minutes of GPU time (0.95 USD).*

![Gas temperature through a see-through engine](docs/images/visor3d_vuelta.gif)

*The last instant of the same run without a cut: the metal turns see-through and the gas shows its temperature. Cold gas is transparent.*

![Results](docs/images/resultados.png)

*The same results as flat slices, lengthwise and across.*

![Engine wall with cooling](docs/images/termico.png)

*Wall temperature of a test engine with an ethanol cooling jacket after a 4 s burn. The “?” bubbles explain each field.*

![Reaction window](docs/images/reaccion.png)

*Propellants, O/F ratio and energy, with the chemical equilibrium recomputed on the spot.*

## Installation

Developed and tested on Linux with Python 3.14. It has not been tested on Windows or macOS.

```bash
git clone https://github.com/JpUser1234/ORocket-LiqSim.git
cd ORocket-LiqSim
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./iniciar.sh
```

- `./iniciar.sh --menu` adds it to your applications menu as “Engine CFD”. With `--navegador` it opens in your browser instead of its own window.
- It starts in your system's language: Spanish if that is what you use, English otherwise.
- Videos need [ParaView](https://www.paraview.org) (`pvbatch`) and `ffmpeg` installed on the system.
- To use Modal: `.venv/bin/pip install modal`, then `.venv/bin/python -m modal setup`.

## Getting started

1. **Import.** Drop your `.step` file onto the window, or press **Test engine**.
2. **Gas volume.** Pick a face inside the engine and create a cap on each opening until it says **CLOSED**.
3. **Boundaries.** Say what each cap is and set its mass flow or its pressure.
4. **Mode & mesh.** Start with **Mesh 2D**: it takes seconds and shows whether everything is set up correctly.
5. **2D run → Run.** The fields and plots update while it runs.
6. Once you are happy with it, repeat in 3D, compute the **Engine wall** and make the **Video**.

The full manual is in [`docs/MANUAL.md`](docs/MANUAL.md) (in Spanish).

## How long it takes and what it costs

| Run | Cells | Where | Time |
|---|---|---|---|
| 2D, h = 0.5 mm | 16 thousand | 8-core laptop, no GPU | ~45 s per simulated ms |
| Uniform 3D, h = 1 mm | 300 thousand | 8-core laptop, no GPU | ~7 min per simulated ms |
| Full 360° 3D, 2 ms (the one above) | 2.19 million | Modal, A100 | 17 min |
| Uniform 3D with the Mojave Sphinx injector, 3 ms | 1.66 million | Modal, A100 | 7 min, 0.28 USD |
| Uniform 3D with the same injector at full flow, 5 ms | 2.20 million | Modal, A100 | 24 min, 0.95 USD |
| Adaptive 3D, 5 ms | 1.02 million | Modal, A100 | 41 min, 1.66 USD |
| Adaptive 3D with droplets, 7.4 ms | 490 thousand | Modal, A100 | 50 min, 2.00 USD |

## How far you can trust it

The solvers ship with tests you can run with a single command. Some of them:

| Check | Result |
|---|---|
| Sod shock tube against the exact solution (3D) | mean error 0.0043 |
| Mass and energy in a closed box | constant to round-off |
| Step compiled for the CPU (numba) against the GPU one (JAX), same start, 40 steps | equal to 14 digits |
| Wedge against full 3D, same engine on a GPU | Pc within 1%, thrust within 0.3% |
| Adaptive mesh against uniform | Pc within 0.6% and thrust within 3.6%, 4 times faster |
| Heat transfer and friction on a cone against the integral by hand | −0.4% and −1.3% with h = 0.25 mm |
| Metal melting front against the Neumann solution | 0.7% with h = 0.25 mm |

**What it does not do, or has not been verified:**

- **It has not been compared with a real hot fire.** A chamber-pressure or thrust measurement is still missing.
- The boundary layer is not resolved: wall heat flux and friction come from correlations (Bartz and Colburn), with a margin of ±30%.
- Droplet size is an estimate unless you enter a measured value, and ignition is ideal: it cannot tell you whether the engine will light.
- With liquid propellants, the wedge and the full 3D run differ by 6% in one test, for reasons not yet understood.
- Colab has only been tested in a simulated session; Modal has been tested with real runs.
- For cooling channels it warns that the liquid may boil, but it does not compute the critical heat flux.

It is useful for comparing designs and understanding the flow. **Do not use it as the only basis for deciding whether an engine is safe.**

## How it is organized

| Folder | What is in it |
|---|---|
| `src/app/` | the window, the local server, the STEP reader and the meshers |
| `src/combustion/` | chemistry and flow solvers (2D, wedge, 3D, adaptive mesh, droplets), written in [JAX](https://github.com/jax-ml/jax) for the GPU and compiled with [numba](https://numba.pydata.org) for the CPU |
| `src/sim/` | wall temperature, cooling, radiation and videos |
| `src/remote/` | running on Modal and Google Colab |
| `src/geometry/` | CAD analysis |
| `src/entradas.py` | propellants, materials and default values, all in one file |
| `tests/` | checks of the adaptive mesh and the droplets; the other solvers carry theirs (`--pruebas`) |
| `docs/` | manual, equations, technical notes and images |
| `cad/demo/` | test engines |
| `projects/`, `results/`, `renders/` | what the program and the scripts produce on your computer; Git ignores them |

The interface is fully translated; the code comments and most of the detailed documents below are in Spanish:

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how the code works inside, how to extend it and how to keep a private copy (in English).
- [`docs/MANUAL.md`](docs/MANUAL.md): the program's manual and what is left to do.
- [`docs/EQUATIONS.md`](docs/EQUATIONS.md): where each equation comes from (in English).
- [`docs/COMBUSTION.md`](docs/COMBUSTION.md): the physics and the numerical method.
- [`docs/CONFIGURACION_Y_LECCIONES.md`](docs/CONFIGURACION_Y_LECCIONES.md): setup, checks and mistakes made along the way.
- [`docs/NOTAS_TECNICAS.md`](docs/NOTAS_TECNICAS.md): the study that started it all, the wall of the Mojave Sphinx at 2200 K, with its data and assumptions.

## Credits and license

- The test engine and the reference operating data come from **Mojave Sphinx** and **HalfCatSim**, by [Half Cat Rocketry](https://www.halfcatrocketry.com), published under the GPL v3.
- Built with [gmsh](https://gmsh.info), [JAX](https://github.com/jax-ml/jax), [numba](https://numba.pydata.org), [ParaView](https://www.paraview.org), [three.js](https://threejs.org), [Preact](https://preactjs.com) and [Qt for Python](https://doc.qt.io/qtforpython). The licenses of everything bundled are in `src/app/web/vendor/licenses/`.

This project is released under the [GPL, version 3 or later](LICENSE).
