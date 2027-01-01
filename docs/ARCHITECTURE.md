# How the program works inside

This guide is for whoever is going to change the code: how a STEP file becomes a simulation, what every part does, what the files contain, and what has to change together when you add something.

- To **use** the program: [`docs/MANUAL.md`](MANUAL.md) (in Spanish).
- Where each **equation** comes from: [`docs/EQUATIONS.md`](EQUATIONS.md).
- What went wrong and what was **learned**: [`docs/CONFIGURACION_Y_LECCIONES.md`](CONFIGURACION_Y_LECCIONES.md) (in Spanish). Read its §3 and §5 before touching a boundary condition or launching a long run.

The code, its comments and its file names are in Spanish. There is a short [glossary](#glossary) at the end.

**Contents:** [The big picture](#the-big-picture) · [One run, step by step](#one-run-step-by-step) · [The flow solver](#the-flow-solver) · [Three ways to compute the same step](#three-ways-to-compute-the-same-step) · [Files](#files) · [The server and the interface](#the-server-and-the-interface) · [Wall, cooling and videos](#wall-cooling-and-videos) · [Running on Modal or Colab](#running-on-modal-or-colab) · [Tests](#tests) · [How to add things](#how-to-add-things) · [Traps](#traps) · [A private copy of this repository](#a-private-copy-of-this-repository)

## The big picture

```mermaid
flowchart LR
  STEP["STEP file"] --> GEO["Geometry<br/>gmsh, own process"]
  GEO --> GAS["Gas volume<br/>+ boundary groups"]
  GAS --> MESH["Mesher<br/>2D · wedge · 3D · adaptive"]
  MESH --> CFD["Flow solver<br/>laptop · Modal · Colab"]
  CFD --> OUT["Frames + history"]
  OUT --> VIEW["3D viewer, plots, videos"]
  OUT --> WALL["Wall temperature<br/>+ cooling channels"]
  WALL -. wall temperature .-> CFD
```

Three ideas explain most of the design:

1. **The user decides, the program computes.** It never guesses what a face is. The user closes the engine with caps, picks a point inside the gas, and says what each cap or face is.
2. **Parts talk through files.** Every stage reads files from the project folder and writes files back. That is why each one can also be run from a terminal, on another computer, or be replaced.
3. **Anything slow is a separate process.** The window never waits for a computation, and a stuck computation can be killed without losing the program.

| Folder | What is in it |
|---|---|
| `src/app/` | window, local server, geometry, meshers, and the interface in `src/app/web/` |
| `src/combustion/` | chemistry, flow solvers, droplets, frame format |
| `src/sim/` | wall temperature, cooling, radiation, videos |
| `src/remote/` | running on another computer |
| `src/geometry/` | STEP reading and the gas volume |
| `src/entradas.py` | every input value and default, in one file |
| `tests/` | the checks that do not live inside a solver |
| `projects/` | your work. Git ignores it |

There are two families of flow solvers. The **general** ones (`cfd_general.py`, `cfd_general_3d.py`) are what the program uses: they take any imported geometry. The **profile** ones (`cfd_axi.py`, `cfd_cuna.py`, `cfd_3d.py`) came first, use a mesh fitted to one specific engine, and are kept as a reference. The rest of this guide is about the general ones.

## One run, step by step

| Step | Code | What happens |
|---|---|---|
| 1. Import | `src/app/geom.py` → `src/geometry/modelo.py` | gmsh reads the STEP, fuses its bodies and classifies each face by its shape |
| 2. Gas volume | `accion_gas` in `src/app/servidor.py` | gas = box − solid, split by the caps; the piece that contains the seed is kept. If it touches the box, there is a leak |
| 3. Boundaries | `src/app/web/geo.js` | groups of faces with a type and parameters, saved in `proyecto.json` |
| 4. Mesh | `src/app/mallador.py`, `mallador_arbol.py` | a cell belongs to the gas if a ray through it crosses the surface an odd number of times. Each boundary face keeps the CAD face it came from, and its true normal |
| 5. Launch | `accion_cfd` in `src/app/servidor.py` | checks that the mesh still matches the geometry and starts the solver as a process |
| 6. Prepare | `cargar`, `modelo_gas`, `construir` | mesh → index tables; chemical equilibrium → properties of four gases; then a self-check: still gas at uniform pressure must stay still |
| 7. Advance | `avanzar` | batches of time steps. Between batches: diagnostics, live pictures, a frame, the restart file, and the steady-state check |
| 8. Show | `src/app/gas_vista.py`, `src/app/web/gas3d.js` | the server cuts the saved gas along any plane, and the browser draws it on the engine |

Steps 4 to 7 without the window:

```bash
python src/app/mallador.py --proyecto projects/NAME --tipo 3d --h 1
python src/combustion/cfd_general_3d.py --proyecto projects/NAME --t-fin-ms 1
```

## The flow solver

**What it solves.** Conservation of mass, momentum, energy and three species in an inviscid compressible gas that burns. Each cell stores eight numbers per unit volume:

`U = (ρ, ρu, ρv, ρw, E, ρ·Y_ox, ρ·Y_fuel, ρ·Y_air)`

The products are what is missing to reach 1. The four gases have constant c_p and R. That is the order in 3D. In 2D there are two velocities, axial and radial, and the swirl `ρw` goes last. In the wedge, the three are axial, radial and tangential.

**Where the update comes from.** What a cell gains in a second is what enters through its faces minus what leaves, plus what is created inside. Dividing by its volume V:

`dU/dt = −Σ (F·A)/V + sources`

For a cube A/V = h²/h³ = 1/h. The face between two cells has a single flux: what leaves one enters the other, so mass and energy are conserved to round-off whatever the flux formula is.

**One evaluation of dU/dt** (`rhs`):

1. **Conserved → primitive.** `W = (ρ, u, v, w, p, Y…)`. The pressure is what remains of E after removing kinetic and chemical energy: `p = (γ−1)·[E − ½ρV² − ρ(Y_ox + Y_fuel)·q]`.
2. **Slopes.** The state *at* a face is the one at the center plus half a slope. `minmod` takes the smaller of the two one-sided differences, and zero if their signs differ, so no new peaks appear next to a shock.
3. **Boundary faces.** They get a "ghost" state on the outside that enforces the condition: a wall mirrors the normal velocity, an outlet sets the ambient pressure, and so on.
4. **Flux.** HLLC: two different states in contact send out a wave to each side and a contact surface between them. Conservation across each wave gives the state in between, and with it the flux.
5. **Mixing.** If D_t > 0, species, heat and enthalpy diffuse down their gradient. Momentum does not.
6. **Sources.** Reaction `ω = ρ·min(Y_ox/s_ox, Y_fuel/s_fuel)/τ`; in 2D and in the wedge, the terms that appear because the directions turn with θ; and wall friction and heat, if requested.

**Time step.** Heun's method: a full step with the first slope, another with the slope found there, and the average of both. That cancels the first-order error:

`U₁ = U + Δt·k(U)`, then `U ← ½·[U + U₁ + Δt·k(U₁)]`

Δt comes from the fastest wave, which may not cross a whole cell: in uniform 3D, `Δt = CFL·h / max(|u| + |v| + |w| + 3c)`. If there is mixing, it must also satisfy `Δt ≤ 0.12·h²/D_t`.

**Heat of combustion.** `modelo_gas` computes the equilibrium temperature T_c for the chosen O/F and sets `q = c_p,products·T_c − c_p,reactants·T_ref`. Burning reactants that start at T_ref then gives exactly T_c.

**Droplets** (`gotas.py`). The liquid travels as parcels of identical drops. In every step each parcel is compared before and after: the mass, momentum and energy it lost are what its cell gains. There is no separate formula for the gas side, so the total is conserved.

## Three ways to compute the same step

| Version | File | When it is used |
|---|---|---|
| JAX | `cfd_general.py`, `cfd_general_3d.py` | on a GPU; on a processor, only as a reference |
| Compiled (numba) | `compilado.py` | no GPU, float64, and any mesh except the adaptive one |
| JAX, cells of several sizes | `cfd_arbol.py` | adaptive mesh, anywhere |

**Why there is a compiled one.** JAX computes the whole mesh one operation at a time and writes every intermediate result to memory. A GPU has the bandwidth for that; a processor does not, and it ends up waiting for memory rather than computing. The compiled version finishes one face at a time and keeps its numbers inside the processor.

- Cells are reordered into bricks (16×16×16 in 3D), so that neighbors are already in the cache.
- Each brick computes every face that touches it and writes only its own cells. A few faces are computed twice, but no two cores write to the same place.
- Faces go in batches of 256, with each variable in its own row, so the compiler can process four at a time.

On an 8-core laptop it is about 8 times faster than JAX with 300 thousand cells in 3D, and over 10 times with 2.2 million. The measurements are in §19 of the lessons document. The first run after a change in `compilado.py` takes about 10 s longer, while it compiles.

**The price: the physics is written more than once.** The [table below](#how-to-add-things) says what changes together, and a test compares both versions and fails if one was forgotten. `MOTOR_JAX=1` forces the JAX version on a processor, which is useful to find out which of the two is wrong.

**Adaptive mesh** (`arbol.py`, `cfd_arbol.py`). Cubes that split into eight. Each cell is `(level, i, j, k)`; its parent is `(level−1, i//2, j//2, k//2)`, so the tree does not need to be stored. Cells next to the wall are cut with the CAD surface (`src/app/cortes.py`): with whole cubes the wall is a staircase, and it stops a swirling flow. If the mesh follows the flow, `Adaptador` splits cells where the gas changes abruptly and merges them back afterwards.

## Files

Everything about a project is in `projects/<name>/`. The full list is in the [manual](MANUAL.md#dónde-queda-todo). The ones that matter when changing code:

| File | Written by | What is in it |
|---|---|---|
| `proyecto.json` | the interface | everything the user decided: caps, seed, groups, settings |
| `gas_superficie.npz` | geometry | triangles of the gas surface, and the CAD face of each one |
| `malla_2d.npz`, `malla_3d.npz`, `malla_cuna.npz` | mesher | which cells are gas, boundary faces with their group and true normal |
| `cfd/`, `cfd3d/`, `cfdcuna/` | solver | one folder per kind of run: 2D, 3D, wedge |
| … `serie.json` | solver | `info` (settings, gas, color ranges) and `serie` (chamber pressure, thrust, flows… against time) |
| … `campos/f_0000.npz` | solver | one frame: slices and, if requested, the value in every cell |
| … `estado_final.npz` | solver | `U` without rounding, to continue the run |
| … `malla.npz` | solver | the mesh the run was made with |
| `pared_T.npz` | wall solver | wall temperature at shutdown; the flow solver can read it |

A group in `proyecto.json` looks like this: `{"id": "gf", "n": "E85", "t": "in_m", "caras": ["tapa:T3"], "p": {"prop": 1, "m": "0.3640", "T": "300"}}`. `t` is the type of boundary and `p` its parameters.

### Frames

The last digits of a number are noise, and noise does not compress. So `src/combustion/cuadros.py`:

1. **Rounds** to a step finer than one color on screen: 1 K, 0.1 m/s, Mach 0.002, 1/1024 of mass fraction. Pressure spans from 0.1 to thousands of psi, so its rounding is relative, 0.05 %.
2. **Subtracts the previous cell**, which is almost always the one next to it. What is left are small integers.
3. **Separates high and low bytes.** Nearly all the high ones are zero, and zip handles the rest.

A frame of 2.2 million cells takes 11 MB instead of 34. Always read frames through the module, because plain `np.load` only shows the pieces:

```python
import sys; sys.path.insert(0, "src/combustion")
import cuadros
with cuadros.leer("projects/NAME/cfd3d/campos/f_0010.npz") as D:
    T = D["vol_T"]          # kelvin, one value per cell, in the order of malla.npz
```

- It also reads frames from before this format. To convert old runs: `python src/combustion/cuadros.py --compactar projects/NAME/cfd3d` (accepts several folders). Each frame is checked before it replaces the original. **The digits that are rounded off cannot be recovered.**
- To save without rounding, set `CFD["volumen_tipo"]` to `"float32"` in `entradas.py`. Do that if you are going to compute derivatives from the frames.
- In 3D, frames are compressed and written by another thread (`Escritor`) while the solver goes on. If that thread fails, the run stops and says so.

## The server and the interface

`src/app/servidor.py` is an HTTP server from Python's standard library that only listens on `127.0.0.1`. The window (`ventana.py`) is Qt showing that page. The interface has no build step: edit a file in `src/app/web/` and press F5. Changes in Python need the program to be restarted.

| What | Where |
|---|---|
| Address → function | the `GET` and `POST` dictionaries near the end of `servidor.py` |
| Geometry | `/api/importar`, `/api/bordes`, `/api/semilla`, `/api/gas`, `/api/dividir`, `/api/eje`, `/api/canal` |
| Meshing and running | `/api/mallar`, `/api/cfd`, `/api/termico`, `/api/render`, `/api/modal_lanzar`, `/api/colab` |
| Following and results | `/api/trabajos`, `/api/cancelar`, `/api/resultado`, `/api/cuadro`, `/api/gas_vista`, `/api/gas_volumen` |
| Projects | `/api/proyectos`, `/api/abrir`, `/api/guardar`, `/api/uso`, `/api/borrar` |

- **Errors.** A function raises `ValueError("message")` and the interface shows the message. No other handling is needed.
- **Long jobs** (`trabajos.py`). Each one is a process with low priority. It writes a `.log`, and its progress goes to a small JSON whose path it receives in the `PROGRESO` variable: `{"frac": 0.4, "msg": "…"}`. The server only reads them.
- **gmsh** cannot be interrupted, so it lives in its own process (`obrero.py`). Canceling kills it and starts another.
- **Languages.** The Spanish text in the code is the key; `src/app/web/locales/en.json` has the English.

| Interface file | What it does |
|---|---|
| `app.js` | main window, runs and results |
| `geo.js` | the four geometry steps and the boundary groups |
| `ventanas.js` | reaction and Run windows |
| `visor.js` | the 3D viewer (three.js) |
| `visor_campo.js`, `gas3d.js`, `volumen.js` | the gas on the cut engine, and the plume as a volume |
| `termico.js`, `refri.js`, `videos.js`, `proyectos.js` | wall, cooling, videos, projects |

## Wall, cooling and videos

- **Wall** (`src/sim/termico_general.py`). Transient conduction in the solid, on cubes that carry the exact mass and wetted area of the CAD. The gas reaches steady state in milliseconds and the wall takes seconds, so the last instant of the flow is held fixed during the burn. Heat enters through Bartz's correlation plus H₂O and CO₂ radiation.
- **Cooling** (`src/sim/refrigeracion.py`). An energy balance along each channel, solved together with the wall. The liquid's properties are tabulated against enthalpy, because temperature stands still while it boils and enthalpy does not.
- **Videos** (`src/sim/render_general.py`). Prepares the scene and calls ParaView (`render_escena.py`) and ffmpeg.

## Running on Modal or Colab

The code travels with each run, not with the service: `src/remote/paquete.py` packs the solver and the project, so a run always uses the code that was on the laptop when it was launched.

- **If a solver imports a new file, add it to `CODIGO` in `src/remote/paquete.py`.** Otherwise it works on the laptop and fails remotely.
- `src/remote/modal_general.py` turns the spending cap into seconds with the prices of your account, and the container itself enforces it. If the program is closed the run goes on, and the project reconnects when it is opened again.
- `MOTOR_MODAL_SIMULADO=/some/folder` does the whole round trip without Modal and without spending: the "container" is a local process. Use it before any paid run.

## Tests

They compare against something computed in another way: an exact solution, a conservation law, or another version of the solver. Run them from the project folder. Each one ends with an error if anything fails.

| Command | What it checks | Time |
|---|---|---|
| `python src/combustion/cfd_general_3d.py --pruebas` | conservation, exact shock tube, inlets and outlets, wedge, compiled against JAX | ~1 min |
| `python src/combustion/gotas.py --pruebas` | vapor pressure, drag, evaporation, conservation between drops and gas | ~1.5 min |
| `python tests/pruebas_arbol.py` | adaptive mesh. Accepts names to run only some, e.g. `sod giro` | ~2 min |
| `python src/sim/termico_general.py --pruebas` | conduction, melting, energy balance | ~20 s |
| `python src/sim/refrigeracion.py --pruebas` | the coolant along the channel | ~6 s |
| `python src/app/revisar_idioma.py` | interface texts without a translation | ~1 s |

Times are from an 8-core laptop without a GPU. After changing a solver, also do a short real run (0.1 ms) and look at the far field: two one-hour runs were once lost to an open boundary that a short one would have exposed.

`python src/combustion/cfd_general_3d.py --proyecto projects/NAME --banco 20` takes 20 steps and says how long the whole run would last.

## How to add things

**What changes together:**

| To add… | Change |
|---|---|
| **An input value** | `entradas.py`; the argument in the solver's `main`; `opciones_solver` in `src/remote/paquete.py`; its field in the interface |
| **A type of boundary** | `TIPOS_BC` in `src/app/web/util.js` and its fields in `geo.js`; `CODIGO` in `cfd_general.py`; its parameters in `cargar` (2D) and `parametros` (3D); its ghost state in `fantasma` (2D) and `fisica` → `contorno` (3D); `_borde` in `compilado.py` |
| **A term in the equations** | `rhs` in `cfd_general.py`, `cfd_general_3d.py` and `cfd_arbol.py`; `_medio_paso` in `compilado.py`; if it limits Δt, `dt_de` too |
| **A field to look at** | the frame in both solvers (`imagenes` in 2D, `gas_entero` and `cuadro_a_disco` in 3D), with its `rangos` and `CMAPS`; its rounding step in `PASO` (`cuadros.py`); `png_cuadro` in `servidor.py`; `gas_vista.py`; `CAMPOS_VER` in `app.js`; for videos, `videos.js` and `render_general.py` |
| **A propellant** | nothing: it can be created in the Reaction window. To ship it with the program, `REACCIONES` in `entradas.py` |
| **A coolant** | `src/combustion/tablas_refrigerantes.py`, which rebuilds the tables (needs CoolProp) |
| **A file that a solver imports** | `CODIGO` in `src/remote/paquete.py` |
| **Any text on screen** | its translation in `en.json`; then run `revisar_idioma.py` |

**A sensible order for new physics:**

1. Write it in JAX in `cfd_general_3d.py`, and run with `MOTOR_JAX=1`.
2. Add a test that compares it with something you can solve by hand.
3. Repeat it in `compilado.py`, and extend `pruebas_compilado` so that it exercises the new term. If the test does not use it, it cannot notice that it is missing.
4. Take it to 2D and to the adaptive mesh, or make them refuse the option with a clear message.

What is still missing, and why, is under *Pendientes* in the [manual](MANUAL.md#pendientes).

## Traps

- **Use float64.** The density jumps at the flame and at shock waves need it. float32 matched in short runs, but it has not been checked in long ones.
- **Never fix pressure and velocity at the same subsonic inlet.** One wave travels from the chamber towards the inlet and needs something free to adjust; with both fixed, it bounces back.
- **An error in the throat area goes straight into the chamber pressure**, because p_c = ṁ·c\*/A_t. The mesher reports the area it ended up with. Look at it.
- **A steady pressure is not a validated one.** Nothing here has been compared with a hot fire.
- **`max` can hide a NaN.** Divergence is detected when a NaN reaches Δt. The compiled version propagates it on purpose; keep it that way.
- **With droplets, two correct runs drift apart.** A difference of 10⁻¹⁵ decides which cell a drop falls in. Compare averages, not cells.
- **Renaming or moving the project folder** is safe with the program closed. If it is in your applications menu, run `./iniciar.sh --menu` again.

## A private copy of this repository

GitHub does not let you change the visibility of a fork by itself: a fork of a public repository is public. For private work you need a **separate private repository** that starts from this one and can still receive its updates.

**Create it** (with [GitHub CLI](https://cli.github.com); an empty private repository made on the website works too). Run this in the folder where you will do the private work:

```bash
gh repo create NEW_NAME --private
git remote rename origin public                   # the public repository, only to read from
git remote set-url --push public DISABLED         # a push there now fails, even by mistake
git remote add origin https://github.com/YOUR_USER/NEW_NAME.git
git push -u origin main
```

**Bring in what changes in the public one:** `git fetch public && git merge public/main`

**Publish a finished piece.** Do it from a separate, clean clone of the public repository, taking only the commits you choose:

```bash
git clone https://github.com/JpUser1234/ORocket-LiqSim.git public-clone
cd public-clone
git fetch /path/to/the/private/folder main
git cherry-pick COMMIT
git diff origin/main                              # everything that is about to become public
git push origin main
```

- **Do not merge the private branch into the public one.** A merge brings its whole history, including files that were deleted later. `cherry-pick` brings one commit.
- `projects/`, `results/` and `renders/` are ignored by Git: neither repository gets them. Back them up separately.
- Files excluded through `.git/info/exclude` are only excluded in that folder: a new clone does not have that list.
- The code is under the GPL v3. Using and changing it in private does not oblige you to publish anything. If you give the program to someone, they are entitled to its source code under the same license.

## Glossary

| In the code | Meaning |
|---|---|
| `malla`, `celda`, `cara`, `borde` | mesh, cell, face, boundary |
| `tapa`, `semilla`, `recinto` | cap, seed, enclosure (the air around the plume) |
| `cuña`, `vuelta` | wedge, full turn |
| `árbol`, `nivel` | tree (adaptive mesh), refinement level |
| `cuadro`, `serie`, `corrida` | frame, time history, run |
| `gota`, `paquete` | droplet, parcel |
| `pared`, `roce`, `giro` | wall, friction, swirl |
| `puerta`, `prueba` | a check that must pass before a long run, test |
| `trabajo`, `obrero` | background job, worker process |
| `guardar`, `leer`, `cargar` | save, read, load |
| `Yo`, `Yf`, `Ya`, `Yp` | mass fraction of oxidizer, fuel, air, products |
