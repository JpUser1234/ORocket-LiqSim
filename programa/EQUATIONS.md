# Where each equation comes from

**English** · [Español](ECUACIONES.md)

The program does not explain physics on screen: its “?” bubbles only say what to enter in each field. This document gives the reasoning behind every relation it uses. The numerical details (scheme, boundaries, checks) are in [`combustion/README.md`](../combustion/README.md), in Spanish.

## Inlets

**Velocity of an inlet with a given mass flow.** In one second, a prism of base A and height V crosses the face, which is a mass ρ·A·V. That has to equal ṁ, so V = ṁ/(ρ·A). A gas inlet uses the same ṁ/A with the density of the vapor, ρ = p/(R·T), far lower than that of the liquid: that is why it enters so much faster.

**Total-pressure inlet.** A gas at rest at p₀ that accelerates without losses trades pressure for velocity: p₀ = p + ½ρV² when it is slow. With compressibility this becomes the isentropic relation, and solving it for the Mach number gives M² = 2/(γ−1)·[(p₀/p)^((γ−1)/γ) − 1]. With p₀ fixed and p set by the chamber, the mass flow follows on its own.

**Swirling cone.** The jet leaves tilted by α from the axis, and V splits into V·cos α (axial) and V·sin α (tangential). With no torque to slow it down, angular momentum per kilogram is conserved: r·u_θ = R_port·V_port. That is why u_θ grows closer to the axis.

## Liquids

**Mass flow through an orifice.** Bernoulli between the tank and the orifice: the pressure that is lost is gained as velocity, Δp = ½ρV², so V = √(2Δp/ρ). A real orifice only passes a fraction Cd of that: ṁ = Cd·A·√(2ρΔp).

**Droplet size.** The wind flattens the droplet with ρ_g·V², and surface tension holds it together with σ/d. Their ratio is the Weber number, We = ρ_g·V²·d/σ. Above 12 the droplet breaks up, so the largest one left has d = 12σ/(ρ_g·V²). It is an order of magnitude; a measurement of the injector is always better.

**What evaporates by itself.** If the liquid arrives hotter than its boiling point at chamber pressure, it has an excess heat of c·(T − T_b) per kilogram. Every kilogram that boils spends L. The fraction that boils is c·(T − T_b)/L.

**Film thickness.** In a swirl injector, centrifugal force pins the liquid to the outer wall and leaves a gas core in the middle. The flow passes through a ring of perimeter 2πR and thickness e: ṁ = ρ·u_axial·2πR·e, hence e = ṁ/(2πR·ρ·u_axial).

## Chemistry

**Enthalpy of a reactant.** It is measured against its elements at 298 K, which count as 0. For a liquid, it is that of the ideal gas at its temperature minus the latent heat: evaporating it costs energy that comes out of the combustion.

**Chamber temperature.** The equilibrium needs two things from each reactant: its atoms, which are neither created nor destroyed, and its enthalpy. In a chamber without losses, the products must add up to the same enthalpy as the reactants, and the temperature that satisfies this is the chamber temperature. It is lower than complete combustion would give, because part of the products dissociates (CO, H₂, OH, H, O) and dissociation absorbs energy.

**Stoichiometric O/F.** Each C needs 2 O (CO₂), each pair of H needs 1 O (H₂O), and the O already carried by the fuel is subtracted: O/F_st = (2C + H/2 − O)_fuel / O_oxidizer, in atoms per kilogram. φ = O/F_st / O/F; if φ > 1 there is not enough oxygen, and the products carry CO and H₂.

**Reaction rate in the CFD.** One kilogram of mixture carries s_ox = OF/(1+OF) of oxidizer and s_fuel = 1/(1+OF) of fuel. The one that runs out first is in charge, and it is consumed over a time τ: ω = ρ·min(Y_ox/s_ox, Y_fuel/s_fuel)/τ. Equilibrium knows nothing about time, so τ does not come from it: it lumps together how long the propellants take to mix and burn. Any excess of either one stays unburned.

**c\*.** It is defined as p₀·A_t/ṁ. At the throat the flow is sonic and ṁ = p₀·A_t·√(γ/(R·T₀))·(2/(γ+1))^((γ+1)/(2(γ−1))). Solving for it leaves only γ, R and T₀: c\* depends on the gas, not on the nozzle. It also gives p_c = ṁ·c\*/A_t: any error in the throat area of the mesh goes straight into the chamber pressure.

**Gas radiation.** Only H₂O and CO₂ radiate appreciably; N₂, H₂ and O₂ have no dipole. The emissivity depends on T and on p·L (partial pressure times beam length), which measures how many molecules a ray goes through, with p_species = x·Pc and L = 0.9·D. At high pressure the lines broaden and the gas absorbs more for the same p·L: that is the pressure correction in Leckner's correlation.

## Flow

**Time step.** In one step, no wave (which travels at the velocity of the gas plus that of sound) may cross more than one cell: Δt = CFL·h/(|u| + c). That is why refining costs twice, in cells and in steps: the work grows as 1/h³ in 2D and as 1/h⁴ in 3D.

**Turbulent mixing D_t.** Eddies smaller than a cell are not resolved, and their mixing is modeled as diffusion. In a time t something diffuses over L ≈ √(D_t·t), so mixing two jets a distance L apart takes t ≈ L²/D_t. If that is longer than the time the gas spends in the chamber, it leaves unburned and Pc drops.

**Filling time.** The chamber holds a mass m = ρ·V and receives ṁ: it is renewed every τ ≈ ρ·V/ṁ. With 300 cm³ of gas at 2 kg/m³ and 1.1 kg/s that is about 0.5 ms, and steady state arrives after about 3τ.

**Isp.** It is the impulse per kilogram of propellant, F/ṁ, divided by g₀ so that it comes out in seconds. Thrust is the momentum crossing the exit plus (p − p_amb)·A. With an enclosure it is measured at the nozzle exit, not at the edge of the enclosure, where the air dragged along by the jet would be counted too.

**Non-reflecting outlet.** If the boundary fixes the pressure, an incoming wave has to cancel out there, and that is only possible if an equal wave of opposite sign travels back: an echo. The non-reflecting boundary copies the pressure of the gas and nudges it towards ambient, so that the average does not drift. If the gas leaves supersonically nothing needs to be imposed: every wave travels outwards (u > c).

**Wall with friction and heat.** The boundary layer is tenths of a millimeter thick and does not fit in a cell. Instead of resolving it, the program computes how much heat and momentum it takes away, and subtracts them from the cell next to the wall. The same eddy that brings hot gas closer also brings fast gas, so the two fluxes go together: h/(ρV·c_p) ≈ τ/(ρV²). With Colburn's correction, τ = h·Pr^⅔·V/c_p.

## Geometry and meshes

**Gas volume.** It is the box around the engine minus the solid, split by the caps. The piece that contains the seed (a point 0.3 mm from the chosen face, on the side without material) is kept. If that piece touches the box, it is still connected to the outside: there is a leak.

**Type of each face, and the axis.** They come from the shape, not from the CAD label: a plane if the normal does not change; a surface of revolution if all its normal lines cross one same line, the axis; a cylinder if the radius is also constant, a cone if it grows linearly. The automatic axis is the line for which this holds over the most area.

**Axisymmetric 2D.** Each cell is a ring, of volume 2πr·h² (Pappus). The axis is a boundary of zero area (2π·r·h with r = 0), so nothing crosses it. A cap away from the axis is spread over a ring of the same mean radius: unrolled, it is a strip of length 2π·r̄ and width w, and w = A/(2π·r̄) conserves the area, and with it the mass flow.

**Planar 2D.** A prism of depth L. In the round engine the area grows with the square of the radius (π·r²), and in a prism only with the height (2·r·L): the area ratio of the nozzle comes out different, and so do the Mach number, Pc and thrust. The automatic L = V/A_section conserves the volume; to conserve the throat area instead, 2·r_t·L = π·r_t², so L = π·r_t/2.

**Wedge.** A slice of 360°/k stands for the whole engine only if everything the gas sees stays the same when the engine is rotated by 360°/k: then what leaves through one side is the same as what enters through the other. Along θ, as many cells are used as it takes for the arc r·Δθ to measure ≈ h; with a fixed number, those next to the axis would be slivers and the time step would go to zero.

**Uniform 3D.** One ray per column counts how many times it crosses the surface of the gas; if the number is odd, the cell is inside. That makes V/h³ cells.

**Adaptive 3D.** From each wall a ray is cast to the opposite one; that width divided by the requested number of cells is the cell size there. Moving away, the size doubles every 4 cells or more, and two neighbors differ by one size at most. The flux between a coarse cell and its 4 fine neighbors is computed on the fine faces, so mass is conserved. If the mesh follows the flow, every 100 steps it splits the cells where the jump to a neighbor exceeds 12%; splitting shares out what was there and merging averages it, so mass and energy do not change.

## The 3D view of a run

**From a point in the CAD to a cell.** In 2D the engine is a body of revolution, so everything at the same distance along and from the axis is worth the same. A point x lies at s = (x − o)·a along the axis, and what remains after removing that part is its radius, r = |x − o − s·a|: its value is that of cell (s, r). In a wedge the flow repeats every 360°/k, so the point is first rotated until it falls inside the slice.

**Swirl.** The velocity around the axis is the part of v along t = a × r̂, the direction perpendicular to both the axis and the radius: u_θ = v·t.

**Temperature, pressure and Mach from what the solver conserves.** The solver carries mass, momentum, energy and mass of each species per unit volume. The total energy E is thermal + kinetic + chemical, so the thermal part is e = E − ½ρv² − ρ(Y_ox + Y_fuel)·q. In an ideal gas e = ρ·c_v·T and p = ρ·R·T, with c_v = R/(γ − 1): dividing one by the other leaves p = (γ − 1)·e. From p comes T = p/(ρ·R), and the Mach number is v over the speed of sound, √(γp/ρ).

**Transparency of the gas volume.** Over a stretch ds, the gas blocks light in proportion to how much there is: dI = −κ·I·ds. Separating variables, dI/I = −κ·ds, and integrating, I = I₀·e^(−∫κ ds) (the Beer–Lambert law). A stretch of length ds lets e^(−κ·ds) through, so it covers α = 1 − e^(−κ·ds) of what lies behind it. Each line of sight adds colour from front to back: C += (1 − A)·α·c and A += (1 − A)·α, where 1 − A is the light still getting through.

**What turns transparent.** κ = κ₀·v, with v between 0 and 1. With d = how far the value is from calm, d₀ the threshold below which nothing shows and t = (d − d₀)/(d₁ − d₀): v = 3t² − 2t³. It is the cubic with v(0) = 0, v(1) = 1 and v′(0) = v′(1) = 0, which is why no edge is visible. κ₀ = 3/D, with D the exit width: a fully visible column that wide lets e⁻³ = 5 % through. This is only drawing: it is not the gas radiation.

## Wall and cooling

**Heat from the gas to the wall.** q = h·(T_aw − T_s). T_aw is the temperature that an uncooled wall settles at: the gas is brought to rest in the boundary layer and gives back almost all of its kinetic energy, T_aw = T + r·V²/(2c_p). h (Bartz) comes from the turbulent pipe, Nu ∝ Re^0.8, hence h ∝ (ρV)^0.8/D^0.2: the throat rules, because ρV peaks there.

**Inside the metal.** What builds up in a piece is what comes in minus what goes out: ρc·∂T/∂t = ∇·(k∇T). Heat advances ≈ √(α·t); in steel, about 6 mm in 7.5 s.

**Heat picked up by the liquid.** All the heat that crosses the wall is carried away by the stream: ṁ·c·ΔT = Q. Twice the mass flow, half the ΔT.

**Liquid film.** Next to the wall there is a nearly still layer of thickness δ that heat crosses by conduction, h = k/δ. Turbulence thins it, δ ∝ 1/Re^0.8, and so h ∝ u^0.8: narrowing the channel cools better.

**Pressure drop.** Friction slows the liquid down: Δp = f·(L/D)·ρu²/2. Halving the gap doubles u: it cools 2^0.8 ≈ 1.7 times better, and costs 4 times more pressure because of u², and as much again because of D.
