# Multiphysics: optical heating

The first multiphysics step (roadmap M9) couples the time-harmonic solution to a steady
heat-conduction problem on the same mesh. Conventions as everywhere: time dependence
$e^{-i\omega t}$, SI units, lossy media have $\mathrm{Im}\,\varepsilon_r > 0$.

## Absorbed power density

The time-averaged power dissipated per volume by a time-harmonic field is

$$
q(\mathbf{x}) = \frac{\omega\varepsilon_0}{2}\,\mathrm{Im}\big(\varepsilon_r(\mathbf{x})\big)\,
|\mathbf{E}(\mathbf{x})|^2 \qquad [\mathrm{W/m^3}],
$$

the integrand of the absorbed power of `physics/postprocess.hpp` (in 2D the density is per
unit length of the invariant direction, so the integral is W/m). It is discontinuous at
material interfaces (the jump of $\mathrm{Im}\,\varepsilon_r$) and, with the Nédélec field,
also in its normal component across every facet; it is piecewise polynomial of degree $2p$
on affine cells.

`physics::absorbed_power_load` therefore does not represent $q$ in a continuous space but
assembles its load on the H1 space directly, cell by cell at the quadrature points,

$$
b_i = \sum_K \int_K \phi_i\, q_h, \qquad q_h = \tfrac{\omega\varepsilon_0}{2}\,
\mathrm{Im}(\varepsilon_{r,K})\,|\mathbf{E}_h|^2 ,
$$

which is exact for the polynomial integrand with the rule of degree $2p + 2$ (the
`source_reference` member of `assembly::ScalarForm` evaluates a source in reference
coordinates of the cell being assembled). The sum of the vertex entries of $b$ is the
absorbed power (the constant 1 of the hierarchical basis has coefficient 1 on the vertex
functions and 0 on the bubbles). `absorbed_power_density` returns the hierarchical H1
interpolant of $q_h$ instead, for export and plotting; it smears the jump at an interface
over one cell and is not meant for integration.

## Heat conduction

The temperature solves the steady heat equation with the thermal conductivity $\kappa$
[W/(m K)] per material tag,

$$
-\nabla\cdot(\kappa\nabla T) = q \ \text{in } \Omega, \qquad
T = T_D \text{ on } \Gamma_D, \qquad \kappa\,\partial_n T = 0 \text{ on } \partial\Omega\setminus\Gamma_D ,
$$

in the weak form $\int_\Omega \kappa\nabla T\cdot\nabla v = \int_\Omega q\,v$ on the
hierarchical H1 space of `docs/theory/scalar-fem.md`: `physics::Thermal` assembles the
stiffness matrix with the per-cell conductivity (`assemble_h1` with a form per cell), takes
the fixed temperatures on tagged facets as Dirichlet data (`dirichlet_values`, eliminated
symmetrically), leaves the other walls adiabatic (natural condition) and solves with the
direct solver backends. On a locally refined mesh the H1 hanging-node constraints are
applied before the elimination, as in the scattering problem. `solve(q)` takes source
coefficients on the same map (load $Mq$), `solve_load(b)` an assembled load such as the
absorbed power, `total_power(q)` integrates source coefficients. Temperature-dependent material
data follow with the feedback loop of the next roadmap item.

### Heat flux and convection on the boundary

On tagged boundary facets $\Gamma_N$ a heat flux into the body and a convective transfer act,

$$
\kappa\,\partial_{n} T = q_s(x) - h\,(T - T_\infty) \quad\text{on } \Gamma_N
\qquad (n \text{ the outward normal, } q_s \text{ the heat flowing in}),
$$

in the weak form $\int_\Omega \kappa\nabla T\cdot\nabla v + \int_{\Gamma_N} h\,T v =
\int_\Omega q v + \int_{\Gamma_N} (q_s + h T_\infty)\,v$: the convection matrix
$H_{ij} = \int h\,\phi_i\phi_j$ (`convection_matrix`) joins the stiffness, the boundary load
(`boundary_load`, constant $q_s$ and $h$ per tag from `ThermalSetup::heat_flux`,
`::convection`) the right-hand side; a flux that varies along the facets – an absorbed
irradiance – is the load `flux_load(tag, q_s)` of a function or a `GridField`, added to the load
of `solve_load`. The surface rules are those of the traction loads of the elasticity
(`surface_quadrature`, order $2p_{\max}$ + extra). With $h > 0$ the problem is well posed
without a fixed temperature. A flux absorbed in a thin layer enters as $q_s$, so the mesh need not
resolve the penetration depth. `total_boundary_power` is $\int_{\Gamma_N} q_s$.

### Axisymmetric heat conduction

With `ThermalSetup::axisymmetric` the 2D mesh is the meridian $(r, z)$, $r \ge 0$, and every
form carries the weight $r$ (per radian):

$$
\int \kappa\,\nabla T\cdot\nabla v\; r\,dr\,dz + \int_{\Gamma_N} h\,T v\; r\,ds =
\int q\,v\; r\,dr\,dz + \int_{\Gamma_N} (q_s + h T_\infty)\,v\; r\,ds .
$$

On the axis the natural condition $\partial T/\partial r = 0$ holds (the weight vanishes there);
`axis_tag` names the axis facets for a check. Powers, loads and `total_power` are per radian
(×2π for the body). The quadrature order is raised by one for the weight. The temperature lives
on the same map as the axisymmetric elasticity, whose thermal strain takes it directly
(`ElasticitySetup::temperature`).

## Feedback: temperature-dependent permittivity

With a thermo-optic coefficient the loop closes: the permittivity of a material follows its
temperature, $\varepsilon_r(T) = \varepsilon_r(T_0) + \frac{d\varepsilon_r}{dT}(T - T_0)$ with a
complex coefficient per tag (the imaginary part changes the absorption, the real part the
resonance position), and the optical problem has to be solved again. `physics::ThermoOptical`
runs the fixed-point iteration

$$
\mathbf{E}^{(n)} = \text{Scattering}\big(\varepsilon_r(T^{(n-1)})\big), \qquad
T^{(n)} = (1 - r)\,T^{(n-1)} + r\,\text{Thermal}\big(q(\mathbf{E}^{(n)})\big),
$$

starting from $T^{(0)} = T_0$, until $\max|T^{(n)} - T^{(n-1)}|$ falls below a tolerance;
the permittivity is evaluated at the cell centroid and stored as a per-cell override of the
`MaterialMap` (`set_cell`), so every downstream quantity — forms, absorbed power, load —
sees the heated material. The relaxation $r \in (0, 1]$ damps the iteration when the
coupling is strong (absorption that grows with temperature can run away physically, too);
without any thermo-optic coefficient the first pass is the answer. The state returned
carries the final solution, temperature, materials, absorbed power and the history of the
temperature changes.

**Verification** (`tests/unit/physics/test_thermo_optical.cpp`): without a coefficient the
loop reproduces `Scattering` + `Thermal` in one pass; with one, the fixed point is
self-consistent (the permittivities of the final temperature reproduce the final temperature
to $10^{-5}$ K), the temperature shift scales linearly with a small coefficient (ratio 2
for twice the coefficient, within 10 %), and under-relaxation reaches the same fixed point.

## Carrier generation for device solvers

Every absorbed photon of energy $\hbar\omega$ creates one electron–hole pair, so the
generation rate of a monochromatic field is $G = q / (\hbar\omega)$ [1/(m³ s)].
`physics::absorbed_power_per_cell` integrates $q$ over every cell (the same quadrature as
`absorbed_power`, which is now its sum) and `hpfem.pv` builds the device-solver quantities
on top: the generation rate per cell (power over photon energy and cell measure) and as an
H1 field, the spectral sum over several monochromatic solutions with the weights
$w_\lambda = S(\lambda)\,\Delta\lambda / I_0$ (spectral irradiance times band width over the
intensity of the unit incident wave each solution was computed with), the laterally
averaged depth profile $G(z)$ for one-dimensional device solvers (volume-weighted bins
over the cell centroids) and the export as meshio cell data or CSV. A damped plane wave
$e^{ik n x}$ gives the Beer–Lambert profile $G \propto e^{-2k\,\mathrm{Im}(n)\,x}$, which
the Python test recovers from the binned cells to 1 %. `examples/solar_cell_texture`
combines light trapping, generation profile and heating of a textured silicon cell.

A thermal problem on the optical mesh is usually over-resolved in the metal and
under-resolved far away — the optical PML region has no thermal meaning and is simply part
of the conducting domain (the heat sink is wherever the fixed temperature is set).

### Time-harmonic heating

A modulated heat input (a chopped laser) with $T = \bar T + \mathrm{Re}(\theta\,e^{-i\omega t})$
(the convention of the optical solvers) gives for the complex amplitude

$$
-\nabla\cdot(\kappa\nabla\theta) - i\omega\,\rho c\,\theta = \hat q, \qquad
\kappa\,\partial_n\theta = \hat q_s - h\,\theta \ \text{on } \Gamma_N, \qquad \theta = 0 \ \text{on }
\Gamma_D ,
$$

assembled as $K - i\omega C + H$ with the heat capacity matrix $C_{ij} = \int \rho c\,\phi_i\phi_j$
(`capacity_matrix`; `ThermalSetup::angular_frequency`, `heat_capacity`,
`background_heat_capacity`), complex symmetric like the lossy Maxwell operators. The fixed
temperatures and $T_\infty$ are amplitudes then (usually 0); the mean $\bar T$ is the steady run
with the mean power on the same mesh. The solution decays and oscillates over the diffusion length
$\mu = \sqrt{2\kappa/(\rho c\,\omega)}$ (the wavenumber $\sigma = (1 - i)/\mu$): the mesh must
resolve $\mu$ in every material. At the modulation frequencies of a dilatometer the mechanics is
quasi-static, and the axisymmetric or 3D elasticity takes the complex amplitude as its
temperature (the thermal strain $\alpha\theta$; the assembly is complex). $\omega = 0$ is the steady
problem.

**Verification of the time-harmonic form.** `tests/unit/physics/test_thermal_harmonic.cpp`: the
thermal wave of a surface flux on a half space (strip cut at $12\mu$),
$\theta = \hat q_s/(\kappa\sigma)\,e^{-\sigma x}$, $|\theta(0)| = \hat q_s\mu/(\kappa\sqrt 2)$ at
$45^\circ$, to $10^{-5}$ (Carslaw & Jaeger, periodic surface heating); a plate on a fixed
temperature, $\theta = \hat q_s \sinh(\sigma(d - x))/(\kappa\sigma\cosh\sigma d)$, to $10^{-7}$ and
$\omega = 0$ as the steady plate; two layers against the 1D solution of the layered half space (the
reflection of the effusivities $e = \sqrt{\kappa\rho c}$); a disc of radius $\mu/20$ on a half
space in the axisymmetric form against the point source $P/(2\pi\kappa R)\,e^{-\sigma R}$ to 1 %; a
complex uniform amplitude expands freely through the elasticity; setup errors.

**Verification of the boundary terms and the axisymmetric form.**
`tests/unit/physics/test_thermal_boundary.cpp`: a strip with a flux $q_s$ at $x = 0$ and
$T = T_0$ at $x = L$ has $T = T_0 + q_s(L - x)/\kappa$ exactly (also on a hanging-node mesh), the
power of the flux equals $q_s$ times the width and equals what the fixed temperature takes out;
the same strip cooled by convection at $x = L$ (no fixed temperature) has $T(L) = T_\infty +
q_s/h$, $T(0) = T(L) + q_s L/\kappa$ exactly; a flux on a constant `GridField` gives the load of
the constant flux, $q_s = 3x^2$ integrates to 1. Axisymmetric: a uniform flux on a disc of radius
$a$ on a half space (truncated at $200a$) gives the centre temperature $q_s a/\kappa$ and the mean
over the disc $8 q_s a/(3\pi\kappa)$ to 0.5 % (Carslaw & Jaeger, *Conduction of Heat in Solids*,
the disc source on a semi-infinite solid); radial conduction in a hollow cylinder,
$T = T_a + (T_b - T_a)\ln(r/a)/\ln(b/a)$, converges at $p + 1$ in $L^2$ and $p$ in $H^1$; a solid
cylinder with a uniform source, $T = T_b + q(b^2 - r^2)/(4\kappa)$, is exact for $p = 2$ (the
axis inside) and its power per radian is $q b^2 H/2$; a ball, $T = q(R^2 - \rho^2)/(6\kappa)$, to
$2\cdot 10^{-4}$ on the curved meridian; a ball at a uniform temperature from `Thermal` expands
freely in the axisymmetric elasticity, $u = \alpha\,\Delta T\,x$; setup errors (unknown tags, $h <
0$, axis facets off $r = 0$, $r < 0$, an axisymmetric 3D problem).

**Verification.** `tests/unit/physics/test_thermal.cpp`: a uniform field in a lossy block
gives the expected density, the vertex sum of the load equals `absorbed_power` to
$10^{-10}$; a two-material strip with $T = 0$ and $T = 1$ at its ends has the exact
interface temperature $\kappa_2/(\kappa_1 + \kappa_2)$ (piecewise linear, exact for
$p \ge 1$, also on a hanging-node mesh); setup errors. `tests/convergence/heat_conduction.cpp`:
a plane wave $E_y = E_0 e^{iknx}$ with complex $n$ in a lossy slab (interpolated into the
Nédélec space) has the density $q_0 e^{-ax}$, $a = 2k\,\mathrm{Im}\,n$, and with $T = 0$ at
both ends of the strip the closed-form temperature

$$
T(x) = \frac{q_0}{\kappa a^2}\Big[1 - e^{-ax} - \frac{x}{L}\big(1 - e^{-aL}\big)\Big];
$$

the relative $L^2$ error of the computed temperature decays exponentially under
p-refinement ($9.6\cdot10^{-2}$, $1.0\cdot10^{-3}$, $3.5\cdot10^{-5}$, $1.1\cdot10^{-6}$,
$6.1\cdot10^{-9}$ for $p = 1..5$ on eight cells) and with rate $\ge p$ under h-refinement —
the Nédélec interpolant of the wave is $O(h^p)$, so the temperature cannot do better than
the field it is driven by.
