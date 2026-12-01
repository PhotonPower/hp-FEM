# Changelog
All notable changes to this project are documented here (Keep a Changelog, SemVer).

## [Unreleased]

## [0.8.0] — 2026-12-01
### Added
- Time-harmonic heat conduction (RTT-Fusion #168): `ThermalSetup::angular_frequency` (ω, convention
  e^(−iωt)) with `heat_capacity` (ρc by cell tag) and `background_heat_capacity`; the solution is
  the complex amplitude θ of T = T̄ + Re(θ e^(−iωt)), the system K − iω C + H with the heat
  capacity matrix `Thermal::capacity_matrix`. With the boundary flux and convection (#166) and the
  axisymmetric form (#167); the amplitude goes into the elasticity as a complex temperature. ω = 0
  is the steady problem. Tests: the thermal wave of a surface flux (amplitude q μ/(κ√2), 45°), a
  plate, two layers, a small disc on a half space against the point source, the complex
  temperature through the elasticity; theory in `docs/theory/multiphysics.md`.
### Fixed
- The boundary condition of #166 was described with the inward normal; it is
  κ ∂T/∂n = q_s − h (T − T∞) with the outward normal (q_s the heat flowing in) – the code was
  right (header, theory).

## [0.7.0] — 2026-12-01
### Added
- Heat flux and convection on the boundary of `physics::Thermal` (RTT-Fusion #166):
  `ThermalSetup::heat_flux` (q_s [W/m²] by facet tag) and `::convection` (h, T∞ by facet tag),
  the boundary condition κ ∂T/∂n = q_s − h (T − T∞); a flux that varies along the facets – an
  absorbed irradiance – as `Thermal::flux_load(tag, q_s)` of a function or a `GridField`;
  `convection_matrix`, `boundary_load`, `total_boundary_power`. With h > 0 no fixed temperature
  is needed. Python: the same on `ThermalSetup`, `Thermal2D/3D`.
- Axisymmetric heat conduction (RTT-Fusion #167): `ThermalSetup::axisymmetric` and `axis_tag`
  as in `ElasticitySetup`, the meridian with the weight r (per radian); the temperature goes
  straight into the axisymmetric elasticity's thermal strain.
- Tests `test_thermal_boundary` (strip with flux, convection, power balance, grid flux, disc on a
  half space after Carslaw & Jaeger, hollow cylinder rates, solid cylinder and ball with a
  source, free thermal expansion through the elasticity, validation); theory in
  `docs/theory/multiphysics.md`.

## [0.6.1] — 2026-11-27
### Added
- 3D ring resonator on the quarter model (M12 stage B, issue #210): `ring_mesh.py --quarter` and
  `run.py --quarter` split the launch at port 1 into the four mirror parities about x = 0 and
  y = 0 (magnetic or PEC wall on each plane), four one-port problems on a quarter of the half
  model whose reflection coefficients combine into the S-parameters of the full device; exact
  against the quarter mesh mirrored into the half model (`mirror_quarter`, 3.5e-12). The pole
  fit flags a resonance outside the sampled wavelengths as an extrapolation (`fit["inside"]`).
  The local run at p = 2 / 2 (63.6 k DoFs per parity, 4.7 GB) is lossless to six digits but does
  not resolve the resonance (`docs/validation.md` F,
  `benchmarks/results/2026-11-27-validation-ring3d-quarter-p2.json`).

## [0.6.0] — 2026-11-26
### Added
- Point inversion x → 2c − x for any excitation (issue #244, 3D): the cyclic symmetry of order 2
  with R = −I (`CyclicSymmetry::point_inversion(center, normal, master, slave)`) computes the half
  domain on one side of a plane through c, the two halves of the cut plane coupled by
  `assembly::inversion_pair` (phase ±1 for the parts even and odd under the inversion); the curl
  of the projected excitation takes the factor det R. The halves share their dividing curve,
  whose edges the inversion swaps in pairs: `bloch_constraints` keeps one edge of each pair free
  (otherwise the constraints would form cycles) and refuses a centre that is not a mesh vertex;
  `tag_sector_sides` splits the cut plane by facet centroids. For structures with a centre of
  symmetry but no C_2 axis or mirror plane (e.g. a ball of a general anisotropic medium): exact
  against the full domain (fields, cross-sections, absorbed power, far field); a ball in a box,
  p = 4: 132 s instead of 227 s, the largest factors 2.7 times smaller (71 M instead of 190 M
  nonzeros in L + U, one order at a time). Python
  `CyclicSymmetry3D.point_inversion`, `inversion`, `hpfem.inversion_pair`.
- Cyclic symmetry: the orders m and n − m share one factorisation (issue #244, in place of the
  mirror planes of C_nv). In reciprocal media the system of order n − m on the sector is the
  transpose of that of order m (complex-conjugate cyclic constraints, symmetric curl–curl form
  and Dirichlet elimination), so `CyclicSymmetricScattering` solves it with the transposed
  factors of order m (`Scattering::solve_transposed` on the `KeptFactorisation`, with a residual
  check): ⌊n/2⌋ + 1 factorisations for a general excitation instead of n, one set of factors
  held at a time, no condition on the mesh. On by default (`CyclicOptions::pair_orders`), off
  for axial Bloch pairs with a complex phase; `num_factorisations()`, `partner(p)`. Paired and
  separate solves agree to 1e-10; 2D C_6 (721 k DoFs) 35 % faster, 3D C_4 (60 k DoFs, SparseLU,
  whose transposed solve is slower) 15 %. Python: `pair_orders`, `num_factorisations`,
  `partner`.
- Sector meshing for cyclic symmetry (`hpfem.meshing.Sector`, `sector_mesh`, `write_sector`,
  `Solid`; issue #244 S5): one sector of a C_n-symmetric structure around the z axis meshed with
  Gmsh, a disc, ball or cylinder domain with rings (mesh lines for material shells and a radial
  PML), z slabs and 2D shapes / 3D solids, the side at 2π/n the rotated side at 0 node by node,
  tags for the sides and the outer boundary; a structure without the symmetry is refused. The
  Mie cylinder on a C_6 sector agrees with the series to 2e-5 (p = 3), a rod cluster on C_6, C_3
  and C_2 sectors to 1e-6.
- Radial PML (`pml::RadialPml`, issue #244 S4, ADR-0005 amendment): the distance from a centre
  (2D circle, 3D sphere) or from an axis (3D cylinder, with optional slab layers along it) is
  stretched with the profile of `PmlProfile`; the materials become the full tensors
  det J J⁻¹ ε J⁻ᵀ and J μ⁻¹ Jᵀ / det J. Invariant under every rotation about the centre, so
  sectors of any cyclic symmetry C_n carry it. `ScatteringSetup::pml` and `ResonanceSetup::pml`
  hold a `pml::Pml` (a `PmlBox` or a `RadialPml`, converting implicitly from both);
  `CyclicSymmetricScattering` and `MirrorSymmetricScattering` refuse a layer that does not
  continue into the images (`Pml::is_invariant`), and crystals in a radial layer are checked
  for the PML stability condition along a fan of directions (`backward_wave_along`).
  `mesh::polar_disc` meshes concentric annuli by rings with curved circles, C_q-symmetric. The
  Mie cylinder in a circular layer converges to the series on the full disc and on a C_6
  sector (round-off agreement, `convergence_mie_cylinder_radial_pml`); the Mie sphere on the
  octant in a spherical layer matches the box layer. Python: `RadialPml2D/3D`, `polar_disc`,
  `setup.pml` takes either layer.
- Cyclic symmetry C_n for any excitation (`physics::CyclicSymmetricScattering`, issue #244 S1 +
  S2): `assembly::PeriodicPair` takes a rotation (`cyclic_pair`, `rotation_matrix`), coupling the
  two sides of a sector by E(Rx + a) = e^{2πim/n} R E(x) on the Nédélec and H1 spaces, with the
  DoFs on the axis set to zero unless m = 0; `PeriodicLocator` and the residual estimator turn the
  partner's fields. The excitation is split into its n azimuthal orders (`azimuthal_part`), each
  is solved on the sector, orders without excitation are skipped, and fields, cross-sections,
  absorbed power and far field (`CyclicSymmetricFarField`) of the full problem are reconstructed;
  `tag_sector_sides` tags the sides of a cut sector, `mesh::hexagon` is a C_6-symmetric mesh.
  Reproduces the full-domain solution on the same mesh to round-off (C_4 and C_6 in 2D, C_4 about
  z and C_3 about the body diagonal in 3D); the Mie cylinder under an oblique wave on the quarter
  converges to the series (`convergence_mie_cylinder_cyclic`). Python: `CyclicSymmetry2D/3D`,
  `CyclicSymmetricScattering2D/3D`, `CyclicSymmetricFarField2D/3D`, `azimuthal_part`,
  `tag_sector_sides`, `cyclic_pair`, `rotation_matrix`, `hexagon`, `PeriodicPair(rotation=...)`.
- Mirror symmetry for any excitation (`physics::MirrorSymmetricScattering`, issue #244 S3): a
  structure symmetric under up to Dim mutually orthogonal planes of any orientation is solved on
  the reduced domain; the incident field and current are split into their parity parts
  (`parity_part`, `mirror_image`), each is solved with PEC or magnetic walls on the planes,
  parts without excitation are skipped, and fields, cross-sections, absorbed power and far field
  (`MirrorSymmetricFarField`) of the full problem are reconstructed. `tag_mirror_plane` tags the
  cut facets. Reproduces the full-domain solution on the same mesh to round-off (2D coordinate
  and diagonal planes, 3D octant); the Mie sphere under an oblique wave converges on the octant
  (`convergence_mie_sphere_mirror`). Python: `MirrorPlane2D/3D`, `MirrorSymmetricScattering2D/3D`,
  `MirrorSymmetricFarField2D/3D`, `parity_part`, `mirror_image`, `tag_mirror_plane`.
- `hpfem.fouriergrating` and `hpfem fg model.json`: FourierGrating (RCWA) crossed-grating
  configurations computed unchanged with `hpfem.crossed`, results as FourierGrating's
  `efficiencies.csv` (M21 S3, #237); frames and polarisation conventions verified against
  FourierGrating's fields. `CrossedResult.field` for near fields. Example
  `examples/crossed_hole_array` (hole array against the RCWA, orders and near fields,
  docs/validation.md N).
- `hpfem.crossed`: crossed (doubly periodic) gratings in 3D in one call (M21 S2, #237). Layers
  with circular, elliptic, rectangular or polygonal holes / pillars, the Gmsh unit cell with
  periodic side faces, the layered background, PML, Bloch phases in x and y, s and p with one
  factorisation, the reflected and transmitted orders (m, n), absorption and energy balance;
  `CrossedResult.polarised` gives any other polarisation without a new solve.
- Diffraction orders (m, n) of crossed (doubly periodic) gratings in 3D (M21 S1, #237):
  `physics::diffraction_orders` on an `OrderPlane` (two lattice vectors at any angle, normal away
  from the structure) with the incident wave subtracted, complex vector amplitudes and
  efficiencies per order; Python `hpfem.OrderPlane`, `hpfem.DiffractionOrder3D` and the 3D
  overload of `hpfem.diffraction_orders`. Convergence test `crossed_grating_orders` (a film
  against the transfer matrix, energy balance and C4 symmetry of a hole array).
- Validation of the guided-mode poles above crystals (M19 S7e-2b, `docs/validation.md` O, issue
  #205): a dipole above a guiding tilted crystal slab by array scanning against the
  deformed-path reference, on a server. With the β pre-pass and 8 β nodes the Purcell factors
  agree to 2.1e-3 for all four moments (x 6e-6, mixed 4.6e-4); without the pre-pass they stayed
  at 2e-3 to 6e-3. The records are in `benchmarks/results/`. `dipole_emission` no longer warns
  that this case is unvalidated (the warning for a crystal coupling the lines direction stays).
  M19 is complete.

### Changed
- The residual estimator weights the cells of an absorbing layer by the attenuation
  exp(−k |Im x̃|) of an outgoing wave from the start of the layer (issue #243,
  `EstimatorOptions::pml_weighting`, on by default; `Scattering`, `ConicalScattering`,
  `AxisymmetricScattering`; `pml::attenuation`, `adaptivity::scale_indicators`). Unweighted, a
  coarsely resolved layer took 60–90 % of η and most new unknowns: the hp loop on the Mie cylinder
  with R0 = 1e-10 stalled at a scattering-width error of 6e-3 at 38 000 unknowns. Weighted it
  reaches 3e-4 at 18 000, where uniform p = 3 gives 4.3e-3 at 22 000 (new case in
  `tests/convergence/mie_cylinder_hp.cpp`). `pml_weighting = false` restores the plain residual of
  the stretched problem.

### Fixed
- Python `EstimatorOptions(...)`: the constructor passed `difference_step` as `length_scale` and
  vice versa (positional aggregate initialisation against the member order), so
  `hpfem.EstimatorOptions()` had ℓ = 1e-4 instead of 1/k and a zero difference step; the
  attributes were right. Now set by name.
- Bloch-periodic constraints on matched 3D meshes: the two triangles of a square face share
  their bounding box, so every matched pair of faces was grouped with its neighbour and went
  through the interpolation fallback for non-matching facets (correct but slower, with the
  warning "neither matched nor nested"). A face with a coincident partner is now paired with it
  alone.
- Release wheels: the wheels workflow builds only CPython 3.10–3.14 again. The empty
  `CIBW_BUILD` of the tag builds selected every interpreter, so 0.5.1 also went to PyPI with
  wheels for free-threaded 3.14t and the 3.15 pre-release; the PyPI job now refuses such wheels.
- hp-adaptivity on the Mie meshes diverged (#234): `square_with_disc` and `box_with_ball`
  blended quadratically instead of linearly from the circle / sphere to the square / cube, so
  the first ring of cells outside the inclusion was about n (l − 1) times thinner than wide.
  In addition, `disc`, `ball` and both inclusion meshes split all squares / cubes along one
  diagonal, which left slivers along the circle in two quadrants. Their curved edges folded
  some cells (det J < 0 for `square_with_disc` at n = 4; 5e-4 of the straight value in
  `box_with_ball`). The residual estimator then blew up on a handful of cells, the hp loop
  refined only them, and the error grew. Now the blend is linear and every square / cube is
  split along the diagonal pointing away from the centre. The curved det J stays above 0.8 of
  the straight one, and the hp loop converges (`tests/convergence/mie_cylinder_hp.cpp`).
  Results on these meshes change within the discretisation error.
- `QuadraticGeometry::to_reference` took a tolerance of 1e-14 h, below the rounding of the
  coordinates for small cells far from the origin, and threw "Newton iteration did not
  converge". The tolerance is now relative to max(h, |x|).

## [0.5.1] — 2026-11-22
### Added
- Wheels for CPython 3.14 on Linux, macOS and Windows (cibuildwheel 4.3; the pull-request wheel
  builds now check the newest Python, 3.14). Python 3.14 is the default of current Homebrew and
  Linux distributions, where `pip install hpfem` 0.5.0 fell back to building the sdist.

### Fixed
- Agent reference, recipe R1 (Mie cylinder) and the example in `help(hpfem)`: a thicker PML with a
  milder profile (1.5, `PmlProfile(2, 1e-8)`) instead of 1.0 with the default profile, which
  logged "the PML is under-resolved"; the scattering width now agrees with the series to 2e-5
  (2.4e-4 before). New gotcha: what to do about that warning.

## [0.5.0] — 2026-11-20
### Added
- Release on PyPI (`pip install hpfem`): the job `pypi` of `wheels.yml` publishes the sdist and
  the wheels of a tag `v*` by trusted publishing (GitHub environment `pypi`, restricted to tags
  `v*`; it refuses a tag that does not match the package version). New macOS arm64 wheels
  (macOS ≥ 15, Apple Clang with the bundled Homebrew libomp) next to Linux x86_64 and Windows
  x86_64. Package metadata: authors, keywords, classifiers, project URLs.
- `hpfem.reference()` / `hpfem reference`: a compact command reference of the Python API for
  language-model agents that have the wheel but not the repository (`hpfem/llm_reference.md`,
  shipped in the wheel; also the docs page "Agent reference"). `python/tests/test_reference.py`
  checks every qualified `hpfem.*` name in it against the package; the wheel builds run it.
- Error estimation and hp-adaptivity for elasticity (M20 S5b, issue #213).
  - `adaptivity::elasticity_residual_estimate` and `axisymmetric_elasticity_residual_estimate`:
    residual indicators in the energy norm (equilibrium residual, traction jumps across interior
    and hanging facets, traction residual on the natural boundary incl. the free components of
    symmetry planes), scaled by the shear modulus; `Elasticity::estimate`, `energy_error`, and
    the same in Python.
  - Tests: zero indicators for solutions in the space (2D, 3D, hanging nodes, eigenstrain,
    axisymmetric), the closed-form boundary residual, effectivity and rate h^p on smooth plane
    and axisymmetric solutions.
  - Convergence test `elasticity_hp_corner`: the traction-free re-entrant corner with the
    Williams modes I and II; hp-adaptivity converges super-algebraically (slope −1.10 → −1.63
    against −0.27 for uniform refinement, effectivity 2.3–3.3).
- Axisymmetric elasticity for bodies of revolution (M20 S5a).
  - `ElasticitySetup::axisymmetric` with `axis_tag`: (u_r, u_z) on the meridian mesh, the hoop
    strain u_r / r, weight r, u_r = 0 on the axis.
  - `hoop_eigenstrain`, `hoop_strain`, `hoop_stress`. The assembly loop is now shared with the
    plane and 3D forms (`assemble_axisymmetric_elasticity`).
  - Tests: the patch test, the free sphere, and the hollow sphere under internal pressure against
    Lamé (8.4e-7).
- Elasticity coupled to the optics (M20 S4).
  - `Elasticity::mesh_velocity(u)` gives the ADR-0011 mesh velocity, which turns the shrinkage
    into the first-order change of an optical goal by `shape_derivative`.
  - `deformed_mesh` is consistent with it, `move_nodes(mesh, V, t)`.
  - Tests: the shape derivative against the optical solve on the deformed meshes (2e-4), the
    full shrinkage to first order, and Python.
- Elasticity output, Python API, validation and an example (M20 S3).
  - Output: `displacements_at`, `strain_energy`, `deformed_mesh`.
  - Python: `hpfem.Elasticity2D` / `3D` with the setups, conditions, `ElasticMaterial` and
    `GridField2D` / `3D` (`set_shrinkage_grid`).
  - Validation: the bonded strip against Timoshenko's bimetal formula, to 1e-8
    (`docs/validation.md` M).
  - Example: `examples/printed_block_shrinkage`, the shape error and wall pull-in of a printed
    resin block on glass.
- Elasticity: eigenstrain sources and free bodies (M20 S2).
  - `ElasticitySetup::shrinkage` (isotropic s(x)).
  - Thermal strain from a temperature on the same map (`temperature`, `thermal_expansion`,
    `reference_temperature`).
  - `GridField<Dim>`: bi- / trilinear interpolation on a regular grid, the data-port path.
  - `remove_rigid_modes`: 3-2-1 pins, equilibrium check and L2 projection onto the rigid-body
    modes (ADR-0016 §4a).
  - Tests: the free sphere (u = −s r to 1e-12), the laterally constrained layer, a stress-free
    linear temperature, a two-material thermal mismatch.
- Linear elasticity with eigenstrain (M20 S1, ADR-0016, issue #213): `physics::Elasticity<Dim>`
  on Dim copies of the scalar H1 space (component-major), plane strain in 2D.
  - Supports isotropic (E, ν) per cell tag, prescribed displacement components on tagged facets
    (clamping, symmetry planes), tractions, a body force and an eigenstrain field.
  - Works on meshes with hanging nodes and supports static condensation.
  - Point values, strain and stress.
  - Forms in `assembly/elasticity_forms.hpp`: Voigt helpers, `isotropic_stiffness`,
    `assemble_elasticity`, `elasticity_error`.
  - Tests: the patch test (p = 1 … 3, hanging nodes, condensation), the rigid-body kernel, a
    two-material bar under a traction, a stress-free uniform shrinkage, and a manufactured
    solution with the rates p + 1 / p in 2D and 3D. Theory in `docs/theory/elasticity.md`.
- `hpfem.materials`: titanium and chromium (`library["Ti"]`, `library["Cr"]`), Johnson & Christy
  1974 (doi:10.1103/PhysRevB.9.5056) via the refractiveindex.info database (CC0), 0.188–1.94 µm.
  They are the adhesion layers under gold films (BindOptiX #34, Z6).
- `hpfem.dataports` (issue #214, stage 1: planar stacks and the writer): the data ports of the
  fusion for BindOptiX in the `raytatouille-result` envelope.
  - `EmitterResponseTable` and `FieldMap` with the import checks of `bindoptix.ports`.
  - `planar_emitter_response`: the emitter response tensors A_tot / A_rad / A_det of a planar
    isotropic stack (Sommerfeld / Fresnel, semi-analytic), with the complex far field of the
    unit dipoles in both half-spaces, detector regions with optional Jones matrices, and
    provenance (content hash, convergence).
  - Tests: no layer (A = I), the perfect-mirror closed form, energy conservation and the
    Chance–Prock–Silbey upward power for water on glass, quenching and the plasmon-coupled
    emission angle of a gold film, the envelope round trip.
- `hpfem.dataports` stage 2 (issue #214, field maps, port F as agreed in BindOptiX #23): one
  map per incident plane wave with `irradiance_w_m2`, `k_hat`, `polarisation`, `medium` / `media`
  (keys of their own, BindOptiX #24) and the absorbed power density `q_w_m3`.
  - `planar_field_map`: the exact stack field, incidence from the solution or through the
    substrate (Kretschmann).
  - `grating_field_map`: the map of a `grating.solve` result in the sensor frame, with the Bloch
    and longitudinal phases.
  - Tests: the normal-incidence closed forms, the Kretschmann surface field against the Airy
    recursion and its plasmon peak (DP1), ∫q against the absorptance of a layer and of a
    grating ridge (DP2), periodicity, the envelope keys.
- `hpfem.dataports` stage 3a (issue #214, structured surfaces): `axisymmetric_emitter_response`,
  the emitter response table of emitters on the axis of a body of revolution in a planar stack
  (holes, cavities, pillars) by the axisymmetric FEM.
  - A_tot from the Poynting flux around the Gaussian dipole (orders m = 0 and ±1).
  - A_rad and A_det from the layered far field by reciprocity.
  - `meridian_mesh` for structured meridian meshes.
  - `axisymmetric_field_map`: port F of the same structures for one incident plane wave, summing
    the azimuthal orders. It uses the new point evaluation `axisymmetric_fields_at` (C++ and
    Python) and the regular axis limit.
  - Tests: a flat absorbing film against the planar table (1e-2 at p = 3, 1.4e-4 on the finer
    mesh for water on glass), a hole in the film, refusals. The field map without a body equals
    the exact stack field (1e-8 normal, 5e-7 oblique), and the map of a hole is
    rotation-covariant (1e-9).
- Emitters off the axis of a body of revolution (issue #214): `axisymmetric_emitter_response(...,
  radii=[ρ0, …])` sums the Gaussian dipole over all azimuthal orders.
  - New in the library: `axisymmetric_offaxis_gaussian_dipole` (the order-m source in closed
    form) and `bessel_i_scaled` (e^{−x}I_n(x) by Miller's recurrence, C++ and Python).
  - The full tensor: A_xz from the cross power, A_xy = A_yz = 0 by the mirror symmetry.
  - Orders m ≥ 0 only (the orders ±m are mirror images), one factorisation per order for all
    positions and orientations, adaptive stop at `order_tolerance`.
  - Tests:
    - C++: the axis limit, the sum of the orders against the 3D Gaussian (1e-12), parity, the
      scaled Bessel values against scipy (1e-12).
    - Python: `radii=[0]` against the on-axis table (4e-15), a flat film off the axis against
      the planar table, A_xz ≠ 0 near the edge of a hole.
- Kept factorisation of the axisymmetric solver (issue #214): `AxisymmetricScatteringSetup::
  keep_factorisation`, `AxisymmetricScattering::load(cells)` (the load on a cell list, e.g. the
  support of a Gaussian dipole; `assemble_axisymmetric` takes the list), `solution_from` and
  `mirrored` (the order −m on the factorisation of +m, A₋ₘ = D Aₘ D).
  - `axisymmetric_emitter_response` factorises the orders 0 and 1 once for all heights: 12
    heights at p = 4 in 15 s instead of about 2 min.
  - `axisymmetric_field_map` factorises once per |m| for s, p and ±m: about half the time.
  - Tests: other heights and the order −1 on one factorisation against direct solves (1e-10),
    the table of several heights against one call per height, the count of factorisations.
- `grating.operator` (issue #216, RTT-Fusion L4): the grating cell as an operator at one in-plane
  wavevector. One assembly and factorisation per (kx, β, ω) solves s and p from the cover and s
  and p from the substrate at the same (kx, β) (the loads in one batched solve of the kept
  factors) and returns the Jones / Mueller matrices of all four blocks (`OperatorResult`; the
  cover blocks equal `grating.jones`, which factorises twice). New in the library:
  `ConicalScattering::load()` and `solution_from()` (another excitation on a kept
  factorisation), `layered_conical_wave_from_substrate` (the stack wave incident from below).
  Tests: the cover blocks against `grating.jones` for 20 random angles (1e-8, the run-to-run
  rounding of the parallel assembly; 1e-10 with one thread), one
  factorisation, reciprocity, the substrate blocks against the mirrored cell.
- M17 S3 validation on a plasmonic film (`docs/theory/maxwell.md` "Stage B", server run, record
  `benchmarks/results/2026-11-07-validation-m17-silver-server.json`): a dipole in a dielectric 80 nm
  above silver by array scanning with the lossy surface-plasmon poles (844 poles, 18380 cell
  problems at p = 4, 65 h) against the layered Sommerfeld integral: Purcell factor to 3e-4, upward
  power to 1.3e-4, quenched power to 2e-3 relative. Closes M17 S3.
- `examples/ring_resonator_3d` (M12 stage B, driver): the add-drop SOI ring in 3D between four
  modal ports on a curved Gmsh mesh (`ring_mesh.py`, variable order near the cores), the
  resonance as the common pole of the through and drop amplitudes (`fit_pole`), the isolated
  ring from `AxisymmetricCavity` as reference, `--record` resumable for the long server runs;
  `--half` meshes and solves only the half above the mid-plane of the cores (magnetic wall,
  `pmc_tags` on the ports, a third fewer unknowns); CI cases in `test_examples.py`.
- Symmetry planes for 3D modal ports: `WaveguidePort::pmc_tags` (Python
  `WaveguidePort(..., pmc_tags=[...])`, `PortModes3D(..., pmc_tags=...)`) leaves the rim of the
  port cross-section natural (PMC) where it lies on the listed facets, so half a device with a
  magnetic mirror plane (natural in the volume) has matching port modes; convergence test of
  the half rectangular waveguide (TE10, `waveguide_port_3d`), `docs/theory/maxwell.md`.
- M16 S8 validation complete (`docs/validation.md`, server runs, issue #202): metasurface deflector
  (section L, TiO₂ ridge maximising the −1 transmission for s and p: both BO variants find the
  global maximum on every seed, Nelder–Mead and L-BFGS-B depend on the start); sections H and I
  rerun after the PML fix #156 (same conclusions; gradient-enhanced BO now faster to the noise
  level on all three seeds); section K repeated on the server (no multi-fidelity gain).
- Multi-fidelity validation study (M16 S8, `docs/validation.md` K): single-fidelity BO at p = 2
  and p = 3, BoTorch's multi-fidelity knowledge gradient and BO with DWR screening under the same
  budget of solve time on the Si grating; neither multi-fidelity strategy beats single-fidelity
  BO there (the DWR estimates cost more than they save, MF-KG stalls at p = 2). Driver modes
  `meta` (metasurface deflector cell) and `mf` in `benchmarks/opt_validation.py`.
- GUI (GUI-hpFEM, M16 S9b): study view for the job-runner tasks `optimize`, `reconstruct` and
  `uq`: job documents from templates or files, start / cancel / resume in the background, the
  history from the study store (with the reasons of failed evaluations), parameter traces, the
  Pareto front of two observables, the optimum, the fit with Laplace errors, correlations and
  the emcee posterior, the spread of the observables and the Sobol' bars.
- GUI (GUI-hpFEM, M19 S8): crystal materials in the material editor (uniaxial, biaxial, full
  tensor) and the Jones / Mueller matrices of every order (`grating.jones`).
- Crystal grating rotated with the crystal against 3D (M19 S3c): a lamellar crystal ridge in
  the conical solver against 3D cells with the lines along z and rotated by 90° together with
  crystal, wave and probe (5e-5 at p = 4).
- Form birefringence test (M19 S3c): a lamellar grating against the effective-medium plate,
  difference ~P/λ by the boundary layers of the evanescent orders, Richardson extrapolation
  ~(P/λ)².
- Guided-mode poles in `grating.dipole_emission` with crystals (M19 S7e-2b, not yet validated:
  a warning; `benchmarks/m19_crystal_guided_scan.py` against the deformed-path reference).
- Guided modes in the dipole reference above crystal stacks (M19 S7e-2a):
  `AnisotropicStack::reflection_at` takes complex in-plane wavevectors (causal continuation),
  `hpfem.planar.dipole_above_stack(depth=...)` passes the guided-mode poles of lossless stacks on
  a deformed path; checked against the Airy–Sommerfeld integral of a waveguide slab and the
  small-loss limit of a crystal slab.
- Radiation into crystal substrates (M19 S7e-1): `AnisotropicStack` (and `LayerStack` for the
  lookup of a layered background) take a lossless crystal incidence medium, whose modes
  `AnisotropicStack::mode_wave` and `anisotropic_conical_mode_wave` give; `emission_cone(side=
  "down")` and the channels of `dipole_emission` integrate the power into a uniaxial crystal
  substrate over the in-plane wavevector of its power-normalised modes. Benchmark
  `m19_crystal_substrate_balance.py`: up + down equal the total of the 2D-spectrum reference.
- Crystals in the axisymmetric solver (M19 S6, ADR-0015 §8): tensor materials are read as
  diagonal (r, φ, z) tensors (`axisymmetric_permittivity`): an optic axis along the symmetry
  axis, or radially / azimuthally anisotropic media; tilted axes are refused. The material and
  PML forms, the scattered-field contrast, the absorbed power and the cavity take them. New
  convergence test `axisymmetric_anisotropic`: uniaxial and radially anisotropic cavities against
  closed forms (Bessel modes of non-integer order).
- Emission by reciprocity above crystals (M19 S7d): `grating.emission_pattern`,
  `emission_cone` and the `channels` of `dipole_emission` take crystal cells and an
  `AnisotropicStack`; the substrate directions use the cell with mirrored tensors and the
  mirrored stack, and the directions no longer assume the z mirror with crystals. The pattern up
  and down equals the analytic stack field of the incident plane wave per polarisation. A
  crystal substrate has no down directions yet.
- Array scanning above crystals (M19 S7c): `grating.dipole_emission` takes an
  `AnisotropicStack` and crystal cells; without the isotropic symmetries the β integral runs
  over (−β_max, β_max) and kx over the full zone, every power-matrix entry counts, and the
  light lines of crystal half-spaces come from their Fresnel quartic (`array_scan_rule` takes
  3×3 tensors among the media). Channels by reciprocity and guided-mode poles are refused with
  crystals for now. Benchmark `m19_crystal_dipole_scan.py`: a dipole above a tilted crystal
  half-space against the 2D-spectrum reference to 5e-4.
- Emitters above crystal stacks, one sample (M19 S7b): `grating.emit` takes an
  `AnisotropicStack` (emitter in an isotropic, lossless medium), resolves the downward orders of
  a crystal substrate into mode channels (`EmissionOrder.channel_power`), supports
  `bottom="modal"` and warns when the dipole's Gaussian reaches across a stack interface;
  `hpfem.planar.array_sample_above_stack` is the exact cell sample of a flat stack (agreement
  6e-8 / 2e-5 inside / beyond the light cone).
- Reference for dipoles above crystal stacks (M19 S7a, ADR-0015 S7 amendment):
  `AnisotropicStack::reflection_at` (Python `reflection_at`, also `material`, `top`) gives the
  Jones reflection at any in-plane wavevector, evanescent included, and
  `hpfem.planar.dipole_above_stack` the Purcell factor of a point (or Gaussian) dipole above the
  stack from the 2D plane-wave spectrum of the Green's dyadic; checked against the Sommerfeld
  integrals of isotropic stacks and of a c-cut crystal half-space.
- Crystal stacks and Jones / Mueller matrices in `hpfem.grating` (M19 S5c, ADR-0015 §7):
  `solve` / `validate` take an `AnisotropicStack` (laboratory frame) as the stack, transmitted
  orders in a crystal substrate carry the mode `channels`, `bottom="modal"` uses the modal
  transparent boundary (a bottom PML over a backward transmitted order is refused), and
  `grating.jones` returns the power-normalised Jones and Mueller matrices of every propagating
  order from the solves for s and p (`grating.mueller`). Tests: a flat crystal stack against the
  stack's Jones matrix and channels, the reciprocity of the specular order of a tilted crystal
  ridge in the conical solver.
- Modal transparent boundary of the conical solver (M19 S5b, ADR-0015 §2):
  `ConicalScatteringSetup::modal_boundaries` (Python `ConicalModalBoundary`) truncates a
  periodic problem on a straight line in a homogeneous, possibly tilted-crystal medium with the
  Dirichlet-to-Neumann map of the half-space modes per Fourier order
  (`conical_modal_boundary_matrix`), where a PML amplifies backward waves. New convergence test
  `anisotropic_modal_boundary`: a crystal plate on a tilted substrate against the analytic stack,
  and a lossless grating with a backward transmitted order whose energy balance converges with
  the modal boundary and stalls with a PML.
- Mode-resolved diffraction orders in crystal half-spaces (M19 S5a, ADR-0015 §7):
  `half_space_modes` gives the upward or downward modes of a half-space (s / p, ordinary /
  extraordinary, biaxial; k_z, full E and flux) and `conical_mode_orders` decomposes the orders of
  a conical field on any line on the outgoing modes of the medium there, with per-channel
  amplitudes and efficiencies (Python `half_space_modes`, `conical_mode_orders`). Tests of the
  mirror symmetry and the reciprocity r_ps(φ) = −r_sp(φ + π) of the stack Jones matrix; the
  transmitted ordinary / extraordinary channels of the conical FEM field converge to the stack
  (`anisotropic_stack_background`).
- Crystal layer stacks as the background of the solvers (M19 S4b, ADR-0015 §5):
  `AnisotropicStack::plane_wave` (Python `AnisotropicStack.plane_wave`) gives the analytic field
  in every region (value, curl, the branch of a region) with layer-local amplitudes;
  `layer_stack()` the geometry as `LayerStack<3>`, which now accepts crystal layers and
  substrates for lookup (its scalar `plane_wave` refuses them); `Scattering<3>` and
  `ConicalScattering` form the scattered-field contrast as a tensor against a crystal
  background; `anisotropic_conical_wave` maps a laboratory-frame stack into the conical solver
  frame. Substrate modes are labelled (`SubstrateMode`: ordinary / extraordinary by the optic
  axis, biaxial eigenmodes, power-orthogonal where they coincide) with per-mode
  `channel_transmittance`. New convergence test `anisotropic_stack_background`: a crystal plate
  on a c-cut substrate half-space converges to the analytic full stack in the 3D and the conical
  solver. Crystal stacks in `hpfem.grating` follow with the mode-resolved orders (S5).
- Anisotropic layer stacks (M19 S4a, ADR-0015 §5): `physics::AnisotropicStack` (Python
  `hpfem.AnisotropicStack`, `StackResponse`) computes the Jones reflection matrix, the
  transmission into the substrate modes and R, T, A of planar stacks with crystal layers and a
  crystal substrate (laboratory frame, z the normal). The Berreman 4×4 system is never
  diagonalised: two ordered complex Schur forms per region give the upward and downward
  subspaces, layers are crossed with closed-form 2×2 triangular exponentials and the reflection
  matrices come from a stable S-matrix recursion, so degenerate regions, an optic axis along z
  and Voigt (exceptional) points of absorbing biaxial media are exact. Verified against
  `LayerStack`, an eigenvector-free transfer-matrix reference, closed forms at normal incidence,
  a Voigt point and the energy balance; `docs/theory/anisotropic-stack.md`. Not yet used as the
  background of the solvers (S4b).
- Crystals in the conical solver (M19 S3a, ADR-0015 §4): `assembly::ConicalForm` carries
  physical 3×3 tensors (`ConicalTensorField` now returns a matrix; sources have their own
  `ConicalSourceField`); diagonal tensors keep the specialised assembly, full tensors enter as
  c_Vᵀ(D̄μ⁻¹D)c_E and V̂ᵀ(D''εD')Ê (`conical_scaled_curl_tensor`, `conical_scaled_tensor`). The
  operator loses its symmetry for ε_xz, ε_yz ≠ 0 and satisfies A(β)ᵀ = S A(−β) S. Crystals in
  `ConicalScattering` and `ConicalResonance` with PML (ε_ij s_x s_y/(s_i s_j)) and the
  scattered-field source; `scalar_ez` refuses coupling crystals; the conical estimators apply full
  tensors; `diagnostics.validate_scattering` takes crystals in conical setups (scalar E_z check,
  PML condition). New convergence test `anisotropic_conical_vs_3d`: a crystal plate with the axis
  along (1, 1, 1) at conical incidence agrees with the 3D solver, the difference falling
  exponentially in p. `ConicalSweep` takes crystal groups (six mass parts, one per independent
  tensor entry); `hpfem.grating.solve` / `validate` take crystals in the structured parts, given
  in the laboratory frame of `hpfem.materials` (z the layer normal) and turned into the conical
  frame by swapping y and z (ADR-0015 S3 amendment; a `MaterialMap` with crystals is refused
  there); the automatic scalar E_z path steps aside for coupling crystals. The reciprocity paths
  (`emission_pattern`, the array scan) still refuse crystals.
  **Breaking (C++):** `ConicalTensorField` returns `ConicalTensor` (3×3) instead of a diagonal.
- Crystals in the 2D / 3D volume solvers (M19 S2, ADR-0015 §2): `Scattering`, `Resonance` and
  `BandStructure` take tensor materials by tag, as background and per cell
  (`physics::set_material_tensors`; 3D the full tensor, 2D the in-plane block via
  `materials::permittivity_tensor<Dim>`, which refuses tensors coupling the plane to z). The
  scattered-field source is the matrix product k0²(ε − ε_b I)E_inc; the PML stretches a full
  tensor as ε_ij s_x s_y s_z/(s_i s_j) (`PmlBox::permittivity(tensor, x)`) and keeps the
  operator complex-symmetric (LDLᵀ paths); Joule heating is ½ωε0 Eᴴ Im(ε) E
  (`materials::loss_density`) in the absorbed power, the absorption by tag and density and the
  `Thermal` source; the estimators take εE from the form. New `pml::backward_wave`: the
  geometric PML stability condition (Bécache, Fauqueux & Joly 2003) per crystal and stretched
  axis, logged as `pml-backward-wave` by `Scattering` and reported as `pml_backward_wave` by
  `diagnostics.validate_scattering`; it fails for tilted uniaxial crystals and, as the S2
  amendment of ADR-0015 records, for aligned biaxial crystals along the intermediate axis.
  `materials::max_real_index` (Python `Material.max_real_index`) for the resolution checks.
  Tests: the isotropic limit ε_r I through the tensor path (solution, estimate, absorbed power)
  to round-off, convergence test `anisotropic_slab` (uniaxial plate in 3D, Jones r_xx / r_yx
  against two Fabry–Pérot problems, exponential in p), crystal eigenwaves through the PML in
  `pml_reflection` (2D with ε_xy, 3D full tensor), symmetry detection, per-cell overrides.
- Anisotropic material model (M19 S1, ADR-0015): `materials::Material` takes a symmetric complex
  3×3 permittivity tensor (`Material::anisotropic`, gyrotropic tensors refused) next to the
  isotropic scalars, with `eps_tensor()` / `mu_inv_tensor()` for both kinds and
  `MaterialMap::is_isotropic()`. The scalar accessors `eps_scalar()` / `refractive_index()` throw
  the new `AnisotropicUnsupported` for a tensor, so no solver computes with a wrong scalar before
  it is migrated (S2 onwards). Python: `Material.anisotropic`, `eps_tensor`, `is_isotropic`,
  `hpfem.AnisotropicUnsupported`; `hpfem.materials.Anisotropic`, `Uniaxial(o, e, theta, phi)`,
  `axis_rotation`, `euler_rotation`, `is_anisotropic`; library entry `Al2O3` (sapphire, ordinary
  and extraordinary, Malitson & Dodge 1972); diagnostic `anisotropic_unsupported` from
  `grating.validate` / `solve` and `validate_scattering`; `docs/theory/materials.md`.
  **Breaking (C++):** `Material::eps_r` / `mu_r` are private; use `eps_scalar()` / `mu_scalar()`
  and `set_eps_scalar()` / `set_mu()` (`Material{eps, mu}` still compiles). The Python
  `Material.eps_r` / `mu_r` properties are unchanged for isotropic materials.
- ADR-0015 (accepted) and roadmap milestone M19: optically anisotropic materials in substrates,
  layers and structured parts (tensor `Material` with private scalar fields, anisotropic layer
  stack on the ordered Schur form of the 4×4 system with Jones / Mueller output, conical solver
  with full tensors and the loss of symmetry for an optic axis with a component along the lines);
  documentation only, nothing implemented yet.
- Hypercircle bound on adaptive and periodic meshes: `adaptivity::dual_solution` constrains the
  hanging DoFs of the dual space and takes the Bloch pairs of the primal problem (`periodic`,
  same phases), and returns the expanded coefficients. The guaranteed (Prager–Synge) bound of
  the coercive problem thus holds on every mesh of an hp-adaptive loop and with Bloch-periodic
  sides. New convergence test `hypercircle_adaptive`: hp-adaptivity on the hypercircle
  indicators at the L-shape corner, the bound holds in all 20 steps with effectivity 1.02–1.29,
  and the error falls exponentially in N^(1/3). Python: `dual_solution(..., periodic=pairs)`,
  `bloch_constraints` on an H1 `DofMap`. **Breaking (C++):** the new `periodic` parameter of
  `dual_solution` comes before `extra_order` and `backend`, and `essential_facets` now
  defaults to empty.
- `ConicalSweep` with complex Bloch phases (M17 S3, ADR-0013 §5): the cached reduction forms
  Q^H A P with the test space of the constraints, so the array-scanning samples off the real kx
  axis run on the sweep. `factorize(setup)` / `solve_loads(loads)` / `point` solve several
  loads on a point, and `conical_sweep_dipole_power_matrix` gives the dipole power matrix on a
  sweep. With a fixed stretch (ω, PML, PML materials) the PML cells are split affinely in β as
  well, from the second point on. `grating.dipole_emission` / `emission_cost` run the samples on
  one sweep per thread (`sweep=True`): 1.35–2.3 times faster per sample with SparseLU, the same
  result to rounding. `Constraints::test_coefficient` is public.
- Parallel samples in the single-dipole scan (M17 S3, ADR-0013 §5): `grating.dipole_emission(...,
  workers=n)` solves the cell problems in `n` threads, each with `num_threads() / n` OpenMP
  threads. The bindings release the GIL, so mesh and materials need not be pickled. The β
  pre-pass, the first pass over all β nodes and the second pass of the guided bumps run as one
  batch each. The result equals the serial scan to rounding; progress and cancellation stay in
  the calling thread. `emission_cost(workers=n)` reports `peak_bytes` (n factorisations at
  once) and divides the scan time by n; the job-runner task `emitter` takes `scan.workers`.
  `MPI_Init` of the MUMPS backend is now thread safe.
- Lossy surface-plasmon poles in the single-dipole scan (M17 S3, ADR-0013 §4a): `guided="auto"`
  is on for a cell with a metal. Poles off the kx axis by their loss get a bump turned away from
  them; weak fits along the branch cuts are discarded. The β pre-pass returns a lossy pinch
  complex, and the β rule grades its panels towards it (plain Gauss–Legendre on the graded
  panels: 9e-6 on the Lorentzian peak of the unit test, 3.5e-4 with the light-line map). On the
  analytic spectrum of a dipole 80 nm above silver the scan logic matched the Sommerfeld
  integral to 1.4e-4 (before: up to 2.8 %). The FEM validation on a silver film is open.
- A dipole above a perfect mirror in the single-dipole scan (M17 S3): benchmark cases at 150,
  300 and 600 nm against the image dipole. F_P is right to 1.4e-4 for x and z and to 6e-4 for
  y, and all the power goes up, to 3e-5. The cell problems end on a PEC wall; the channels see
  the mirror as a conductor (ε = −1e10) in the substrate of the stack. A slice test covers it.
- Guided modes in the single-dipole scan (M17 S3b, ADR-0013 §4a): `grating.dipole_emission`
  with `guided="auto"` (on when a material of the cell has a larger index than cover and
  substrate) finds the bound-mode poles of a lossless cell on the kx axis by an AAA fit on a
  denser detection pass and passes each on its causal side, the one where the guided power is
  positive. A β pre-pass adds the breaks where pole pairs meet. The result gains `guided` (per
  orientation) and `guided_modes` (per pole, from the residues). β now runs up to k0 times the
  largest index of the cell. A dipole above a Si₃N₄ slab on glass matches the layered Sommerfeld
  integral to 4e-4 (before: up to 2.4 % low). The guided power agrees with the non-radiated rest
  to 3e-4. The scan then costs about 4.5 times the samples; `emission_cost` counts the pre-pass
  and the detection and estimates the second passes.
- Job-runner task `emitter` (schema 2, M17 S4, written by the helper agent `opt-jobs`): a single
  Gaussian dipole over a wavelength sweep in stage A (Bloch array), B (array scanning: Purcell
  factor, fractions up / down / non-radiated, extraction into numerical apertures) or C (dP/dΩ
  on a θ-φ grid), with the cost estimate (solves, memory, calibrated time) before the run and
  `dry_run`; `grating.emission_cost`, `grating.emission_cone` and orientation keys for
  `emission_pattern`; example `examples/grating_emitter` (quantum dot above a glass grating
  against flat glass).
- M18 3D cross-checks and full spectra (`docs/validation.md` J, written by the helper agent
  `opt-jobs`): the axisymmetric solver on a layer stack agrees with `Scattering3D` on the same
  stack to 0.03 % in absorption, 0.15 % in scattering and its up / down / lateral channels and
  0.6 % in the near field of a 5 nm gap (gold sphere on SiO2 / Si3N4 / glass), and to 0.2–2.5 %
  in the transmission and absorption change of a nanohole in a gold film; full spectra of
  `examples/particle_on_substrate` recorded; CI regression against the stored record.
- A single dipole in a periodic structure by array scanning (M17 S3, ADR-0013 §3 and §3a):
  `hpfem.grating.dipole_emission` gives the Purcell factor of the three orientations (and of a
  given moment) and the power radiated into the cover and a lossless substrate, the rest being
  absorbed or guided. The kx integral runs on a complex contour around the light-line
  crossings, where a PML cannot absorb the grazing orders of the cell problem; the β integral
  stays on the real axis. The radiated channels come from the reciprocity pattern, integrated
  over the half-spaces. `array_scan_rule`, `dipole_bulk_power` and `DipoleEmission` are public.
  A dipole 400 nm above glass matches the Sommerfeld integral to 8e-5 (period 1 µm) and 1e-3
  (0.8 µm); the long runs are in `benchmarks/m17_dipole_scan.py`.
- Complex Bloch wave vectors in the constraints (ADR-0013 §3a): `fespace::Constraints::set_test`
  takes a test space of the same structure, and the reduction becomes Qᴴ A P. `ConicalScattering`
  builds it with the phases 1/conj(λ) for a phase off the unit circle, so that the cell problem
  is analytic in a complex kx. Nothing changes for real wave vectors. Also new:
  `conical_dipole_responses` (the dipole of several moments on a kept factorisation) and
  `conical_dipole_power_matrix`.
- Validation of the optimisation stack (M16 S8, `benchmarks/opt_validation.py`,
  `docs/validation.md` H and I): gradient-enhanced Bayesian optimisation reaches the noise
  level of a three-parameter grating reconstruction in 16–31 evaluations and ends 2–4× lower
  than without gradients, while Nelder–Mead, differential evolution and random-start L-BFGS-B
  miss it within 40; the conical DWR estimate predicts the order error with the right sign
  (effectivity 0.7–1.0), and choosing p by |η| ≤ 0.1 σ keeps the reconstruction bias at 0.1
  standard deviations, while adding η² to the noise leaves the p = 2 bias (0.6 std) in place.
- Drivers of the M18 3D cross-checks (written by the helper agent `opt-jobs`):
  `benchmarks/m18_validation_3d.py` (`mesh` / `estimate` / `run`; a sphere on a two-layer stack and
  a nanohole in a gold film against the axisymmetric solver, on symmetry-reduced 3D domains with
  gmsh meshes from `benchmarks/m18_meshes_3d.py`; resumable JSON records). The runs are pending.
- Example `examples/particle_on_substrate` (M18 S4, written by the helper agent `opt-jobs`): bodies
  of revolution on layer stacks — a gold sphere on glass in dark field (absorption, scattering up /
  down / along the interface, collection by an NA 0.5 objective), a nanoparticle on a gold mirror
  (gap mode far to the red of the free sphere) and a nanohole in a gold film (T / T_geom,
  absorption change), each with the power balance of the total field; quick configuration as
  regression test.
- Far field of bodies of revolution on layer stacks (M18 S3, ADR-0014 §4, written by the helper
  agent `opt-jobs`): `axisymmetric_layered_far_field` gives the pattern of every order in the cover
  and in a lossless substrate by reciprocity with the stack's plane waves (no layered Green's
  function), `AxisymmetricFarField.power_between` the power collected by an objective of numerical
  aperture NA; checked against the near-to-far transform in the homogeneous limit (3e-12) and
  against a dipole above glass, also beyond the critical angle, in amplitude (8e-4) and power
  (2e-3).
- Cross-section channels for bodies of revolution on layer stacks (M18 S2, ADR-0014 §4, written by
  the helper agent `opt-jobs`): `axisymmetric_absorbed_power` and
  `AxisymmetricScattering.absorbed_power` / `incident_absorbed_power` / `scatterer_cells`
  (absorption of the body, absorption change around holes), `axisymmetric_flux_channels`
  (scattered power up / down / along the layers), `axisymmetric_disc_flux` (aperture transmission
  with the stack's own part) and the flux of the total field; a small sphere above glass
  reproduces the image-dipole absorption to 2e-3.
- Layered background for the axisymmetric solver (M18 S1, ADR-0014, written by the helper agent
  `opt-jobs`): `AxisymmetricScatteringSetup.background` takes a `LayerStack3D` normal to the axis
  and forms the scattered-field source against the stack at each cell, so particles, holes and
  grooves in substrates and films are bounded scatterers; `layered_axisymmetric_wave` gives the
  order-m component of the stack's plane wave (value and curl, analytic per layer, from the top or
  from a lossless substrate including total internal reflection), verified against the azimuthal
  Fourier transform of the 3D stack field to 1e-12.
- ADR-0014 (M18 S0): layered background for the axisymmetric solver — the stack as background of
  `AxisymmetricScatteringSetup`, the analytic order-m expansion of the stack field, substrate-side
  incidence by the reversed stack, the axisymmetric absorbed power and the cross-section channels.
- Emission pattern by reciprocity (M17 S2, Stage C, ADR-0013 §6, written by the helper agent
  `opt-jobs`): `hpfem.grating.emission_pattern` gives the far-field power per unit solid angle of
  a single Gaussian dipole in given directions and polarisations, into the cover and (on the
  problem mirrored at y = 0) into a lossless substrate, from one `grating.solve` per direction
  with the plane wave incident from it: dP/dΩ = n k0² Z0 |p·⟨E⟩|²/(32π²), the field averaged
  over the dipole's Gaussian; `EmissionPattern` with `dP_dOmega` (optionally / `P_bulk`),
  `total`, `P_bulk`. Verified against the closed-form dipole pattern and P_bulk in a homogeneous
  cell (1e-6), the plane-wave Fresnel far field of a dipole above glass (1e-6) and the m = 0
  order of `grating.emit` on a glass ridge (2e-5).
- Milestone M18 (layered background for the axisymmetric solver: particles on substrates,
  nanoparticle-on-mirror, holes and grooves in films) in the roadmap, with the reviewed
  specification `docs/axisymmetric-layered-features.md` (S0–S4).
- Job schema version 2 (M16 S9, ADR-0012 §7, written by the helper agent `opt-jobs`): `hpfem.run`
  reads versions 1 and 2; version-1 documents run unchanged. The study tasks `"optimize"`
  (`minimize` / `bayesian_optimize`), `"reconstruct"` (`fit` with the Laplace uncertainties,
  measured or synthetic data, optional emcee posterior) and `"uq"` (linear propagation or global
  surrogate with Monte Carlo and Sobol' indices) evaluate the efficiencies of the cell under
  `"configurations"` as functions of `"parameters"` (trapezoid CD / height / side-wall angle,
  shape fields, permittivities; job units) through a `GratingEvaluator` on the morphed reference
  mesh, with the study store `<name>.study.jsonl` next to `results.json` (a rerun replays it),
  `evaluation` / `remesh` / `cancelled` events and cancellation.
- Milestone M17 (dipole emitters in periodic structures: Purcell factor, emission into orders
  and guided modes by array scanning over kx and β) in the roadmap, with the reviewed
  specification `docs/dipole-emitters-features.md` (S0–S4).
- ADR-0013 (M17 S0): dipole emitters in periodic structures — the M11 Gaussian dipole by array
  scanning of the conical cell problem over kx and β (z-smearing as a factor per β sample),
  the delivered power of a sample as the volume integral of J*·E, guided-mode poles subtracted
  with β_g(kx) from the bands, cost model.
- Phased dipole arrays in periodic structures (M17 S1): `physics::conical_gaussian_dipole` (the
  cell source of the M11 Gaussian dipole with the z-smearing as exp(-σ²β²/2)),
  `physics::conical_source_power` (-½ Re ∫ conj(J)·E) and `hpfem.grating.emit` (one cell
  problem: delivered power, radiated power per Floquet order up and down, PML-boundary fluxes,
  absorption by tag, guided remainder); checked against the closed form of a phased dipole
  array in a homogeneous cell and by the energy balance on a lossy ridge. The measurement lines
  keep 6σ from the dipole; the guided remainder uses the order powers, and `pml_leak` reports
  the power a too-near PML exchanges through barely evanescent orders (with a warning).
- Milestone M16 (optimisation, calibration and uncertainty quantification) in the roadmap,
  with the specification `docs/optimisation-uq-features.md` (S0–S9).
- ADR-0012 (M16 S0): scope of `hpfem.opt` (NumPy/SciPy required; BoTorch, emcee, SALib as
  optional extras), the real-valued evaluator contract, morphing of a reference mesh with a
  quality guard, adjoint and direct sensitivities on a kept factorisation with
  `LinearSolver::solve_transposed` (amends ADR-0007), the JSON-lines study store and job
  schema version 2.
- `LinearSolver::solve_transposed` / `solve_transposed_many` (M16 S1, ADR-0012): Aᵀx = b on
  the factorisation of A for the adjoint sensitivities; LDLᵀ paths solve with A, SparseLU and
  MUMPS transpose their factors, cuDSS factorises Aᵀ on demand; Python bindings.
- Kept factorisation (M16 S1, ADR-0012): `keep_factorisation` in `ScatteringSetup` /
  `ConicalScatteringSetup` and `hpfem.grating.solve` keeps the factorised system in the
  solution (`physics::KeptFactorisation`): tangent solves A s = r and adjoint solves Aᵀz = q
  on full-size vectors, the adjoint the exact transpose of the solve (condensation, ports,
  Bloch / hanging-node constraints, scalar E_z path); `adjoint_solution` /
  `conical_adjoint_solution` overloads with the solution, used by the shape derivatives and
  `grating.sensitivity`; `StaticCondensation::condense_load_transposed` /
  `recover_transposed`.
- Direct mode of the sensitivities (M16 S1, ADR-0012): residual derivatives at fixed
  coefficients for materials (`material_residual_derivative`, conical) and shapes
  (`shape_residual_derivative`, conical: one directional difference per moving cell) and the
  functional term (`functional_shape_derivative`, conical), so that de/dp = A⁻¹r on the kept
  factorisation; `hpfem.grating.jacobian(result, parameters, observables, mode)` with the
  automatic choice between direct and adjoint mode.
- `hpfem.opt` (M16 S1, ADR-0012 §3): `MaterialParameter`, `GeometryParameter` (`field`,
  `trapezoid_parameters`: CD, height, side-wall angle), `shape_velocity` (exact boundary
  motion of a shape, fixed interfaces, harmonic extension), `Morph` (reference mesh moved to
  new parameter values, `cell_quality` guard with `MeshQualityError`).
- Frequency and angle derivatives (M16 S1, `physics/parameter_sensitivity.hpp`):
  `conical_parameter_tangent` (de/dθ for a parameter of the whole setup from the problems at
  θ ± h: residual derivative along the transported coefficients plus the derivative of the
  Bloch constraints (∂P)ᴴρ₀, one solve on the kept factorisation), `conical_residual`,
  `conical_transported_solution`, `KeptFactorisation::solve_many(loads, system_loads)`,
  `ConicalScattering::system_dofs` / `system_constraints`; `hpfem.grating.jacobian` columns
  `"theta"`, `"phi"`, `"omega"`, `"wavelength"` (with the explicit dependence of the order
  post-processing and dispersive materials), `GratingResult.inputs`.
- Study framework in `hpfem.opt` (M16 S2, ADR-0012 §2, §5, §7): `DesignSpace` with
  `Continuous` (optionally logarithmic), `Integer` and `Categorical` parameters (the S1
  parameters count as continuous), `LinearConstraint` / `NonlinearConstraint`, unit-cube
  encoding and Latin-hypercube / Sobol' sampling; the evaluator contract (`Evaluation`,
  `Evaluator`, `FunctionEvaluator`, complex observables split into Re / Im); `Study` with
  sequential evaluation, a cache keyed by the scaled parameters, the fidelity and the hash of
  the evaluator settings, the append-only JSON-lines store (`*.study.jsonl`: header,
  evaluation, proposal, state, remesh and note lines), resume without re-evaluation,
  recorded failures, progress events and cancellation (`hpfem.Cancelled`), history and best
  point.
- Optimisers and least-squares reconstruction (`hpfem.opt`, M16 S3): `minimize` runs
  L-BFGS-B (with the gradient from the evaluator's Jacobian), Nelder–Mead and seeded
  differential evolution on a `Study` (points cached, stored and replayed; cancel and resume
  from `state` checkpoints; failed points get a failure value; a remesh restarts L-BFGS-B);
  `fit` is our own Levenberg–Marquardt / Gauss–Newton on `W^{1/2}(y − y_meas)` with bounds by
  active set and projection; `laplace` gives the Laplace covariance `(JᵀWJ)⁻¹` (scaled by
  χ²_red when σ is unknown), standard errors, correlations and an `IdentifiabilityWarning`
  for rank-deficient or ill-conditioned problems, all in SI. Validated on NIST StRD MGH17
  from both starts: parameters and certified standard deviations to 1e-6.
- Scatterometry evaluator (`hpfem.opt.GratingEvaluator`, `Configuration`, M16 S3): the
  efficiencies of a grating under several measurement configurations as an evaluator of the
  `Morph` geometry parameters and `MaterialParameter`s, with the Jacobian along the morph
  velocities on the kept factorisation; PML boxes and measurement lines fixed on the
  reference mesh, a frequency-dependent stack, optional remeshing, the order as fidelity.
- `examples/grating_reconstruction` (M16 S3 showcase): CD, height and side-wall angle of a
  silicon line grating reconstructed from synthetic spectroscopic R0 data (s and p, 65°,
  400–700 nm, noise 0.002; data one order higher on a mesh at the true geometry) by
  Levenberg–Marquardt with Laplace uncertainties; README and regression test.

- Resonance derivatives (M16 S4, `physics/eigen_sensitivity.hpp`): dω/dp, dQ/dp and
  dλ/dp of quasi-normal modes from the left eigenvector — the mode itself for `Resonance`
  (complex symmetric pencil, also with hanging nodes), transposed inverse iteration on the
  Bloch-reduced pencil of `ConicalResonance` — for the permittivity of a tag, a mesh velocity,
  β and the Bloch wavenumber (the complex dispersion of leaky modes); the dispersive
  denominator `2ω/c0² − ∂λ̂/∂ω` (`resonance_derivative_from`). `ConicalResonance::constraints`
  / `reduced_pencil`. Python: the bindings, `hpfem.grating.resonance_sensitivity` and
  `hpfem.grating.refine_resonance` (Newton to the self-consistent resonance of dispersive
  models at the complex ω); `DrudeLorentz` and `Constant` accept a complex ω (analytic
  continuation). Verified against re-solved modes to six digits and against the exact
  Fabry–Pérot resonance of a (dispersive) slab.
- Band derivatives (M16 S4, written by the helper agent `bands`): `physics::band_permittivity_derivative`,
  `band_permeability_derivative`, `band_shape_derivative` (mesh velocity, V = 0 on the
  periodic faces) and `band_wave_vector_derivative` / `group_velocity` give dk0/dp and dω/dp
  of every band of a `BandStructure` without another eigensolve (Hellmann–Feynman on the
  Hermitian Bloch pencil; the wave-vector derivative differentiates the Bloch prolongation).
  Degenerate bands are resolved as clusters (one-sided branch slopes, `multiplicity`).
  `BandStructureSetup::keep_modes` keeps the M-normalised modes in `Bands::modes`. Python:
  `hpfem.band_*_derivative`, `hpfem.group_velocity`, `BandDerivative`. Verified against
  re-solved bands to 1e-8 and against c0(k+G)/(n|k+G|) in a uniform medium.

- Bayesian optimisation in `hpfem.opt` (M16 S5, written by the helper agent `bo`): own light
  Gaussian process `GaussianProcess` / `MultiOutputGP` (Matérn 5/2, 3/2 and squared-exponential
  ARD kernels, GLS constant mean, learned or fixed noise, hyperparameters by the log marginal
  likelihood with analytic gradients, derivative observations for a gradient-enhanced
  surrogate) and `bayesian_optimize` driving a `Study` (log expected improvement or lower
  confidence bound, known design-space constraints and `OutcomeConstraint`s by the probability
  of feasibility, `use_gradients=True` from the evaluator's Jacobian, failure policy, remesh
  counting, checkpoints with an exact resume after a cancellation; the DWR estimate is not used
  as noise, ADR-0012 §6); `pareto_front` / `non_dominated`; experimental BoTorch drivers
  (optional extra `opt-bo`, not run yet) `pareto_optimize` (qLogNEHVI) and
  `multi_fidelity_optimize`. Branin to 1e-3 within 40 evaluations; gradient-enhanced BO reaches
  Hartmann-3 to 1e-3 in 8–13 evaluations where plain BO needs 20 or more.
- Posterior beyond the Laplace approximation in `hpfem.opt` (M16 S6): `sample` (MCMC with emcee,
  optional extra `opt-mcmc`, also in `dev`) on the posterior of a `fit` with the χ²_red noise
  scaling of `laplace`, uniform prior on the bounds and optional Gaussian priors;
  `build_surrogate` (gradient-enhanced `MultiOutputGP` per observable from Latin-hypercube
  evaluations with the Jacobian around the optimum, its variance in the likelihood, a
  validation error in noise standard deviations); `PosteriorResult` with `compare()` against
  Laplace. Linear-Gaussian, skewed (against a grid posterior) and surrogate-vs-direct tests;
  `examples/grating_reconstruction/run.py --posterior`.
- Uncertainty propagation and sensitivity analysis in `hpfem.opt` (M16 S7): `Normal` /
  `Uniform` inputs, `linear_propagation` (delta method with the Jacobian, variance shares),
  `build_global_surrogate` (gradient-enhanced GP per observable over the input box with active
  learning), `monte_carlo` and `sobol_indices` (Saltelli first-order, Jansen total, bootstrap
  intervals) on the surrogate or any function; verified on the Ishigami function (analytic
  indices) and closed-form linear models. `examples/fabrication_tolerance`: CD / height /
  side-wall angle tolerances of a silicon grating propagated to its reflectance spectrum.

### Changed
- The library builds on macOS with Apple Clang / libc++ (ADR-0001 amendment): the Bessel
  functions go through `hpfem::cyl_bessel_j`, `cyl_neumann`, `sph_bessel`, `sph_neumann`
  (`core/special_functions.hpp`), which use the C++17 standard functions where they exist and
  the header-only Boost.Math 1.86 (standalone, fetched only then) under libc++; missing
  `<numbers>` includes added. fmt 11.0.2 → 11.1.4 and spdlog v1.15.0 → v1.15.1, because fmt
  11.0's `FMT_STRING` does not compile with recent Clang (consteval error in `os.cc`).
- CI actions updated: `actions/checkout` v7, `actions/setup-python` v7, `actions/upload-artifact`
  v7 / `actions/download-artifact` v8 (together), `softprops/action-gh-release` v3;
  `pymdown-extensions >= 12.3` for the docs (Dependabot #179–#184).

### Fixed
- Dirichlet conditions on 3D meshes with hanging nodes: a coarse edge can lie in a boundary
  surface that its own cells touch only along that edge, its half edges on the surface being
  slaves of its DoFs. `dirichlet_values`, `tangential_dirichlet_values` and
  `homogeneous_dirichlet` left its DoFs free (they collected the entities of the surface facets
  only), so the condition leaked along the half edges; they now include such hanging parent
  edges (`EntitySet::of_boundary_facets`). Found by the elasticity estimator: a symmetry plane
  next to a refined corner gave 16 % error in a uniaxial bar at p = 2. It stayed hidden whenever
  the neighbouring surface through that edge carried the same condition (a fully clamped body,
  PEC on all walls).
- `grating.dipole_emission` with crystals and guided modes (M19 S7e-2b): the β pre-pass that
  splits the β rule at the pinch points of the guided poles now also runs for crystals without a
  coupling along the lines (ε_xz = ε_yz = 0 in the solver frame; the poles are then even in kx by
  the z mirror and reciprocity), and a lossy pinch is graded on both sides of the full β range.
  Without it the β rule integrated across the square-root points: the server runs of issue #205
  stayed at 2e-3 to 6e-3 and were not monotone in 6 / 8 / 10 β nodes. A crystal coupling the
  lines direction keeps the old rule, with a warning.
- `hpfem.opt.multi_fidelity_optimize` with BoTorch >= 0.15: `project_to_target_fidelity` needs
  the input dimension `d`, which is passed when the installed version takes it (the BoTorch
  tests had not run, CI has no BoTorch).
- `hpfem.opt.sobol_indices`: the first-order estimator works on the centred output. Its variance
  grew with mean²/variance, so an efficiency of 0.83 ± 0.008 had bootstrap half-widths of up to 7
  (the indices themselves were right); the Ishigami function shifted by 100 now gives the same
  indices and half-widths below 0.1 (0.65–0.91 before).
- `ConicalScattering` with `scalar_ez` now also refuses a background stack whose crystal couples
  E_z to the in-plane field (only the cells' own materials were checked).
- The adjoint solves of the conical solver (`conical_adjoint_solution` without a kept
  factorisation, `conical_dwr_estimate`) used A instead of Aᵀ, which is correct only for
  symmetric systems; they now assemble the transpose (no change for isotropic media).
- `conical_resonance_adjoint` took the left eigenvector equal to the mode whenever there were no
  constraints; it now checks the pencil's symmetry and otherwise computes the left vector by
  transposed inverse iteration (no change for isotropic media).
- The PML of `grating` was designed with the smaller of the cover and substrate indices, even
  with `bottom="pec"`, where there is no bottom PML, and even for a metal substrate with
  Re n ≈ 0. Now the substrate counts only with a bottom PML and when waves propagate in it
  (Re n > Im n). With a conductor as the substrate, the top PML was useless and a dipole's cell
  problems were wrong by 60 %. The silver grating with a PEC bottom changes by 1e-5.
- The radiated channels of `grating.dipole_emission`, `emission_pattern` and `emission_cone`
  average the plane-wave field over the dipole's Gaussian by a quadrature of the cells
  (`conical_gaussian_average`, with sub-triangles for cells wider than σ/2) instead of a
  Gauss–Hermite rule. The rule missed the jump of the normal field where a material interface
  cuts the Gaussian: 9 % of the radiated power of a y dipole 1.7σ above a glass ridge, the main
  part of the 1.7–3.5 % remainder found on `examples/grating_emitter`. On diffracting structures
  the angle rule defaults to 16 × 32 points (the Rayleigh anomalies leave 2 % at 8 × 16), and
  the β rule of `array_scan_rule` breaks at the Wood anomalies q = jπ/P (`pinch_breaks`), where
  F_P otherwise oscillated by 1 %. On the grating the channels now close to ≤ 3e-3.
- `grating.emission_pattern` completes the material map cell by cell (stack material at the
  centroid for tags without a material) before mirroring the problem for the substrate side,
  where the background of a dict map would otherwise be the wrong medium.
- The PML of `hpfem.grating` (`solve`, `validate`, `resonances`, and on the M17 branches `emit`
  and `emission_pattern`) was designed for a normal-incidence profile at every angle: the largest
  propagating-order angle went into `PmlProfile.for_angle` in radians, but the binding takes
  degrees (since M15 F2). The profile now covers that angle (capped at 80°). Grazing orders
  close to a Rayleigh anomaly had leaked back from the PML. For the dipole array scanning of
  M17 this meant 11 % error on one β slice; with the fix it is 0.6 %. The test
  `test_pml_profile_is_designed_for_the_largest_angle` guards it.
- Shape derivatives of grating efficiencies along a mesh velocity that deforms the cells at a
  measurement line lying on mesh facets (the default midway line of structured cells): the
  order amplitude sampled on facets is not differentiable there (the normal Nédélec
  component jumps across facets), the Jacobian of a p-polarised line grating was off by a
  factor of ten for the height and by 1e-3 for the side-wall angle. `shape_velocity` / `Morph`
  take `band=(y_low, y_high)` to keep the lines and the PML out of the deformation;
  `grating.jacobian` and `grating.shape_sensitivity` refuse such velocities
  (`grating.deformed_line_cells`). The S1 morph test now uses the band and checks the
  derivatives to 1e-6 instead of 1e-3 (the "flaky" failure under load was this).
- `hpfem.opt.Morph` was linear in the parameters (`x_ref + Σ (p − p_ref) V_p`, ADR-0012 §3):
  exact for each parameter alone but not jointly (the wall of a trapezoid moves with
  `h cot α`), which biased the side-wall angle of the reconstruction showcase by 2.5 standard
  errors for every noise realisation. The boundary nodes now go to their place on the exact
  changed shape and the rest follows by the same harmonic extension; `velocity_at(values,
  name)` is the velocity at the evaluated point (used by `GratingEvaluator`); ADR-0012 §3
  amended. An unbounded side-wall angle gets the typical magnitude 1 rad (the period made its
  difference step 4e-13 rad, lost in the round-off of the node coordinates).

## [0.4.0] — 2026-10-08
Fourth release: the GUI support milestone M15 complete, the sensitivities of M12, and the
distribution. Highlights: hp-adaptivity for the conical solver with the residual and the
goal-oriented (dual-weighted residual) estimators, Bloch-periodic coupling of non-matching
meshes (`assembly::bloch_constraints`: the coarse trace truncated to the common order,
the fine side interpolated), and the Ag
grating of the acceptance test at 5·10⁻⁴ (F1, F16); the one-call grating API
`hpfem.grating.solve` with PML design, snapping, diagnostics, flux balance, dispersive
materials and the scalar E_z path, the unit-cell mesher on Gmsh, the job runner with a JSON
schema and JSON-lines events, progress callbacks, cancellation, timing and a memory estimate
(F2, F5–F7, F9, F13); the conical post-processing (orders on any line, cross-sections, far
field) and the conical resonances with the periodic-cell eigen front end (F10, F11, F14);
the field sampling, exact absorption, H field / Poynting vector and the sweep acceleration
of the gpu agent (F3, F4, F8, F12); material and shape sensitivities by the adjoint solve
(ADR-0011, verified against finite differences); the 3D directional coupler with modal
ports against coupled-mode theory on the cuDSS backend; the gold-dimer benchmark under the
documented Johnson & Christy assumption; and the wheels workflow (manylinux and Windows
wheels for the python.org CPython, `pip install hpfem[gui]`, `hpfem-gui`). CI runs in about
30 minutes with OpenBLAS for MUMPS and `-O1` under ASan.
### Changed
- The Gauss-law terms of the three residual estimators (`residual_estimate`,
  `axisymmetric_residual_estimate`, `conical_residual_estimate`) are multiplied by the
  squared length scale ℓ² = 1/k² (`EstimatorOptions::length_scale`, 0 = 1/k from `k_squared`):
  the divergence residual carries one inverse length more than the curl–curl residual, so in
  SI units the unscaled terms dominated η by 1/(kh)² ≈ 1e15 (docs/validation.md E). Problems
  with k = 1 (the L-shape tests) are unchanged; η of SI-scale problems is now a usable error
  measure and the marking weighs the Maxwell and Gauss residuals alike.

### Added
- `examples/gold_dimer` (M10 benchmark of Hoffmann et al. 2009 under the documented
  Johnson & Christy assumption): the 80 nm gold dimer with a 1 nm gap on a Gmsh meridian mesh,
  the axisymmetric solver for the orders m = 0, ±1 of the plane wave perpendicular to the
  axis, |E|² at the gap centre converged to five digits in p (2.9724e5 against the published
  5.47624e5), the permittivity sensitivity by finite differences and an ε scan locating the
  reference at ε ≈ −10.3 + 0.8i; `docs/validation.md` section G, benchmark record,
  regression test (needs gmsh).
- `examples/directional_coupler_3d` (M12, stage A of the 3D ring resonator with the gpu
  agent): two SOI strip waveguides between four 3D modal ports on half faces, structured
  box mesh with tagged cores, the coupled-mode reference κ = (β_even − β_odd) / 2 from
  `PropagatingMode` on the two-core section, `run.py --length/--gap/--order/--cell/--backend`
  with a results JSON, README and a quick CPU regression test (50 k DoFs, 3 s, lossless to
  1e-5).
- Production runs of the 3D directional coupler on cuDSS and their validation (M12 stage A,
  `docs/validation.md` section F, `benchmarks/results/2026-10-08-VR-directional-coupler-3d.json`):
  p = 1–3 at 2 µm and p = 2 at 10, 20 and 30 µm against coupled-mode theory (P_cross to 1e-5 at
  p = 3, supermode phase errors 5e-4 rad; 1.3–2 M DoFs in the hybrid memory mode);
  `run.py --cell-z` / `Geometry.cell_z` for a separate axial cell size (the phase error of the
  coarse axial mesh grows as h_z^(2p)).
- `physics::s_parameters` with one factorisation per S-matrix:
  `ScatteringOperator::solve_port(port, mode)` (the port terms are part of the operator,
  `Scattering::add_port_terms` is public), 3.5× faster on the coupler; iterative refinement in
  the cuDSS solve (`CUDSS_CONFIG_IR_N_STEPS`, env `HPFEM_GPU_IR_STEPS`, GPU API v5 with
  `hpfem_gpu_refactorize`).
- Sweep acceleration (M15 F8): `LinearSolver::refactorize` reusing the symbolic analysis
  (SparseLU `analyzePattern`, MUMPS job 2, cuDSS refactorisation phase), `physics::ConicalSweep`
  (affine assembly per material tag on a cached union pattern, PML map and reduced scatter
  targets, parallel `assemble_conical` over cells, scatter-based `Constraints::reduce`),
  `hpfem.sweep.solve_sweep`; 2.1× over 50 frequency points (197 k DoFs, cuDSS).
- H field and Poynting vector of the conical solution (M15 F12): `curl_field`, `h_field`,
  `poynting`, `incident_curl` / `incident_h_field` of the conical plane wave and of the
  layered conical wave (`LayeredConicalWave::field_curl`), `ConicalScatteringSetup::incident_curl`.
- Exact absorbed power per tag and per cell (M15 F4, `physics/absorption.hpp`):
  `absorbed_power_by_tag` (`AbsorbedPower{total, by_tag, per_cell, of_tag()}`),
  `absorption_density` (`AbsorptionDensity<Dim>`) by volume quadrature; Python
  `solution.absorbed_power(by_tag=, per_cell=)`.
- Vectorised field sampling and triangulated export (M15 F3, `physics/field_sampling.hpp`):
  `sample_field` (`SamplingOptions{quantity, scattered, bloch_wrap, interface_side}` for E, H
  and the Poynting vector, points grouped per cell, allocation-free kernels) and
  `triangulate_field` (`TriangulatedField<Dim>`); Python `solution.sample(points)` /
  `solution.triangulate(subdivisions)` returning NumPy arrays.
- Shape derivatives by the discrete adjoint on the mesh (M12, ADR-0011,
  `physics/shape_sensitivity.hpp`): `shape_gradient` / `conical_shape_gradient` (dQ/dx of
  every geometry node by central differences of the element integrals, in parallel),
  `shape_derivative` / `conical_shape_derivative` (one adjoint solve, the gradient paired
  with a mesh velocity, plus the derivative of the functional along it), parameters as mesh
  velocity fields (`region_normal_velocity`, `move_nodes`, `num_geometry_nodes`),
  `assembly::element_conical` factored out of the conical assembler; Python bindings and
  `grating.shape_sensitivity(result, velocity, order)`; verified against finite differences
  of the solve on moved meshes (disc radius in-plane and conical on a second-order mesh, ball
  radius in 3D, ridge height of the glass grating).
- Material sensitivities by the adjoint solve (M12, `physics/sensitivity.hpp`):
  `adjoint_solution` / `material_sensitivity` for `Scattering<Dim>` and
  `conical_adjoint_solution` / `conical_material_sensitivity` for the conical solver, the
  holomorphic derivative dQ/dε_tag = k0² ∫_tag E·z of any linear goal (constraints and PEC
  handled as in the DWR estimator), verified against finite differences; Python bindings,
  `grating.sensitivity(result, tag, order, side)` for the derivatives of an efficiency with
  respect to Re ε and Im ε; `ConicalScattering.transverse_dofs` / `longitudinal_dofs`.
- Scalar E_z path of the conical solver (`ConicalScatteringSetup::scalar_ez`): at β = 0 with
  an E_z-only excitation only the H1 block is constrained, factorised and solved (about a
  third of the DoFs), the in-plane coefficients are zero and all post-processing applies;
  `hpfem.grating.solve(scalar="auto")` takes it for s at φ = 0 (`result.scalar`). Replaces
  the planned scalar `ScatteringEz` solver.
- Job files of the grating acceptance cases (`examples/lamellar_grating/jobs/`: Si TM 50°,
  Si conical 50° / 40°, Ag TE 50° = case R1) with the RCWA references in the README and a
  regression test; the Ag E_z case agrees to 3e-6 at uniform p = 4.
- Distribution (M15 F15): `.github/workflows/wheels.yml` builds the sdist, `manylinux_2_28`
  x86_64 wheels (cibuildwheel) and Windows `win_amd64` wheels for the python.org CPython with
  the MSYS2 UCRT64 GCC (SparseLU build, static GCC runtime) for CPython 3.10–3.13, attaches
  them to `v*` releases; `pip install "hpfem[gui]"` (Streamlit, Gmsh, Matplotlib, meshio,
  PyYAML) and the `hpfem-gui` entry point (`hpfem.gui`) that starts the Streamlit app with
  the interpreter that has hpfem.
- Conical resonances and the periodic-cell eigen front end (M15 F14):
  `physics::ConicalResonance` (`conical_resonance.hpp`: the pencil S(β) − k0² M with PEC,
  PML, Bloch constraints and the gradient kernel projected out, modes with complex ω, Q and
  block coefficients, `field` / `h_field` / `poynting`, `sample_field` / `triangulate_field`
  overloads), `conical_material_form`; Python `hpfem.ConicalResonance`,
  `grating.resonances` / `grating.bands` (`ResonanceResult`, `ResonantMode.field`), job-runner
  tasks `resonances` and `bands` (events `mode` / `point`, maps per mode); unit tests (PEC
  square waveguide at β ≠ 0, Bloch strip), convergence test `conical_resonance` (Fabry–Pérot
  slab between PMLs), docs (maxwell.md "Conical resonances", python.md).
- Progress, cancellation, timing and memory estimate (M15 F9): `core/progress.hpp`
  (`ProgressCallback`, `ProgressEvent`, `Timing`, `Cancelled`, `ProgressReporter`);
  `ScatteringSetup::progress` / `ConicalScatteringSetup::progress` called at every phase of
  `solve` (assembly, constraints, factorisation, solve, post, done), cancellation between the
  phases, `solution.timing` with the seconds per phase; `solvers::estimate_memory` (DoFs,
  nonzeros, factor entries and bytes from fitted fill-in laws, record
  `benchmarks/results/2026-10-08-fill-in.jsonl`), `LinearSolver::factor_entries()`;
  Python: `hpfem.ProgressEvent`, `hpfem.Cancelled`, `hpfem.estimate_memory`,
  `grating.solve(progress=, cancel=)`, `grating.estimate_memory`, job-runner events
  `estimate` and `progress`, cancellation inside a solve, `timing` per point.
- Conical post-processing (M15 F10 / F11, `physics/conical_postprocess.hpp`):
  `conical_diffraction_orders` on any `OrderLine`, `to_literature_frame` /
  `from_literature_frame`, `conical_curl_of`, the flux-based `conical_power_balance`
  (reflected field through a cover line, transmitted through a substrate line, volumetric
  absorption; `grating.solve` reports it as `result.flux_balance`), `conical_cross_sections`
  (σ_sca by flux, σ_abs volumetric, σ_ext) and `ConicalFarField` (far field of the 2.5D field
  with the transverse wavenumber k_t, 3D Stratton–Chu integrated along z; equals `FarField<2>`
  at β = 0 and the flux at β ≠ 0); Python bindings; convergence test `conical_cross_sections`
  (Mie cylinder E_z and in-plane to the series by flux and far field).
- Dispersive materials in the setup (M15 F13): `materials.DispersiveMap` (models, core
  materials, library names or numbers by tag; `at(omega)` freezes a `MaterialMap`,
  `apply(setup, omega)` sets frequency and materials in one call, `range` of the tabulated
  data), the out-of-range policy of `Tabulated` (`"error"` / `"clamp"` with a warning,
  `materials.with_policy`), and `materials.fit_drude_lorentz` (passive Drude + n Lorentz poles
  fitted to tabulated n, k by least squares in log parameters, with the maximal relative error).
- Job runner (M15 F5): `python -m hpfem.run job.json` runs a grating job from a JSON document
  (schema version 1: model, mesh (structured / gmsh / file), materials, stack, incidence, sweep,
  solver, maps) with JSON-lines events (start, mesh, diagnostics, point, map, cancelled, error,
  done), `results.json` and `maps_<i>_<j>.npz`, cooperative cancellation by SIGTERM / SIGINT or a
  cancel file; `hpfem.run.run_job` with callbacks, `hpfem.version_info()`, and
  `hpfem.meshing.structured_unit_cell` (a Gmsh-free structured mesher of a `UnitCell`).
- Structured diagnostics (M15 F7): `hpfem.diagnostics` with `Diagnostic(code, severity, text,
  hint)` and the checks of the GUI wish list (invalid curved cells, poor angles, untagged cells,
  tags without material, stack interfaces off the mesh lines, missing periodic partners and
  non-identical faces, under-resolved or thin PML, too few elements per wavelength for the
  order, tabulated materials outside their range, lossy incidence medium, grazing orders, a PEC
  wall within six decay lengths in a lossy substrate); `grating.validate` and
  `diagnostics.validate_scattering` run them, `grating.solve` runs them first (`check`) and
  keeps the warnings in `result.diagnostics`; dispersive materials are accepted by
  `grating.solve`.
- Mesh module (M15 F6): `hpfem.meshing` builds grating / metasurface unit cells with the Gmsh
  Python API (`UnitCell` with slabs and rectangle / trapezoid / ellipse / polygon shapes copied
  by the period and clipped, material tags by priority, side physical groups, `$Periodic`,
  element sizes per tag from the wavelength and the metal decay length, interface refinement,
  curved cells for ellipses); `mesh::report` / `mesh_report` (counts, angles, aspect ratio,
  edge lengths, invalid curved cells, untagged cells, tags, hanging entities) and
  `mesh::check_periodic`; `read_gmsh_with_periodic` / `read_gmsh_periodic` read the `$Periodic`
  section into (master, slave, shift) links. `gmsh` is a dev extra; the meshing test skips
  without it.
- `hpfem.grating.solve` (M15 F2), the one-call periodic scattering API on the conical solver:
  snapping of the stack interfaces onto mesh vertices (`Mesh::set_vertex`, bound as
  `set_vertex`), PML designed from the largest propagating-order angle (`PmlProfile.for_angle`,
  reference index `min(n_cover, n_substrate)`), measurement lines between structure and PML,
  `GratingResult` with reflected / transmitted orders (efficiencies, vector amplitudes,
  wavenumbers), absorbed power per tag, power-balance residual, `field(points)` and timing;
  `GratingError` names straddling cells and bad options; `python/tests/test_grating_solve.py`.
- Non-matching Bloch-periodic coupling (M15 F16 stage 2): `assembly::bloch_constraints` no
  longer requires identical meshes on the two sides. Facets are grouped by overlap after the
  shift; the coarser facet of a group carries the trace of the coupled space truncated to the
  lowest order in the group (minimum rule), its surplus modes are zero and the finer facets'
  DoFs interpolate the trace, which is exact for different orders and for one-sided refinement
  (either side finer); unrelated layouts fall back to interpolation of the master trace (warning).
  `assembly::PeriodicLocator` finds the master cell under a point of a slave facet, and the
  residual estimators (`residual_estimate`, `conical_residual_estimate`, new `periodic`
  argument passed by `Scattering::estimate` / `ConicalScattering::estimate`) include the jump
  across the Bloch faces, credited to both sides. `AdaptiveMesh::set_periodic` is now optional;
  the grating hp test runs case (d) with the ridge 25 nm off centre and independently refined
  faces, and `hpfem.adaptive_solve` drops the order equalisation. A shift that moves the
  slave facets off the master line is still rejected.
- Goal-oriented hp-adaptivity for the conical solver (M15 F1 stage 2):
  `physics::conical_dwr_estimate` (DWR with the adjoint of the enriched coupled system, Bloch
  and hanging constraints, PEC) with `conical_point_functional` and `conical_order_functional`
  (vector amplitude of a diffraction order along a polarisation vector, the linearised
  efficiency), `adaptivity::conical_weighted_residual` (identity Σ r_K(W) = ℓ(W) − a(E_h, W)
  verified), an H1 `assembly::point_functional`, pre-refinement `adaptivity::refine_at_points`,
  the Python generator `hpfem.adaptive_solve` (streams DoFs, η, observables, goal error; stops on
  a tolerance; keeps paired Bloch cells at equal orders) and the bindings; convergence test
  `conical_goal_oriented` (goal error 35× below the energy-driven loop at 8 k DoFs); the
  acceptance cases (b) TE Ag 50° and (c) conical TM Si 50°/40° in `conical_grating_hp`.
- hp-adaptivity for the conical solver (M15 F1 stage 1): `adaptivity::conical_residual_estimate`,
  the residual estimator of the coupled 2.5D system (Cartesian curl with ∂_z = iβ, tangential
  and normal-flux jumps including the E_z / εE_z interface conditions, hanging facets),
  `ConicalScattering::estimate` / `error` with Python bindings (`ConicalError`); convergence
  tests `conical_hp_corner` (manufactured gradient mode at a re-entrant PEC corner, β = 1.3,
  effectivity 3.3–5.2, exponential in N^{1/3}) and `conical_grating_hp` (Ag lamellar grating,
  TM 50°, against the F1 references: ΔR−1 = −5e-6 and ΔR0 = −2.2e-4 at 88 k DoFs in the long
  variant, uniform meshes stagnate at 5e-3); the hp loop from Python in `test_conical.py`.
- `mesh::AdaptiveMesh::set_periodic` (M15 F16 stage 1): refinement is mirrored across declared
  Bloch face pairs after the closure, so the leaf facets of both faces stay identical and the
  Bloch constraints can be rebuilt after every adaptive step (the GUI's workaround
  `symmetrise_periodic` becomes unnecessary); unit tests in 2D and 3D, Python binding.
- Conical validation and conventions (M13, M15 F0): `conical_grating_validation` checks the
  conical solver at β ≠ 0 against the conical RCWA references of `docs/gui-support-features.md`
  (glass lamellar grating: s at 40°/30° to 3.5e-5, p at 50°/30° to 4e-6 including the order that
  is evanescent in air but propagates in glass; energy balance 1e-6); the s / p amplitude,
  phase and frame conventions of `layered_conical_wave` are documented and tested.
- Conical incidence and the E_z polarisation (M13, from the user test report): the 2.5D
  solver `physics::ConicalScattering` for z-invariant structures with the longitudinal
  wavenumber β (in-plane E in Nédélec, v = −i E_z in H1, `assembly::assemble_conical` with the
  exact gradient kernel; PEC, Bloch on both spaces, PML tensors, hanging nodes, scattered- and
  total-field formulation, layered background through `layered_conical_wave` from the 3D
  stack solution), `conical_plane_wave` / `conical_polarisation`, the conical Poynting flux,
  Fourier coefficients along any line and diffraction efficiencies with complex vector
  amplitudes. At β = 0 it is the missing E_z ("TE") polarisation of 2D gratings. Unit tests,
  the convergence tests `conical_mie_cylinder_ez` (series value to 4e-5 at p = 3) and
  `conical_lamellar_grating_ez` (in-test TE RCWA, |ΔR| 2e-6 and |ΔT| 2e-5 at p = 4 with the
  substrate as layered background), theory section with the caveat on E_z fluxes at
  material interfaces.
- Grating post-processing (M14-C, from the user test report): `physics::diffraction_orders`
  takes the orders on an `OrderLine` of any orientation (origin as phase reference, tangent
  along the period, normal away from the structure) by composite Gauss-Legendre blocks and
  subtracts an incident wave, so the reflected orders of a total field on a `LayerStack`
  background follow from the new `Scattering::incident_wave` (`LayeredPlaneWave::incident_wave`,
  `ScatteringSetup::incident_wave`); the result carries the complex vector amplitude of every
  order. `Surface::plane` builds flux surfaces on coordinate planes, `power_balance` gives
  the energy balance of a periodic problem (incident power per period, reflected flux of
  total minus incident wave, transmitted flux, absorbed power of the total field by
  `absorbed_power(problem, solution)`) with the relative residual as reference-free quality
  indicator, and `total_field` on an interface of the layered background evaluates the side
  of the located cell. The silicon lamellar grating of the report gives R0 = 0.143380 and
  R-1 = 0.142383 at p = 5 against the RCWA 0.143381 / 0.142382 (the report's +1.2e-4 was its
  extraction), balance residual 1.7e-6; the lossless grating closes R + T = 1 to 2e-6 once
  the PML is designed for the steepest propagating order on its side. Convergence test #6
  now runs on the layered background with the orders from `diffraction_orders` (its
  substrate PML was under-resolved, |ks|h = 9.4: two units at R0 = 1e-6 bring the
  transmitted orders from 1e-3 to 2.6e-4 at p = 3). Python bindings, project keys
  `outputs.diffraction.line` / `balance`, theory section in `docs/theory/maxwell.md`.
- Angle-aware PML design (M14-A, from the user test report): `PmlProfile::for_angle(theta_max,
  target, r_amplitude)` chooses the normal-incidence round-trip reflection R0 so that the
  field reflected by the far wall at the angle theta, R0^(cos theta / 2), stays below the
  target for a structure of amplitude reflection r; `PmlBox::max_resolution(h, n)` reports
  the largest |k s| h of the layers, `PmlBox::resolution_limit(p)` the rule of thumb (3 for
  p >= 4, 0.75 p below) and `recommended_thickness(k0, n, h, profile, p)` the thickness that
  keeps a profile resolved; `Scattering` warns when a PML is under-resolved with the index
  meshed in the layer. Convergence test `flat_surface_fresnel` (silicon and silver half
  spaces at 10-70 degrees against Fresnel), `docs/theory/pml.md` section on oblique
  incidence, Python `PmlProfile.for_angle` in degrees and the project keys
  `pml.profile.theta_max` / `target` with a warning for steep angles on a plain reflection.
- Modal expansion by Riesz projection (`physics::RieszProjection<Dim>`,
  `AxisymmetricRieszProjection`, engine `RieszProjectionBase` on a `RieszPencil`): the
  residues of the frozen-PML resonance pencil from trapezoidal circles around the listed
  poles, group contours, and an ellipse background whose integrand has the modal parts
  subtracted (otherwise the enclosed poles cap the convergence rate), each with a half-rule
  convergence check; `spectrum()` / `expand()` / `direct()` reconstruct a solution from the
  modal and background parts. Tests: strip identity to 1e-8 at 20 frequencies, 0.4^N
  convergence, sphere in 2.5D; Python bindings; the micropillar example's `modal_spectrum()`
  gives a Purcell factor of 5.03 against 5.14 of the sweep (2 % from the frozen PML).
- Batched loads and Dirichlet data for sweeps: `assembly::assemble_maxwell_loads` assembles
  the loads of all incident fields in one pass over the cells (geometry, quadrature and
  basis functions once per cell, cell colouring instead of per-thread copies of the n x k
  result), the hierarchical interpolation samples several functions at once
  (`interpolate` / `tangential_dirichlet_values` on a span of functions,
  `Scattering::dirichlet_many`), and `ScatteringOperator::solve_many` uses both: the
  100-angle sweep at 194 k DoFs takes 0.78 s instead of 3.2 s on cuDSS, the same saving on
  every backend; columns agree with the single-field paths to 1e-14. The measurement behind
  it (`bench_sweep_shares`: device-resident sweep vectors would have saved 0.1 s) and
  `HPFEM_GPU_TIMING=1` (upload / solve / download split of a GPU solve) are recorded;
  the Linux build of the GPU library is prepared in `gpu/` (RPATH, README) but untested.
- hp-adaptivity on the meridian plane (M11, last item): `adaptivity::axisymmetric_residual_estimate`
  (the r-weighted residual estimator of the mode equation, cylindrical curl and divergence,
  hanging facets), hanging-node constraints in `AxisymmetricCavity`, `AxisymmetricResonance`
  and `AxisymmetricScattering` (block constraints restricted to the free DoFs, gauge gradient
  by restriction), `axisymmetric_error` and `AxisymmetricScattering::estimate` / `error`;
  unit tests, the convergence test `axisymmetric_hp_corner` (manufactured re-entrant PEC edge,
  error ~ exp(-0.27 N^(1/3)), effectivity 3.5-5.6) and Python bindings. M11 is complete.
- Shift-invert Arnoldi with the Krylov basis on the device: `solvers::DeviceArnoldi` (GPU
  library API version 4, `hpfem_gpu_arnoldi_*` and rectangular device matrices) keeps the
  basis on the GPU, computes w = P K^-1 B v_j there (cuDSS solve, device products, the gauge
  projection with a second cuDSS factorisation), orthogonalises by classical Gram-Schmidt
  applied twice with reduction and update kernels and forms restart and Ritz vectors as
  V_m c; `complex_eigenpairs_near` / `complex_eigenpairs_near_gauged` run on a `KrylovBasis`
  abstraction (host and device, same algorithm) and take the device whenever the shift is
  factorised by cuDSS and the memory estimate fits (`HPFEM_GPU_ARNOLDI=0` keeps the host
  basis). Measured with 24 Krylov vectors, factorisation included: `Resonance` 369 k DoFs
  5.5 s to 3.5 s, gauged `BandStructure` 369 k DoFs 9.2 s to 6.4 s against the host basis
  with cuDSS solves (`bench_device_arnoldi`).
- Python: `hpfem.DeviceMatrix`, `hpfem.DeviceStepper`, `LinearSolver.backend` and
  `complex_eigenpairs_near_gauged`; `python/tests/test_gpu.py` (skipped without the GPU
  library).
- `physics::scatter_orders` / `oblique_plane_wave` / `superpose_far_field` (M11 backlog):
  oblique incidence on bodies of revolution by the sum over the azimuthal orders
  (Jacobi–Anger expansion of the plane wave, s and p polarisation, power-based stopping
  criterion, far-field superposition); sphere at 50° reproduces the Mie cross-section
  with exponential convergence in p; Python bindings.
- Waveguide ports with modal excitation and S-parameters in 2D (M12): `physics::WaveguidePort`
  on `ScatteringSetup::ports`, `PortModes<2>` (TM slab modes of the port cross-section by a
  hierarchical 1D p-FEM on the port edges, bi-orthogonal functionals and powers, orientation-
  independent sign convention), the low-rank modal boundary term and excitation in
  `Scattering::solve`, `Scattering::port_coefficients` and `physics::s_parameters`
  (power-normalised S-matrix, one solve per propagating channel); unit tests (parallel-plate
  modes, slab dispersion, straight guides: transmission phases, no reflection, symmetric
  unitary S), the convergence test `waveguide_port` (S21 error 1e-2 → 2e-11 and |S11| 6e-3 →
  2e-12 for p = 1…5), Python bindings and test, theory section
  `docs/theory/maxwell.md#waveguide-ports-and-s-parameters`.
- 3D waveguide ports (M12): `PortModes<3>` extracts the planar port cross-section as a 2D
  mesh in the port frame (tags, orders, PEC rim), takes its guided modes from
  `PropagatingMode` and builds the modal boundary term from
  n × (μ⁻¹ curl E) = (∇ₜE_z − iβEₜ)/μᵣ with the surface quadrature of the port facets;
  `Scattering<3>` with ports and `s_parameters<3>`. `PropagatingMode` drops the numerically
  zero eigenvalue of the gradient kernel by a relative threshold (it slipped through as a
  "guided" mode with β ≈ 1e-6). Unit tests (rectangular waveguide TE10: β, mode field and
  sign on both ports, S21 = e^{iβL}), the convergence test `waveguide_port_3d`, Python
  bindings (`PortModes3D`, `transverse_field`) and test, theory section.

### Fixed
- The MinGW Python extension is linked without debug info (`-Wl,--strip-debug`): with the
  release-with-asserts flags the module had grown past half a gigabyte and the Windows loader
  refused it ("not a valid Win32 application"); it is now 17 MB.
- A layered background rejected meshes whose lines sit on the interface only up to rounding
  (defect D2 of the user report): the interface tolerance of `Scattering` and
  `ConicalScattering` was relative to the stack thickness, which is zero for a bare substrate;
  it is now relative to the mesh extent along the normal.

## [0.3.0] — 2026-10-04
Third release: the backlog of 0.2.0 and two new milestones. Highlights: the axisymmetric
(2.5D) solver of ADR-0010 — eigenmodes, quasi-normal modes with the cylindrical PML, scattering
by the axial plane wave, dipole sources on the axis and the far field, each verified against an
analytic reference (Bessel zeros, Mie poles, Mie cross-section, Larmor power), with the
micropillar quantum-dot example; the GPU backend of ADR-0008 — cuDSS direct solver behind
`LinearSolver` as a separately built C-ABI library (nvcc + MSVC, cuDSS 0.8; without it 0.3.0
behaves as before), `solve_many`, automatic `kAuto` selection above 10 000 unknowns,
complex-symmetric LDL^T with symmetry detection, hybrid memory for factors beyond the device
memory, diagonal equilibration for hp-adaptive systems and the Newmark time stepper on the
device (164 k DoF: 3.5 ms per step against 43 ms with MUMPS); the validation milestone M10
against the literature (rib waveguide, metallic grating, Mie sphere, slit–groove in silver)
with the layered background of ADR-0009; and the earlier backlog items: Floquet–Bloch band
structures, the dual formulation with the guaranteed hypercircle bound, and the transient
Maxwell solver. Convergence tests #1–#7 plus the new ones (band structure, hypercircle,
transient cavity, axisymmetric cavity / sphere resonances / Mie sphere / dipole) run in CI.
### Added
- Newmark loop of `physics::TimeDomain` on the GPU: with the cuDSS backend the state stays
  on the device, every step is two device-resident sparse products (own SpMV kernel), the
  fused vector updates and the solve, with only the load scalar crossing per step; the
  state is downloaded for observer calls and at the end (`HPFEM_GPU_STEPPER=0` keeps the
  host loop). Same recursion as `step_reduced`, identical results. 164 k DoFs: 3.5 ms per
  step against 8.3 ms with the host loop and 43 ms on MUMPS. C interface API version 3
  (`hpfem_gpu_matrix_*`, `hpfem_gpu_stepper_*`), `solvers::DeviceMatrix`,
  `solvers::DeviceStepper`, `LinearSolver::backend()`.
- `physics::TimeDomain::run` works on the reduced (free-DoF) vectors and rebuilds the full
  state only for the observer and at the end (`step_reduced`); 164 k DoF, p = 2 on the CPU:
  54 → 44 ms per step. The reduced step is the hook for the GPU time stepper.
- GPU backend for hp-adaptive systems: the GPU library equilibrates the matrix diagonally
  (`D (sA) D`, `d_i = 1/√|a_ii|`) before the cuDSS factorisation, which removes the
  perturbed pivots of systems with hanging nodes and high orders entirely (0 in every step
  of the L-shape and plasmonic-wedge tests against up to 16 356 before), so these systems
  no longer fall back to the CPU; with every system on cuDSS the C++ and Python suites pass
  without a refused factorisation. `HPFEM_GPU_EQUILIBRATE=0` switches it off for
  comparisons; the self-test covers rows scaled 1e-8 … 1e8.
- cuDSS hybrid memory mode for factors beyond the device memory: the GPU library decides
  per factorisation from the peak-memory estimates after the analysis (factors partly in
  host memory above ~90 % of the free device memory; `HPFEM_GPU_HYBRID` forces it), fails
  with the numbers if even the host memory would not suffice (then `kAuto` takes MUMPS),
  reports mode and memory through `hpfem_gpu_factor_info2` (C API version 2, version-1
  libraries still load) and `LinearSolver::details()` (also MUMPS). Measured with the new
  `bench_hybrid_memory`: 1.28 M unknowns with 23 GB of factors in 105 s against 186 s for
  sequential MUMPS (`benchmarks/results/2026-10-03-VR-hybrid-memory.json`). Python:
  `LinearSolver.details`.
- `solvers::Symmetry::kDetect`: cuDSS and MUMPS measure the asymmetry of a matrix once per
  factorisation and take the LDLᵀ path when it is below 1e-12 (upper triangle as given,
  debug log line); the problem classes (`Scattering`, `ScatteringOperator`, `TimeDomain`,
  the complex shift-invert eigensolvers and with them `Resonance`, `BandStructure` and the
  axisymmetric problems, `AxisymmetricScattering`, `Thermal`, hypercircle and goal-oriented
  solves) pass it, so symmetric curl–curl systems get the half-cost factorisation and Bloch
  phases or non-symmetric tensors the general one. `asymmetry` without a transpose,
  `detect_symmetry`; Python `Symmetry.DETECT`, `detect_symmetry`.
- `solvers::Symmetry::kComplexSymmetric` on `make_direct_solver` / `solve_direct`: cuDSS
  factorises the upper triangle as LDLᵀ (`CUDSS_MTYPE_SYMMETRIC`) and MUMPS runs with
  `SYM = 2`, both with about half the factor work (RTX 3090: 164 k unknowns in 2D 1.16 →
  0.85 s on MUMPS, 0.72 → 0.52 s on cuDSS; 70 k in 3D 4.65 → 2.39 s and 1.84 → 1.24 s;
  `benchmarks/results/2026-10-03-VR-backend-symmetry.json`); SparseLU ignores the flag,
  `kAuto` forwards it. The caller guarantees `A = Aᵀ`; helpers `upper_triangle`,
  `asymmetry`. Python: `Symmetry`, `asymmetry`, `symmetry` arguments.

- Layered background for the scattered-field formulation (ADR-0009, M10 D1):
  `physics::LayerStack<Dim>` (planar layers perpendicular to the last coordinate, stable
  Airy / S-matrix recursion with layer-local amplitudes, `plane_wave` returns the exact
  field as `IncidentField` plus R, T, A), `ScatteringSetup::background` (source only where a
  cell deviates from the stack, `Scattering::background_material` /
  `incidence_material`, straddling cells rejected), Python `LayerStack2D/3D`, `Layer`,
  `Polarisation`, `ScatteringSetup.background`; theory section in docs/theory/maxwell.md.
- Mie series of the sphere (M10 C): `physics::mie_sphere` / `MieSphere` (a_n, b_n, c_n, d_n,
  Q_sca / Q_ext / Q_abs, cross-sections, fields inside and outside for complex ε), spherical
  Bessel functions incl. complex `spherical_bessel_j` by downward recurrence,
  `mesh::box_with_ball` (cube with a curved spherical inclusion), Python bindings; the 3D half
  of convergence test #4 (`mie_sphere`, quarter domain by symmetry) and a cross-check of the
  series against `miepython` (eight digits, near field to 1e-6).
- Validation benchmarks B (metallic lamellar grating, Granet & Guizal 1996) and D2
  (slit–groove in silver, Besbes et al. 2007 / Burger et al. 2013) with their long local
  studies in `benchmarks/results/`; `docs/validation.md` sections B–D. Findings: the PML of
  one wavelength / order 2 leaves a 1e-4 energy defect in efficiencies (3 µm / order 4 /
  1e-14 fixes it); the slit–groove result is limited to ~1e-5 by the surface-plasmon
  truncation, and the 0.1 % difference between the two slit–groove sources is their
  substrate permittivity.
- `DirectSolverBackend::kAuto` prefers cuDSS for systems of at least `HPFEM_GPU_MIN_UNKNOWNS`
  unknowns (CMake cache variable, default 10 000, environment variable of the same name
  overrides; 0 always, negative never) when the GPU library and a device are present; the
  choice is made in `factorize`, the GPU library is loaded only then, `name()` reports
  "auto: <backend>". The default is where the GPU factorisation draws level with sequential
  MUMPS on the RTX 3090 (`bench_backend_threshold`,
  `benchmarks/results/2026-10-03-VR-backend-threshold.json`). If cuDSS refuses a system
  (perturbed pivots, as on hp-adaptive systems with hanging nodes), `kAuto` warns and
  factorises it with MUMPS / SparseLU instead. Python: `gpu_min_unknowns()`.
- cuDSS and `solve_many` where one factorisation serves many solves (ADR-0008 follow-up):
  `ScatteringOperator::solve_many(incidents, current)` assembles the loads of several
  incident fields and applies the factorisation in one batched solve (`physics::solve_many`
  and `plane_wave_sweep` use it); the real shift-invert eigensolvers
  `gauged_curl_curl_eigenpairs` and `generalized_eigenpairs_near` take a
  `DirectSolverBackend` (`kAuto` keeps the real SparseLU, `kMumps` / `kCudss` factorise
  the complexified shifted matrix), `WaveguideSetup::solver` passes it on; Python
  `ScatteringOperator2D/3D.solve_many`, `backend` arguments of both eigensolvers. The GPU
  library factorises `s·A` with `s = 1/max|a_ij|` (cuDSS judges tiny pivots by an absolute
  threshold, which the SI-scaled Newmark operator trips) and rescales the solutions; the
  micro-benchmark does the same and records the perturbed-pivot count.
  `benchmarks/solver_integration.cpp` (transient cavity, 8-angle sweep one by one against
  batched, resonance Arnoldi, real gauged Lanczos with every backend) with results in
  `benchmarks/results/2026-10-03-VR-gpu-integration.json`: on the RTX 3090 the cuDSS
  time step is 3.8× faster than MUMPS, the batched 8-rhs solve 5.7×, the resonance solve
  1.9×.
- `physics::AxisymmetricCavity` (M11, ADR-0010): eigenmodes of bodies of revolution on the
  meridian mesh, one 2D problem per azimuthal order m. `assembly::assemble_axisymmetric`
  builds the order-m curl–curl and mass forms with (E_r, E_z) in the 2D Nédélec space and
  the scaled azimuthal unknown v = −i r E_φ in H1 (diagonal material tensors in (r, φ, z),
  weight r, higher quadrature on axis cells), `axisymmetric_gradient` the order-m gradient
  [G; m I] that spans the kernel exactly, so the gauged eigensolver finds no spurious modes;
  axis conditions per m. Convergence test `axisymmetric_cavity` (PEC cylinder against the
  Bessel zeros, rate 2p for m = 0, 1, 2), unit tests, `docs/theory/axisymmetric.md`.
- `physics::AxisymmetricResonance` (M11): quasi-normal modes of open bodies of revolution
  with the cylindrical PML as material (`axisymmetric_pml_form`, Teixeira–Chew tensors
  with the stretched radius) and the complex gauged shift-invert solver; modes with ω, λ, Q
  and residual. Convergence test `axisymmetric_sphere_resonance` (TE_1 and TM_1 Mie poles
  of a dielectric sphere, exponential in p down to 2e-6), unit tests of the PML tensors.
- `physics::AxisymmetricScattering` (M11): scattered-field formulation of one azimuthal
  order with the axial plane wave (`axial_plane_wave`, m = ±1), volume sources in the
  axisymmetric forms, and `axisymmetric_poynting_flux` for the power through surfaces of
  revolution; convergence test `axisymmetric_mie_sphere` against the Mie cross-section of a
  sphere (exponential in p). Dipole sources on the axis (`axisymmetric_gaussian_dipole`,
  axial m = 0, transverse m = ±1) with the total-field formulation
  (`AxisymmetricScatteringSetup::current`) and `dipole_vacuum_power`; convergence test
  `axisymmetric_dipole` against the Larmor power of the smeared dipole, Purcell peak at the
  TM_1 Mie pole. Python: `AxisymmetricCavity`, `AxisymmetricResonance`,
  `AxisymmetricScattering`, `axial_plane_wave`, `axisymmetric_gaussian_dipole`,
  `axisymmetric_poynting_flux`, `AxisDipole`.
- `physics::axisymmetric_far_field` (M11): near-to-far transform of one azimuthal order on
  a surface of revolution with the analytic azimuthal integration (Bessel functions J_m,
  J_m±1), pattern F_θ/F_φ(θ) and radiated power; unit tests (Larmor pattern of the axial
  dipole, power balance, sphere scattering vs flux and Mie), far-field column in the Mie
  convergence test, Python `axisymmetric_far_field`. M11 complete.
- `examples/micropillar_qd` (M11): GaAs/AlAs micropillar as a body of revolution —
  fundamental m = 1 resonance (934.6 nm, Q ≈ 1000 for 10/16 pairs, r = 1 µm), Purcell
  spectrum of the in-plane quantum-dot dipole peaking on the resonance (F_P = 5.1) and the
  β factor (0.47); regression test in the quick configuration.
- cuDSS GPU direct solver (backlog "GPU backend", ADR-0008): `DirectSolverBackend::kCudss`
  behind `solvers::LinearSolver`, opt-in (`kAuto` unchanged). The solver lives in the
  separately built shared library `hpfem_gpu` (`gpu/`: nvcc + MSVC or GCC, cuDSS 0.8, pure C
  interface `gpu/include/hpfem_gpu.h` with 64-bit CSR indices, factorise once / solve many,
  re-factorisation, stand-alone self-test) and is loaded at run time behind
  `HPFEM_ENABLE_CUDA` (`HPFEM_GPU_DLL`, `HPFEM_GPU_BIN_DIR`); no CUDA is needed to build the
  library, without the DLL or a GPU the backend reports itself unavailable
  (`cudss_status()`). Zero pivots that cuDSS would perturb are reported as a singular
  matrix. `LinearSolver::solve_many(const Matrix&)` solves several right-hand sides at once
  (native in SparseLU, MUMPS and cuDSS; ADR-0007 amended). Python:
  `DirectSolverBackend.CUDSS`, `cudss_status`, `LinearSolver.solve_many`, project key
  `solver.backend: cudss`. CI builds the gcc release job with the option to cover the
  loader fallback. Docs: docs/theory/solvers.md "cuDSS backend (GPU)", `gpu/README.md`.
- Validation against the literature (M10, `docs/validation.md`): benchmark A, the rib
  waveguide of Vassallo (1997) — the quasi-TE and quasi-TM effective indices of
  `physics::PropagatingMode<2>` reproduce the MTRM reference for all nine guided cases within
  the four digits of the source (`tests/convergence/rib_waveguide.cpp`; the quasi-TE mode at
  t = 0.9 µm needs the lateral wall at 10 µm, the leaky quasi-TM mode there is documented
  only). Test infrastructure: `hpfem_add_test` takes a list of labels, long local runs are
  hidden Catch2 cases with the ctest label `validation-long` (excluded by the test presets),
  results as JSON lines in `benchmarks/results/`; `tests/convergence/tensor_mesh.hpp` builds
  conforming tensor-product meshes with interface-aligned, geometrically graded lines.
- `physics::BandStructure` (backlog): Floquet–Bloch band structures of photonic crystals.
  `assembly::bloch_constraints` now also exists for the H1 space, so the discrete gradient
  can be reduced consistently with the Nédélec space; the new
  `solvers::complex_eigenpairs_near_gauged` projects every Arnoldi vector onto the
  B-orthogonal complement of the (Bloch-reduced) gradients, which removes the kernel of the
  complex Hermitian curl–curl pencil without spurious modes. `bands(k)` returns the
  wavenumbers k0 of the lowest bands at a Bloch wave vector (ascending, with residuals) and
  `path(corners, segments)` walks Γ–X–M–Γ. Unit tests (empty lattice |k + G|, zero at Γ,
  symmetry in k, dielectric rods lower the bands, H1 Bloch constraints, gauged solver
  against a dense reference) and the convergence test `empty_lattice_bands`
  (exponential in p, rate 2p in h). Python: `BandStructure2D/3D`, `BandStructureSetup2D/3D`,
  `Bands2D/3D`. Theory: docs/theory/maxwell.md, section "Band structures".
- `adaptivity::hypercircle_estimate` (backlog): dual (magnetic) formulation and the
  hypercircle / Prager–Synge error bound. `dual_form` turns the per-cell Maxwell form into
  the dual curl–curl problem (materials swapped, PEC and PMC exchanged), `dual_solution`
  solves it on an H1 space (2D, scalar curl) or a Nédélec space (3D); the
  constitutive-relation estimate of the primal/dual pair is a guaranteed upper bound of the
  energy error for the coercive problem (k² < 0, real materials) without any constant and
  the Ladevèze estimator for the time-harmonic one. `assembly::ScalarForm` gained
  `diffusion_tensor` and `gradient_source`. Convergence test `hypercircle_bound` (bound holds
  on every mesh, rate p, effectivity 1.0–1.1 with the dual order p + 1), unit tests
  (exact pair gives η = 0, 3D cube, lossy problem), Python `dual_solution`,
  `hypercircle_estimate`, `HypercircleEstimate`. Theory: docs/theory/error-estimation.md,
  section "Dual formulation and guaranteed bounds".
- `physics::TimeDomain` (backlog): transient Maxwell solver. The second-order wave
  equation for E with real materials, conductivity by tag, PEC walls and the first-order
  Silver–Müller absorbing boundary (tangential boundary mass with the local wave impedance)
  is integrated with the implicit Newmark-β scheme (trapezoidal rule by default:
  unconditionally stable, second order, energy conserving); the Newmark operator is
  factorised once. Sources are a current density J(x) times a `TimeSignal` with analytic
  derivative (`gaussian_pulse`, `modulated_gaussian`), `run` calls an observer per step,
  `energy` gives the discrete energy. Convergence test `time_domain_cavity` (TE11 mode:
  order 2 in dt, order p in h, energy drift 1e-15), unit tests (signals, validation,
  conductivity decay, 3D cavity, pulse leaving a strip through the absorbing ends), Python
  `TimeDomain2D/3D`, `TimeDomainSetup2D/3D`, `TimeState2D/3D`, `TimeSignal`. Theory:
  docs/theory/maxwell.md, section "Time domain".

## [0.2.0] — 2026-10-03
Second release: everything from the Nédélec elements to the multiphysics step —
milestones M3 to M9 of `docs/roadmap.md`. Highlights: hierarchical Nédélec spaces with the
gauged Maxwell eigensolver, time-harmonic scattering with PML, Bloch periodicity and curved
elements, waveguide modes, residual and goal-oriented error estimation with hp-adaptivity
(exponential convergence on the L-shape and the plasmonic wedge), MUMPS, static
condensation, OpenMP and parameter sweeps, the complete Python API (`hpfem` with units,
material library, project files and command line, meshio / pyvista / matplotlib interop,
notebooks), the resonance solver for quasi-normal modes, ten application examples and the
optical–thermal coupling with carrier-generation export. Convergence tests #1–#7 of
CLAUDE.md §8 plus the Fabry–Pérot resonance and heat-conduction tests are part of the CI.
### Added
- `examples/ring_resonator/run.py` (M8): ring resonator in the 2D effective-index model —
  resonance wavelengths and Q from `Resonance2D` on the ring-plus-bus structure, bus
  transmission from a Gaussian line current normalised by the bare bus, dips at the
  eigenmode resonances. M8 complete.
- `hpfem.pv` (M9): carrier-generation profiles for device solvers — generation rate
  G = q / (ħω) per cell (`physics::absorbed_power_per_cell`, exact cell integrals) and as
  an H1 field, spectral weighting of monochromatic solutions by a spectral irradiance,
  volume-weighted depth profiles G(z) and export as meshio cell data / CSV;
  `Mesh.cell_volumes`. `examples/solar_cell_texture`: light trapping of a textured silicon
  cell with the generation profile and the temperature rise. M9 complete.
- `physics::ThermoOptical` (M9): the optical-thermal feedback loop — scattering solution →
  absorbed power → temperature → permittivity εr(T) = εr(T0) + dεr/dT (T − T0) per cell →
  scattering again, until the temperature settles (fixed-point iteration with optional
  under-relaxation, history of the temperature changes). `materials::MaterialMap::set_cell`
  overrides the material of single cells. Python: `ThermoOptical2D/3D`,
  `ThermoOpticalSetup`, `ThermoOpticalState`, `MaterialMap.set_cell`.
- `physics::Thermal` (M9): steady heat conduction −∇·(κ∇T) = q on the H1 space of the
  optical mesh with conductivities by cell tag, fixed temperatures on tagged facets,
  adiabatic walls and hanging-node constraints; `physics::absorbed_power_load` assembles
  the right-hand side of the absorbed optical power ωε₀/2 Im(εr)|E|² cell by cell (exact,
  interface jumps kept), `absorbed_power_density` gives the H1 interpolant for export.
  `assembly::ScalarForm::source_reference` (source in reference coordinates of the cell).
  Convergence test `heat_conduction`: temperature of a damped wave in a lossy slab against
  the closed form, exponential in p. Python: `Thermal2D/3D`, `ThermalSetup`,
  `absorbed_power_load`, `absorbed_power_density`. Theory page `docs/theory/multiphysics.md`.
- `examples/euv_mask/run.py` (M8): 3D EUV mask unit cell — tantalum pad on a Mo/Si
  multilayer at 13.5 nm under 6° incidence, Bloch-periodic in x and y with PML above and in
  the substrate, Kuhn tetrahedra with nodes on every layer interface, reflectivity from the
  scattered-field flux (bare mirror against the transfer matrix) and the near field as VTK.
- `physics::gaussian_current` (Python `gaussian_current`): the volume source iωμ₀J of a
  dipole smeared over a normalised Gaussian, evaluated in C++ — a point or line emitter
  inside a structure for the total-field formulation (a Python callback would serialise the
  parallel assembly on the GIL).
- `examples/quantum_dot_purcell/run.py` (M8): Purcell factor and beta factor of a line
  dipole in a GaAs/AlAs DBR ridge cavity over the wavelength — the scattered field of the
  analytic dipole field of the host (no singularity discretised), the emitted power as the
  Poynting flux of the total field through a circle around the dipole; the dipole in front
  of a PEC mirror checks the post-processing against the image solution.
- `solvers::complex_eigenpairs_near`: eigenpairs of a complex pencil closest to a complex
  shift (shift-invert Arnoldi with explicit restarts on a direct factorisation; lossy media,
  PML, complex frequencies), scaled internally like the real solvers.
- `physics::Resonance` (`ResonanceSetup`, `ResonantMode`): quasi-normal modes of open
  structures with PEC and PML — complex ω, resonance wavelength, Q = Re ω / (−2 Im ω) and the
  field; hanging-node meshes supported. Convergence test `fabry_perot_resonance` (exact
  complex Fabry–Pérot resonances, exponential in p), Python bindings (`Resonance2D/3D`,
  `complex_eigenpairs_near`), project files with `"problem": "resonance"`.
- `examples/vcsel_cavity/run.py` (M8): GaAs/AlAs quarter-wave DBR cavity at 850 nm on an
  interface-aligned strip mesh, resonance wavelength and Q against the transfer-matrix pole
  of the same stack, Q over the number of top pairs, mode profile.
- `examples/metasurface_unitcell/run.py` (M8): zeroth-order transmission and phase of a
  TiO₂ ridge on fused silica over the ridge width (Bloch unit cell, PML, phase relative to
  the bare substrate), with `python/tests/test_examples.py` as the regression layer of the
  Python examples.
- Python bindings of the whole pipeline (`python/bindings/bind_*.cpp`, pybind11): meshes
  (generators, Gmsh input, uniform and adaptive refinement, point location), DoF maps and
  constraints (hanging, Bloch), forms and assembly to SciPy sparse matrices, Dirichlet data,
  interpolation / evaluation / error norms, materials and PML, direct solvers (SparseLU /
  MUMPS) and eigensolvers, `Scattering`, sweeps and reduced basis, waveguide modes, surfaces,
  fluxes, cross-sections, far field, diffraction orders, Mie series, estimators, marking, hp
  refinement and decision, goal-oriented estimation, VTK export. Dimension-templated classes
  are bound as `<Name>2D` / `<Name>3D`, free functions overload on the argument type,
  Python callbacks run with the GIL inside the OpenMP loops and their exceptions propagate.
  `python/tests/` (mesh, Poisson rate, cavity, Mie, slab waveguide, grating, hp loop, DWR,
  export), `docs/python.md`.
- `hpfem.units` (length, time, frequency and energy multipliers; conversions between
  wavelength, angular frequency, frequency, photon energy and wavenumber) and
  `hpfem.materials` (dispersive materials `Tabulated`, `Sellmeier`, `DrudeLorentz` /
  `Drude`, `Constant` with `at(omega)` → core `Material`; library Si, SiO2, Au, Ag, Al, TiO2,
  GaAs, MAPbI3, water, air from the refractiveindex.info database with the original
  references in `python/hpfem/data/*.csv`).
- `hpfem.project`: JSON / YAML project files (problem type, mesh generator or Gmsh file with
  regions, order, spectral sweep, materials by tag from the library, source, PML, boundary
  names, Bloch pairs, solver, outputs: cross-sections, far field, point values, fluxes,
  diffraction efficiencies, estimate, VTK) with `load` / `validate` / `run`;
  `hpfem.cli` and the `hpfem` console script (`run`, `validate`, `info`, `materials`);
  `examples/*/project.json`.
- `examples/notebooks/`: three Jupyter notebooks (Mie cylinder, hp-adaptivity on the
  L-shape, gold nanowire absorption spectrum) committed without outputs and executed cell
  by cell in the Python test suite. M7 complete.
- `hpfem::parallel_for` rethrows an exception of a loop body on the calling thread (the
  remaining indices are skipped) instead of terminating the process.
- `mesh::SimplexTopology<Dim>`: binding local numbering of the reference triangle and
  tetrahedron (vertices, edges, faces, face-edge table, face permutation codes).
- `mesh::Mesh<Dim>` (2D/3D): vertices and cells with derived, lexicographically numbered
  edges and faces, per-cell edge flip flags and face permutation codes following the
  lowest-vertex-first rule (ADR-0003); unit tests (local tables, orientation
  consistency, Euler characteristic, renumbering invariance) and `docs/theory/mesh.md`.
- `hpfem::log()` accessor for the spdlog logger; `hpfem::as_size()` index helper.
- `mesh::Mesh<Dim>` connectivity tables: facet → cells with local facet numbers, cell →
  neighbours, edge → cells (CSR), sorted boundary facets; non-manifold meshes are
  rejected. `hpfem::kInvalidIndex` marker. Unit tests for inverse tables, neighbour
  symmetry, boundary counts and edge rings.
- `mesh::Mesh<Dim>` tags (physical groups): material tag per cell, tag per facet,
  tagging from unordered vertex tuples (`set_facet_tags`), `tag_boundary`, lookups
  `edge_id` / `face_id` / `facet_id` by binary search, physical names per dimension.
- `mesh::rectangle` / `mesh::box` structured generators with per-side boundary tags
  (`box_tag`), and `mesh::read_gmsh<Dim>` for Gmsh MSH 4.1 ASCII files (cells, facet
  tags and physical names from physical groups, sparse node tags, unit scale).
- `mesh::AffineMap<Dim>` / `affine_map`: per-cell origin, Jacobian, inverse transpose,
  signed determinant, diameter, `to_physical` / `to_reference`, `volume`, `centroid`;
  `facet_measure` and `outward_normal`; degenerate cells rejected.
- Curved-geometry hook: `Mesh::set_edge_nodes` (one node per edge, order 2),
  `CellGeometry<Dim>` interface with `AffineGeometry` and `QuadraticGeometry` (quadratic
  Lagrange map, Newton inversion), `cell_geometry(mesh, c)` dispatch.
- `mesh::refine_uniform`: red refinement (triangle → 4, tetrahedron → 8 by Bey's rule)
  with child → parent map, inherited cell/facet tags and names, and curved geometry
  carried over through the parent cell maps. `Mesh::tag_names(dim)` accessor.
- `io::VtkWriter<Dim>` (.vtu, ASCII or inline base64): cells incl. quadratic cells of
  second-order meshes, `cell_tag`, fluent cell/point scalars, ids, complex and vector
  data; `io::write_vtu_facets` for boundary/interface facets with tags.
- Milestone M1 (mesh infrastructure) complete.
- `fespace::ReferenceElement<Dim>`: reference simplex geometry (vertices, barycentric
  coordinates and gradients, facet normals/measures, edge and facet parametrisations)
  on the binding local numbering of `mesh::SimplexTopology`.
- `assembly::gauss_legendre`, `gauss_jacobi` (Golub–Welsch, any order) and collapsed
  `simplex_quadrature<Dim>(order)` on triangle/tetrahedron, positive weights, interior
  points, exactness verified up to order 20; `docs/theory/quadrature.md`.
- `fespace::legendre` / `scaled_integrated_legendre` recurrences; hierarchical
  `fespace::H1Basis<Dim>` of arbitrary order with per-entity orders and orientation-aware
  edge/face functions; `fespace::DofMap<Dim>` with minimum rule, cell DoF lists, facet and
  tagged-boundary DoFs; `docs/theory/h1-basis.md`.
- `assembly::SparseAssembler` (COO → CSR), `assemble_h1` / `element_h1` for
  α∇u·∇v + βuv = fv with complex coefficients, `h1_error`, `evaluate_h1`;
  `assembly::dirichlet_values` (hierarchical boundary interpolation) and
  `apply_dirichlet` (symmetric elimination); `solvers::LinearSolver` with Eigen SparseLU.
- Convergence test #1: Poisson with manufactured solution, rates p+1 (L2) / p (H1) in
  2D and 3D and exponential p-convergence; `docs/theory/scalar-fem.md`.
- Milestone M2 (scalar FEM) complete.
- `fespace::NedelecBasis<Dim>`: hierarchical Nédélec (first kind) basis of arbitrary
  order with gradient / non-gradient / Whitney-type functions, orientation-aware edge
  and face functions, reference curls; `fespace::NedelecDofMap` via the generic
  `EntityDofMap` (H1 and H(curl) share numbering, minimum rule and facet queries);
  `CellLayout` and shared polynomial kernels. Tests: span = ND_p, de Rham inclusion,
  finite-difference curls, tangential traces, tangential continuity across facets.
- `assembly::element_maxwell` / `assemble_maxwell`: curl–curl stiffness, mass and load on
  the Nédélec space with complex tensor ε and μ⁻¹ (covariant Piola map), `hcurl_error`,
  `evaluate_hcurl`; PEC via `homogeneous_dirichlet` on `NedelecDofMap` (now generic over
  the DoF map type), PMC natural; `docs/theory/maxwell.md` discrete-forms section.
- `assembly::discrete_gradient` (G with S G = 0, Gᵀ M G = K_H1), `extract`, `free_dofs`;
  `solvers::gauged_curl_curl_eigenpairs`: shift-invert Lanczos (Spectra 1.2.0, new
  dependency) with the M-orthogonal gauge projector; convergence test #2 (PEC square and
  cube eigenvalues, rate 2p, zero spurious modes).
- `mesh::PointLocator`: point location with a uniform background grid (affine and curved
  cells, tolerance, hinted search, lowest-cell-id rule on shared facets);
  `assembly::evaluate_h1` / `evaluate_hcurl` / new `evaluate_hcurl_curl` overloads that
  evaluate a discrete field at arbitrary physical points.
- `mesh::subdivide`: uniform subdivision of every cell into n^Dim sub-simplices with
  per-cell duplicated vertices (curved cells piecewise straight); `io::FieldExporter`
  writes H1 and Nédélec fields (values and curls, complex as `_re` / `_im`) as point data
  on the subdivided mesh, `io::cell_averages` / `cell_average_curls` the cell means;
  `VtkWriter` accepts complex vector arrays. M3 complete.
- `assembly::tangential_dirichlet_values`: prescribed tangential trace on the Nédélec
  space by hierarchical L2 projection (edge functions, then face functions), exact for
  traces in the discrete space; `MaxwellForm::curl_source` adds a load paired with
  curl v (the permeability term of the scattered-field formulation).
- `physics::Scattering<Dim>` (M4): total- and scattered-field formulations of the
  time-harmonic problem with isotropic materials by cell tag (`materials::Material`,
  `MaterialMap`), PEC and prescribed-incident-field facets, current sources, field
  evaluation and error norms; analytic sources `plane_wave` and `dipole_field` (3D
  Hertz dipole, 2D line dipole via Hankel functions in `core/special_functions.hpp`);
  `assemble_maxwell` with a per-cell form factory. Convergence test: plane wave and
  dipole field reproduced with rate p, scattered and total formulations agree.
- `pml::PmlBox<Dim>` (M4): perfectly matched layers as complex coordinate stretching
  around an interior box (polynomial profile, σ_max from the target reflection,
  stretched coordinates in closed form, effective ε / μ⁻¹ tensors), used by
  `physics::Scattering` through `ScatteringSetup::pml`. Convergence test #3: plane
  wave into the layer at normal and 60° incidence, rate p under h-refinement and
  error below 1e-6 under p-refinement. `hcurl_error` and `Scattering::error` over a
  cell subset, `Scattering::interior_cells`. Nédélec span/continuity tests extended to
  p = 6 in 2D; p-refinement tests of the L2 projection and the plane-wave problem.
- `fespace::Constraints` (linear DoF constraints with chain resolution and P^T A P
  reduction) and `assembly::bloch_constraints` / `PeriodicPair` (M4): Bloch-periodic
  boundaries as constraints obtained by projecting shifted master basis functions onto
  the slave trace space (orientation flips and face permutations automatic);
  `ScatteringSetup::periodic`. Convergence test: Bloch plane wave with rate p in 2D (one
  direction) and 3D (two directions).
- Curved elements (M4): second-order Gmsh files (6-node triangles, 10-node tetrahedra)
  become edge nodes; `mesh::disc` / `mesh::ball` generators with the boundary projected
  onto the circle / sphere and `mesh::curve_boundary` for any tagged boundary; the
  assemblers raise the quadrature degree on curved cells, `MaxwellForm::quadrature_order`
  overrides it per cell and PML cells use `pml_extra_quadrature_order`. Convergence test:
  Poisson on the disc and ball with full rates on curved meshes (rate capped at 2 on
  polygonal ones), Maxwell plane wave on the disc with rate p.
- `physics/postprocess.hpp` (M4): oriented `Surface`s of facets with quadrature through
  the cell geometry, `poynting_flux` of discrete / analytic / combined fields,
  `absorbed_power`, `plane_wave_intensity` and `cross_sections` (scattering, absorption,
  extinction) of a scattering solution; tests against analytic fluxes and the energy
  balance of a lossy scatterer.
- `physics/mie.hpp` (Mie series of the dielectric cylinder, H_z polarisation),
  `mesh::square_with_disc` (box with a curved circular inclusion and PML space) and
  convergence test #4: the FEM scattering width converges to the Mie value.
- `physics::FarField` (Stratton–Chu far-field pattern, radiated power and
  cross-section from a closed surface, 2D and 3D) and `physics/diffraction.hpp`
  (`fourier_coefficients`, `diffraction_efficiencies` of Bloch-periodic problems).
- `physics::PropagatingMode` (M4): waveguide modes of a 2D cross-section from the
  Nédélec / H1 (Lee–Sun–Cendes) pencil; `solvers::generalized_eigenpairs_near` (real
  nonsymmetric shift-invert Arnoldi for indefinite pencils); `assemble_h1` with a
  per-cell form factory. Convergence test #5: slab waveguide effective index with rate
  2p and exponential p-convergence.
- Convergence test #6: lamellar grating diffraction efficiencies (Bloch unit cell, PML,
  scattered-field formulation, Fourier coefficients above and below) against an RCWA
  with Li's rules written in the test.
- Examples `cavity_modes`, `mie_cylinder`, `slab_waveguide`, `lamellar_grating` as C++
  drivers (`HPFEM_BUILD_EXAMPLES`, on by default) with READMEs. M4 complete.
- `adaptivity::residual_estimate`: residual-based a-posteriori estimator for the
  curl–curl problem (element residual with curl curl, Gauss-law divergence residual,
  tangential-curl and normal-flux jumps, h/p weights, per-cell forms incl. PML),
  `physics::Scattering::estimate`; `adaptivity::dorfler_marking` / `maximum_marking`.
  Convergence test: effectivity index and rate of the estimate on a plane wave (2D/3D).
- Local h-refinement with hanging nodes (ADR-0006): `mesh::AdaptiveMesh` (red refinement
  tree, one-irregular closure by vertices and facets, leaf mesh with registered hanging
  edges / faces, tag and curved-geometry transfer, `RefinementStep`), `Mesh::set_hanging`
  and hanging queries, `mesh::extract` sub-meshes; `assembly::interpolate` (hierarchical
  interpolation on entity sets, now behind the Dirichlet functions),
  `assembly::hanging_constraints`, `assembly::prolongate`, `Constraints::append`; the
  DoF maps' minimum rule includes hanging children; `physics::Scattering` reduces by the
  constraints before imposing Dirichlet data; estimator and flux surfaces handle hanging
  facets. Convergence test: adaptive h-refinement on the L-shaped corner recovers the
  optimal rate N^(-p/2) where uniform refinement is limited to N^(-1/3).
- `adaptivity::p_refine`, `hp_refine` (h-step with inherited orders plus raised orders of
  p-marked cells) and `identity_step`; solutions transfer exactly across p- and hp-steps
  by `assembly::prolongate`. Convergence test: estimator-driven adaptive p-refinement on a
  plane wave converges like exp(-0.41 sqrt(N)).
- hp decision: `adaptivity::hp_decide_by_prediction` / `predict_indicators` (error
  prediction after Melenk–Wohlmuth, the default) and `adaptivity::hp_decide` /
  `coefficient_decay` (decay of the Dubiner coefficients, `fespace::DubinerBasis`,
  `fespace::jacobi`, order-dependent threshold calibrated on the corner singularity);
  `hp_refine` spreads p-refinement to lower-order facet neighbours. Convergence test #7:
  hp-adaptivity on the L-shaped corner, error ~ exp(-0.28 N^(1/3)), 6e-5 at 26 000 DoFs
  where h-adaptivity with p = 2 needs ~1e-3 at 12 600.
- Goal-oriented (dual-weighted residual) estimation: `physics::dwr_estimate` (adjoint on
  the p+1 space in the test space of the constrained problem, weight z − I_p z, signed
  cell contributions), `adaptivity::weighted_residual` (incl. natural boundary terms),
  `assembly::point_functional`, `physics::point_value_functional`,
  `physics::fourier_coefficient_functional`. `Constraints` without constraints no longer
  crash in `prolongation` / `reduced_index`. Convergence test: goal-driven refinement of
  a point value on the L-shape reaches 1.5e-5 at 6 800 DoFs where energy-driven
  refinement gives 1.3e-3, effectivity 0.5–0.9.
- Example `plasmonic_dimer` (two gold-like rods with a gap, scattered-field formulation
  with PML, seven hp steps from a 40 × 40 / p = 2 start, DWR estimate of the gap field,
  VTK output with orders, levels and indicators) and convergence test #7, second part:
  the manufactured plasmonic-wedge solution (complex corner exponent 0.573 − 0.015i) is
  resolved exponentially by the hp loop (b = 0.28, algebraic slope −2.0 against −0.29 for
  uniform refinement). `RefinementStep` now records multi-level chains (`path`,
  `old_reference`): the one-irregular closure may split a cell twice in one call. M5
  complete.
- MUMPS direct solver backend (`solvers::make_mumps`, `DirectSolverBackend`,
  `make_direct_solver`, `available_backends`; `solve_direct` and
  `ScatteringSetup::solver` take the backend, `kAuto` prefers MUMPS): option
  `HPFEM_ENABLE_MUMPS`, `cmake/FindMUMPS.cmake` (pkg-config `mumps-zso`, Debian
  `*_seq` libraries, plain installs), preset `mumps`, CI job on Ubuntu with
  `libmumps-seq-dev`; test executables get the MSYS2 DLL directory on `PATH`.
  ADR-0007, `docs/theory/solvers.md`.
- Static condensation of the interior DoFs (`assembly::StaticCondensation`,
  `assemble_maxwell_operator`, `assemble_h1` with a condensation argument): Schur
  complements per cell, identity rows for the interior DoFs so Dirichlet data and
  constraints apply unchanged, recovery after the solve; `Scattering::solve` condenses by
  default (`ScatteringSetup::condense`).
- OpenMP parallel assembly and estimation (`core/parallel.hpp`: `parallel_for`,
  `num_threads`, `set_num_threads`; per-thread triplet buffers, right-hand sides and
  quadrature caches in `assemble_maxwell`, `assemble_maxwell_operator`, `assemble_h1`,
  per-facet storage in `residual_estimate` / `weighted_residual`, mutex in
  `StaticCondensation`), option `HPFEM_ENABLE_OPENMP`, static libgomp on MinGW.
- Benchmark `bench_assembly_solve` (`HPFEM_BUILD_BENCHMARKS`): assembly, factorisation and
  solve times for (n, p) pairs, thread counts, condensation and solver backends as JSON
  lines; results in `benchmarks/results/`.
- Parameter sweeps: `physics::ScatteringOperator` (operator factorised once, solves for
  any incident field / current with new loads, condensed loads and Dirichlet values),
  `solve_many`, `plane_wave_sweep`; `assembly::DirichletElimination` (reusable
  elimination keeping the eliminated columns), `StaticCondensation::condense_load` /
  `recover(x, load)`, `Constraints::reduce_rhs`, `assemble_maxwell_load`;
  `solvers::ReducedBasis` (orthonormal snapshot basis, Galerkin projections, lift) for
  affine frequency sweeps. M6 complete apart from the optional MPI item.

### Fixed
- `solvers::gauged_curl_curl_eigenpairs` and `generalized_eigenpairs_near` scale the pencil
  to O(1) matrices internally: on SI meshes (mass entries ~ 1e-14, eigenvalues ~ 1e13)
  Spectra's absolute thresholds made the Lanczos iteration stop early with non-converged,
  run-to-run varying eigenvalues. Unit test: eigenvalues of the 1 µm box equal those of
  the unit box times 1e12 and are reproducible.
- MinGW builds link the GCC runtime (libstdc++, libgcc, winpthread) statically
  (`HPFEM_STATIC_RUNTIME`, default ON), so test executables no longer crash with
  `STATUS_ENTRYPOINT_NOT_FOUND` when an older `libstdc++-6.dll` (Git for Windows) is
  first on `PATH`.

## [0.1.0] — 2026-10-02
### Added
- Project scaffold: CMake presets, CI matrix, clang-format/tidy, pre-commit, devcontainer.
- `hpfem::version()`, core types/constants/error handling with tests.
- Python package skeleton (scikit-build-core + pybind11).
- Documentation site with theory pages (Maxwell, Nédélec, hp-adaptivity, error
  estimation, PML), architecture, roadmap and ADRs 0001–0005.
