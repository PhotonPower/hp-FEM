#pragma once
/// @file thermal.hpp
/// Steady heat conduction driven by the absorbed optical power (first multiphysics step):
/// the absorbed power density @f$ q = \tfrac{\omega\varepsilon_0}{2}\,\mathrm{Im}(\varepsilon_r)
/// |E|^2 @f$ [W/m³] of a time-harmonic field (convention exp(−iωt), lossy media have
/// Im εr > 0) is interpolated into the H1 space on the same mesh and drives
/// @f$ -\nabla\cdot(\kappa\nabla T) = q @f$ with the thermal conductivity κ [W/(m K)] per
/// material tag, fixed temperatures on tagged facets (Dirichlet), a heat flux into the body and a
/// convective transfer on tagged facets, @f$ \kappa\,\partial T/\partial n = q_s - h (T -
/// T_\infty) @f$ with n the outward normal (q_s: heat into the body; Neumann / Robin), adiabatic
/// walls elsewhere (natural). Axisymmetric problems (Dim = 2) live on the meridian (x = r ≥ 0, y =
/// z) with the weight r: powers and loads are per radian. Time-harmonic heating (RTT-Fusion #168):
/// with T = T̄ + Re(θ e^(−iωt)) the complex amplitude θ solves −∇·(κ∇θ) − iω ρc θ = q̂ with the same
/// boundary terms (`ThermalSetup::angular_frequency`, `heat_capacity`); ω = 0 is the steady
/// problem. SI units: T in K. See docs/theory/multiphysics.md.
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "hpfem/assembly/h1_forms.hpp"
#include "hpfem/core/types.hpp"
#include "hpfem/fespace/dof_map.hpp"
#include "hpfem/materials/material.hpp"
#include "hpfem/mesh/mesh.hpp"
#include "hpfem/physics/grid_field.hpp"
#include "hpfem/solvers/linear_solver.hpp"

namespace hpfem::physics {

/// Absorbed power density of the discrete field `e_h` (coefficients on `dofs`) as the
/// hierarchical interpolant on the H1 map `h1` of the same mesh: per cell
/// @f$ q = \tfrac{\omega\varepsilon_0}{2}\,\mathrm{Im}(\varepsilon_r)\,|E_h|^2 @f$ with the
/// material of the cell. Lossless cells contribute zero; the interpolant is discontinuous
/// in its derivative at material interfaces, as the density is.
/// @throws InvalidArgument if the maps live on different meshes or `e_h` does not match.
template <int Dim>
[[nodiscard]] Vector absorbed_power_density(const fespace::NedelecDofMap<Dim>& dofs,
                                            const Vector& e_h, Real omega,
                                            const materials::MaterialMap& materials,
                                            const fespace::DofMap<Dim>& h1);

/// Load vector of the absorbed power on the H1 map, @f$ b_i = \int \phi_i\, q @f$ with the
/// density evaluated cell by cell at the quadrature points (exact for the polynomial
/// @f$ |E_h|^2 @f$ on affine cells, discontinuities at material interfaces kept); the sum of
/// its vertex entries (the constant 1 of the hierarchical basis) is the absorbed power. The
/// right-hand side of `Thermal::solve_load`.
/// @throws InvalidArgument if the maps live on different meshes or `e_h` does not match.
template <int Dim>
[[nodiscard]] Vector absorbed_power_load(const fespace::NedelecDofMap<Dim>& dofs, const Vector& e_h,
                                         Real omega, const materials::MaterialMap& materials,
                                         const fespace::DofMap<Dim>& h1, int extra_order = 2);

/// Description of the heat-conduction problem.
struct ThermalSetup {
  Real background_conductivity = 1.0;      ///< κ [W/(m K)] of untagged / unlisted cells
  std::map<mesh::Tag, Real> conductivity;  ///< κ by cell tag
  std::vector<std::pair<mesh::Tag, Real>> fixed_temperature;  ///< facet tag → T [K]
  /// Heat flux into the body q_s [W/m²] by boundary facet tag (an absorbed irradiance; a flux
  /// that varies along the facets: `Thermal::flux_load`).
  std::map<mesh::Tag, Real> heat_flux;
  /// Convective transfer by boundary facet tag → (h [W/(m² K)], T∞ [K]): the flux
  /// −h (T − T∞) into the body. With h > 0 the problem needs no fixed temperature.
  std::map<mesh::Tag, std::pair<Real, Real>> convection;
  /// Axisymmetric heat conduction (Dim = 2): the mesh is the meridian x = r ≥ 0, y = z, the
  /// forms carry the weight r, sources, loads and powers are per radian (×2π for the body).
  /// On the axis the natural condition ∂T/∂r = 0 holds; `axis_tag` (facets on r = 0) is only
  /// checked.
  bool axisymmetric = false;
  mesh::Tag axis_tag = mesh::kNoTag;  ///< facets on the axis r = 0 (axisymmetric)
  /// Angular frequency ω [rad/s] of a time-harmonic heating (convention e^(−iωt)): the solution
  /// is the complex amplitude θ of T = T̄ + Re(θ e^(−iωt)), the system K − iω C + H with the heat
  /// capacity matrix C; 0 (default) is the steady problem.
  Real angular_frequency = 0;
  /// Volumetric heat capacity ρc [J/(m³ K)] of untagged / unlisted cells (needed for ω > 0).
  Real background_heat_capacity = 0;
  std::map<mesh::Tag, Real> heat_capacity;  ///< ρc by cell tag
  solvers::DirectSolverBackend solver = solvers::DirectSolverBackend::kAuto;
  int extra_quadrature_order = 2;
};

/// Assembles and solves the steady heat equation on an H1 space (hanging-node meshes
/// supported through the H1 constraints).
template <int Dim>
class Thermal {
 public:
  /// @throws InvalidArgument for a non-positive conductivity, a negative or non-finite
  ///         transfer coefficient, a non-finite flux or ambient temperature, a flux, convection or
  ///         axis tag that no boundary facet carries, an axisymmetric problem in 3D, an
  ///         axisymmetric mesh with r < 0 or axis facets off r = 0, a negative or non-finite
  ///         frequency, a negative heat capacity, or ω > 0 with a cell that has no positive heat
  ///         capacity.
  Thermal(const fespace::DofMap<Dim>& dofs, ThermalSetup setup);
  /// True for the axisymmetric problem (Dim = 2 and `ThermalSetup::axisymmetric`).
  [[nodiscard]] bool axisymmetric() const noexcept { return Dim == 2 && setup_.axisymmetric; }
  [[nodiscard]] const fespace::DofMap<Dim>& dofs() const noexcept { return *dofs_; }
  [[nodiscard]] const ThermalSetup& setup() const noexcept { return setup_; }
  /// κ of a cell.
  [[nodiscard]] Real conductivity(Index cell) const;
  /// ρc of a cell.
  [[nodiscard]] Real heat_capacity(Index cell) const;
  /// Stiffness @f$ K_{ij} = \int\kappa\nabla\phi_i\cdot\nabla\phi_j @f$ and mass
  /// @f$ M_{ij} = \int\phi_i\phi_j @f$ of the space.
  /// (Axisymmetric: both with the weight r.) The stiffness excludes the convection.
  [[nodiscard]] SparseMatrix stiffness() const;
  [[nodiscard]] SparseMatrix mass() const;
  /// Heat capacity matrix @f$ C_{ij} = \int\rho c\,\phi_i\phi_j @f$ (axisymmetric: with r).
  [[nodiscard]] SparseMatrix capacity_matrix() const;
  /// Convection matrix @f$ H_{ij} = \int_{\Gamma_R} h\,\phi_i\phi_j @f$ over the facets of
  /// `ThermalSetup::convection` (axisymmetric: r ds).
  [[nodiscard]] SparseMatrix convection_matrix() const;
  /// Load of the setup's boundary terms, @f$ b_i = \int_{\Gamma_N} q_s\phi_i +
  /// \int_{\Gamma_R} h T_\infty\phi_i @f$ (axisymmetric: r ds).
  [[nodiscard]] Vector boundary_load() const;
  /// Load @f$ b_i = \int_{\Gamma} q_s(x)\,\phi_i @f$ of a heat flux q_s(x) [W/m²] into the
  /// body on the facets with `tag` (axisymmetric: r ds), e.g. an absorbed irradiance; add it to
  /// the load of `solve_load`. The sum of its vertex entries is the power it brings [W] (3D),
  /// [W/m] (2D), [W/rad] (axisymmetric).
  /// @throws InvalidArgument if no boundary facet carries `tag`.
  [[nodiscard]] Vector flux_load(mesh::Tag tag,
                                 const std::function<Real(const Point<Dim>&)>& heat_flux) const;
  /// As above for a flux sampled on a regular grid (interpolated linearly, metres).
  [[nodiscard]] Vector flux_load(mesh::Tag tag, const GridField<Dim>& heat_flux) const;
  /// Power of the setup's heat fluxes @f$ \int_{\Gamma_N} q_s @f$ [W] (3D), [W/m] (2D),
  /// [W/rad] (axisymmetric).
  [[nodiscard]] Real total_boundary_power() const;
  /// Temperature coefficients for the source coefficients `q` on the same map: solves
  /// @f$ (K - i\omega C + H) T = M q + b_\Gamma @f$ (`boundary_load`; C only for ω > 0, then T
  /// and the sources are complex amplitudes) with the fixed temperatures eliminated.
  /// @throws InvalidArgument if `q` does not match the map.
  [[nodiscard]] Vector solve(const Vector& q) const;
  /// Temperature for an assembled load @f$ b_i = \int\phi_i q @f$ (`absorbed_power_load`,
  /// `flux_load`), plus the setup's boundary terms (`boundary_load`, `convection_matrix`).
  [[nodiscard]] Vector solve_load(const Vector& load) const;
  /// Total heat input @f$ \int q @f$ [W] (3D), [W/m] (2D) or [W/rad] (axisymmetric) of source
  /// coefficients `q` (the mass matrix against the coefficients of the constant 1).
  [[nodiscard]] Real total_power(const Vector& q) const;

 private:
  /// ds of a surface point: its weight, times r when axisymmetric.
  [[nodiscard]] Real surface_measure(Real weight, const Point<Dim>& x) const;
  /// Order of the surface rules: 2 p_max plus the extra order (plus 1 for the weight r).
  [[nodiscard]] int surface_order() const;
  const fespace::DofMap<Dim>* dofs_;
  ThermalSetup setup_;
};

extern template Vector absorbed_power_density<2>(const fespace::NedelecDofMap<2>&, const Vector&,
                                                 Real, const materials::MaterialMap&,
                                                 const fespace::DofMap<2>&);
extern template Vector absorbed_power_density<3>(const fespace::NedelecDofMap<3>&, const Vector&,
                                                 Real, const materials::MaterialMap&,
                                                 const fespace::DofMap<3>&);
extern template Vector absorbed_power_load<2>(const fespace::NedelecDofMap<2>&, const Vector&, Real,
                                              const materials::MaterialMap&,
                                              const fespace::DofMap<2>&, int);
extern template Vector absorbed_power_load<3>(const fespace::NedelecDofMap<3>&, const Vector&, Real,
                                              const materials::MaterialMap&,
                                              const fespace::DofMap<3>&, int);
extern template class Thermal<2>;
extern template class Thermal<3>;

}  // namespace hpfem::physics
