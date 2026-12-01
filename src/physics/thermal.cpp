#include "hpfem/physics/thermal.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <vector>

#include <Eigen/SparseCore>
#include <fmt/format.h>

#include "hpfem/assembly/dirichlet.hpp"
#include "hpfem/assembly/hanging_constraints.hpp"
#include "hpfem/assembly/interpolation.hpp"
#include "hpfem/assembly/maxwell_forms.hpp"
#include "hpfem/core/constants.hpp"
#include "hpfem/core/error.hpp"
#include "hpfem/core/log.hpp"
#include "hpfem/fespace/constraints.hpp"
#include "hpfem/fespace/h1_basis.hpp"
#include "hpfem/physics/postprocess.hpp"

namespace hpfem::physics {

template <int Dim>
Vector absorbed_power_density(const fespace::NedelecDofMap<Dim>& dofs, const Vector& e_h,
                              Real omega, const materials::MaterialMap& materials,
                              const fespace::DofMap<Dim>& h1) {
  if (&dofs.mesh() != &h1.mesh()) {
    throw InvalidArgument("absorbed_power_density: the H1 map must live on the field's mesh");
  }
  if (e_h.size() != dofs.num_dofs()) {
    throw InvalidArgument(fmt::format("absorbed_power_density: {} coefficients for {} DoFs",
                                      e_h.size(), dofs.num_dofs()));
  }
  const auto& mesh = dofs.mesh();
  const Real factor = 0.5 * omega * constants::eps0;
  return assembly::interpolate<Dim>(
      h1, [&](Index cell, const Point<Dim>& xi, const Point<Dim>&) -> Complex {
        const materials::Material& material = materials.of_cell(mesh, cell);
        if (materials::is_lossless(material)) return 0.0;
        const auto e = assembly::evaluate_hcurl<Dim>(dofs, e_h, cell, xi);
        return Complex{factor * materials::loss_density<Dim>(material, e), 0.0};
      });
}

template <int Dim>
Vector absorbed_power_load(const fespace::NedelecDofMap<Dim>& dofs, const Vector& e_h, Real omega,
                           const materials::MaterialMap& materials, const fespace::DofMap<Dim>& h1,
                           int extra_order) {
  if (&dofs.mesh() != &h1.mesh()) {
    throw InvalidArgument("absorbed_power_load: the H1 map must live on the field's mesh");
  }
  if (e_h.size() != dofs.num_dofs()) {
    throw InvalidArgument(fmt::format("absorbed_power_load: {} coefficients for {} DoFs",
                                      e_h.size(), dofs.num_dofs()));
  }
  const auto& mesh = dofs.mesh();
  const Real factor = 0.5 * omega * constants::eps0;
  return assembly::assemble_h1<Dim>(
             h1,
             [&](Index cell) {
               assembly::ScalarForm<Dim> form;
               const materials::Material& material = materials.of_cell(mesh, cell);
               if (!materials::is_lossless(material)) {
                 form.source_reference = [&dofs, &e_h, cell, &material, factor](
                                             const Point<Dim>& xi, const Point<Dim>&) {
                   return Complex{
                       factor * materials::loss_density<Dim>(
                                    material, assembly::evaluate_hcurl<Dim>(dofs, e_h, cell, xi)),
                       0.0};
                 };
               }
               return form;
             },
             extra_order)
      .rhs;
}

template <int Dim>
Thermal<Dim>::Thermal(const fespace::DofMap<Dim>& dofs, ThermalSetup setup)
    : dofs_(&dofs), setup_(std::move(setup)) {
  if (!(setup_.background_conductivity > 0)) {
    throw InvalidArgument("Thermal: the background conductivity must be positive");
  }
  for (const auto& [tag, kappa] : setup_.conductivity) {
    if (!(kappa > 0)) {
      throw InvalidArgument(fmt::format("Thermal: conductivity of tag {} must be positive", tag));
    }
  }
  const auto& mesh = dofs_->mesh();
  if (!std::isfinite(setup_.angular_frequency) || setup_.angular_frequency < 0) {
    throw InvalidArgument("Thermal: the angular frequency must be finite and non-negative");
  }
  if (!(setup_.background_heat_capacity >= 0) || !std::isfinite(setup_.background_heat_capacity)) {
    throw InvalidArgument("Thermal: the background heat capacity must be non-negative");
  }
  for (const auto& [tag, rho_c] : setup_.heat_capacity) {
    if (!(rho_c >= 0) || !std::isfinite(rho_c)) {
      throw InvalidArgument(
          fmt::format("Thermal: heat capacity of tag {} must be non-negative", tag));
    }
  }
  if (setup_.angular_frequency > 0) {
    for (Index cell = 0; cell < mesh.num_cells(); ++cell) {
      if (!(heat_capacity(cell) > 0)) {
        throw InvalidArgument(fmt::format(
            "Thermal: time-harmonic heating needs a heat capacity rho c > 0 for cell {} (tag {})",
            cell, mesh.cell_tag(cell)));
      }
    }
  }
  std::set<mesh::Tag> on_boundary;
  for (const Index f : mesh.boundary_facets()) on_boundary.insert(mesh.facet_tag(f));
  const auto require_boundary = [&](mesh::Tag tag, const char* what) {
    if (!on_boundary.contains(tag)) {
      throw InvalidArgument(
          fmt::format("Thermal: no boundary facet carries the {} tag {}", what, tag));
    }
  };
  for (const auto& [tag, q] : setup_.heat_flux) {
    require_boundary(tag, "heat flux");
    if (!std::isfinite(q)) {
      throw InvalidArgument(fmt::format("Thermal: heat flux of tag {} is not finite", tag));
    }
  }
  for (const auto& [tag, transfer] : setup_.convection) {
    require_boundary(tag, "convection");
    if (!std::isfinite(transfer.first) || transfer.first < 0 || !std::isfinite(transfer.second)) {
      throw InvalidArgument(fmt::format(
          "Thermal: convection of tag {} needs h >= 0 and a finite ambient temperature", tag));
    }
  }
  if (setup_.axisymmetric) {
    if constexpr (Dim != 2) {
      throw InvalidArgument("Thermal: an axisymmetric problem lives on a 2D meridian");
    } else {
      Real extent = 0;
      for (Index v = 0; v < mesh.num_vertices(); ++v) {
        extent = std::max(extent, mesh.vertex(v).cwiseAbs().maxCoeff());
      }
      const Real tolerance = 1e-12 * std::max(extent, Real{1e-300});
      for (Index v = 0; v < mesh.num_vertices(); ++v) {
        if (mesh.vertex(v)(0) < -tolerance) {
          throw InvalidArgument(
              fmt::format("Thermal: axisymmetric meridian has vertex {} at r = {:.3g} < 0", v,
                          mesh.vertex(v)(0)));
        }
      }
      if (setup_.axis_tag != mesh::kNoTag) {
        require_boundary(setup_.axis_tag, "axis");
        for (const Index f : mesh.boundary_facets()) {
          if (mesh.facet_tag(f) != setup_.axis_tag) continue;
          for (const Index v : mesh.facet_vertices(f)) {
            if (std::abs(mesh.vertex(v)(0)) > tolerance) {
              throw InvalidArgument(fmt::format("Thermal: axis facet {} has a vertex at r = {:.3g}",
                                                f, mesh.vertex(v)(0)));
            }
          }
        }
      }
    }
  }
}

template <int Dim>
Real Thermal<Dim>::heat_capacity(Index cell) const {
  const auto it = setup_.heat_capacity.find(dofs_->mesh().cell_tag(cell));
  return it == setup_.heat_capacity.end() ? setup_.background_heat_capacity : it->second;
}

template <int Dim>
SparseMatrix Thermal<Dim>::capacity_matrix() const {
  return assembly::assemble_h1<Dim>(
             *dofs_,
             [this](Index cell) {
               assembly::ScalarForm<Dim> form;
               const Real rho_c = heat_capacity(cell);
               if (axisymmetric()) {
                 form.reaction = [rho_c](const Point<Dim>& x) {
                   return Complex{rho_c * x(0), 0.0};
                 };
               } else {
                 form.reaction = [rho_c](const Point<Dim>&) { return Complex{rho_c, 0.0}; };
               }
               return form;
             },
             setup_.extra_quadrature_order + (axisymmetric() ? 1 : 0))
      .matrix;
}

template <int Dim>
Real Thermal<Dim>::surface_measure(Real weight, const Point<Dim>& x) const {
  return weight * (axisymmetric() ? x(0) : Real{1});  // ds → r ds
}

template <int Dim>
int Thermal<Dim>::surface_order() const {
  const auto& mesh = dofs_->mesh();
  int p_max = 1;
  for (Index c = 0; c < mesh.num_cells(); ++c) p_max = std::max(p_max, dofs_->cell_order(c));
  return 2 * p_max + setup_.extra_quadrature_order + (axisymmetric() ? 1 : 0);
}

template <int Dim>
Vector Thermal<Dim>::flux_load(mesh::Tag tag,
                               const std::function<Real(const Point<Dim>&)>& heat_flux) const {
  const auto& mesh = dofs_->mesh();
  const Surface<Dim> surface = Surface<Dim>::boundary(mesh, tag);
  if (surface.facets.empty()) {
    throw InvalidArgument(fmt::format("Thermal::flux_load: no boundary facet carries tag {}", tag));
  }
  Vector load = Vector::Zero(dofs_->num_dofs());
  for (const SurfacePoint<Dim>& sp : surface_quadrature<Dim>(mesh, surface, surface_order())) {
    const fespace::H1Basis<Dim> basis(dofs_->cell_layout(sp.cell));
    const Index n = basis.size();
    std::vector<Real> values(as_size(n));
    std::vector<Point<Dim>> gradients(as_size(n));
    basis.evaluate(sp.xi, values, gradients);
    const Real w = surface_measure(sp.weight, sp.x) * heat_flux(sp.x);
    const auto ids = dofs_->cell_dofs(sp.cell);
    for (Index a = 0; a < n; ++a) load(ids[as_size(a)]) += w * values[as_size(a)];
  }
  return load;
}

template <int Dim>
Vector Thermal<Dim>::flux_load(mesh::Tag tag, const GridField<Dim>& heat_flux) const {
  return flux_load(tag, [&heat_flux](const Point<Dim>& x) { return heat_flux(x); });
}

template <int Dim>
Vector Thermal<Dim>::boundary_load() const {
  Vector load = Vector::Zero(dofs_->num_dofs());
  for (const auto& [tag, q] : setup_.heat_flux) {
    const Real value = q;
    load += flux_load(tag, [value](const Point<Dim>&) { return value; });
  }
  for (const auto& [tag, transfer] : setup_.convection) {
    const Real value = transfer.first * transfer.second;  // h T∞
    if (value != 0) load += flux_load(tag, [value](const Point<Dim>&) { return value; });
  }
  return load;
}

template <int Dim>
SparseMatrix Thermal<Dim>::convection_matrix() const {
  const auto& mesh = dofs_->mesh();
  std::vector<Eigen::Triplet<Complex>> entries;
  for (const auto& [tag, transfer] : setup_.convection) {
    const Real h = transfer.first;
    if (h == 0) continue;
    const Surface<Dim> surface = Surface<Dim>::boundary(mesh, tag);
    for (const SurfacePoint<Dim>& sp : surface_quadrature<Dim>(mesh, surface, surface_order())) {
      const fespace::H1Basis<Dim> basis(dofs_->cell_layout(sp.cell));
      const Index n = basis.size();
      std::vector<Real> values(as_size(n));
      std::vector<Point<Dim>> gradients(as_size(n));
      basis.evaluate(sp.xi, values, gradients);
      const Real w = h * surface_measure(sp.weight, sp.x);
      const auto ids = dofs_->cell_dofs(sp.cell);
      for (Index a = 0; a < n; ++a) {
        for (Index b = 0; b < n; ++b) {
          const Real v = w * values[as_size(a)] * values[as_size(b)];
          if (v != 0) entries.emplace_back(ids[as_size(a)], ids[as_size(b)], Complex{v, 0.0});
        }
      }
    }
  }
  SparseMatrix out(dofs_->num_dofs(), dofs_->num_dofs());
  out.setFromTriplets(entries.begin(), entries.end());
  return out;
}

template <int Dim>
Real Thermal<Dim>::total_boundary_power() const {
  Real power = 0;
  for (const auto& [tag, q] : setup_.heat_flux) {
    const Real value = q;
    const Vector load = flux_load(tag, [value](const Point<Dim>&) { return value; });
    power += load.head(dofs_->mesh().num_vertices()).real().sum();
  }
  return power;
}

template <int Dim>
Real Thermal<Dim>::conductivity(Index cell) const {
  const auto it = setup_.conductivity.find(dofs_->mesh().cell_tag(cell));
  return it == setup_.conductivity.end() ? setup_.background_conductivity : it->second;
}

template <int Dim>
SparseMatrix Thermal<Dim>::stiffness() const {
  return assembly::assemble_h1<Dim>(
             *dofs_,
             [this](Index cell) {
               assembly::ScalarForm<Dim> form;
               const Real kappa = conductivity(cell);
               if (axisymmetric()) {
                 form.diffusion = [kappa](const Point<Dim>& x) {
                   return Complex{kappa * x(0), 0.0};
                 };
               } else {
                 form.diffusion = [kappa](const Point<Dim>&) { return Complex{kappa, 0.0}; };
               }
               return form;
             },
             setup_.extra_quadrature_order + (axisymmetric() ? 1 : 0))
      .matrix;
}

template <int Dim>
SparseMatrix Thermal<Dim>::mass() const {
  assembly::ScalarForm<Dim> form;
  if (axisymmetric()) {
    form.reaction = [](const Point<Dim>& x) { return Complex{x(0), 0.0}; };
  } else {
    form.reaction = [](const Point<Dim>&) { return Complex{1.0, 0.0}; };
  }
  return assembly::assemble_h1<Dim>(*dofs_, form,
                                    setup_.extra_quadrature_order + (axisymmetric() ? 1 : 0))
      .matrix;
}

template <int Dim>
Real Thermal<Dim>::total_power(const Vector& q) const {
  if (q.size() != dofs_->num_dofs()) {
    throw InvalidArgument(
        fmt::format("Thermal: {} source coefficients for {} DoFs", q.size(), dofs_->num_dofs()));
  }
  // the constant 1 has coefficient 1 on the vertex functions and 0 on the bubbles
  Vector one = Vector::Zero(q.size());
  one.head(dofs_->mesh().num_vertices()).setOnes();
  return (one.transpose() * (mass() * q))(0).real();
}

template <int Dim>
Vector Thermal<Dim>::solve(const Vector& q) const {
  if (q.size() != dofs_->num_dofs()) {
    throw InvalidArgument(
        fmt::format("Thermal: {} source coefficients for {} DoFs", q.size(), dofs_->num_dofs()));
  }
  return solve_load(mass() * q);
}

template <int Dim>
Vector Thermal<Dim>::solve_load(const Vector& load) const {
  if (load.size() != dofs_->num_dofs()) {
    throw InvalidArgument(
        fmt::format("Thermal: {} load entries for {} DoFs", load.size(), dofs_->num_dofs()));
  }
  const auto& mesh = dofs_->mesh();
  SparseMatrix k = stiffness();
  Vector rhs = load;
  if (!setup_.convection.empty()) k += convection_matrix();
  if (setup_.angular_frequency > 0) {
    k -= Complex{0.0, setup_.angular_frequency} * capacity_matrix();  // e^(−iωt): −iω ρc θ
  }
  if (!setup_.heat_flux.empty() || !setup_.convection.empty()) rhs += boundary_load();
  // fixed temperatures on the tagged facets
  std::vector<assembly::DirichletData> parts;
  for (const auto& [tag, temperature] : setup_.fixed_temperature) {
    const Real value = temperature;
    parts.push_back(assembly::dirichlet_values<Dim>(
        *dofs_, tag, [value](const Point<Dim>&) { return Complex{value, 0.0}; }));
  }
  const assembly::DirichletData dirichlet = assembly::merge_dirichlet(parts);
  std::optional<fespace::Constraints> constraints;
  if (!mesh.is_conforming()) {
    constraints = assembly::hanging_constraints(*dofs_);
    auto reduced = constraints->reduce(k, rhs);
    k = std::move(reduced.first);
    rhs = std::move(reduced.second);
    assembly::DirichletData on_free;
    for (Index i = 0; i < dirichlet.size(); ++i) {
      const Index dof = dirichlet.dofs[as_size(i)];
      if (constraints->is_constrained(dof)) continue;
      on_free.dofs.push_back(constraints->reduced_index(dof));
      on_free.values.conservativeResize(on_free.values.size() + 1);
      on_free.values(on_free.values.size() - 1) = dirichlet.values(i);
    }
    assembly::apply_dirichlet(k, rhs, on_free);
  } else {
    assembly::apply_dirichlet(k, rhs, dirichlet);
  }
  Vector t = solvers::solve_direct(k, rhs, setup_.solver, solvers::Symmetry::kDetect);
  if (constraints) t = constraints->expand(t);
  if (setup_.angular_frequency > 0) {
    log().info("Thermal<{}>: {} DoFs, {} fixed, omega {:.4g} rad/s, |theta| <= {:.4g} K", Dim,
               dofs_->num_dofs(), dirichlet.size(), setup_.angular_frequency,
               t.cwiseAbs().maxCoeff());
  } else {
    log().info("Thermal<{}>: {} DoFs, {} fixed, T in [{:.4g}, {:.4g}] K", Dim, dofs_->num_dofs(),
               dirichlet.size(), t.real().minCoeff(), t.real().maxCoeff());
  }
  return t;
}

template Vector absorbed_power_density<2>(const fespace::NedelecDofMap<2>&, const Vector&, Real,
                                          const materials::MaterialMap&, const fespace::DofMap<2>&);
template Vector absorbed_power_density<3>(const fespace::NedelecDofMap<3>&, const Vector&, Real,
                                          const materials::MaterialMap&, const fespace::DofMap<3>&);
template Vector absorbed_power_load<2>(const fespace::NedelecDofMap<2>&, const Vector&, Real,
                                       const materials::MaterialMap&, const fespace::DofMap<2>&,
                                       int);
template Vector absorbed_power_load<3>(const fespace::NedelecDofMap<3>&, const Vector&, Real,
                                       const materials::MaterialMap&, const fespace::DofMap<3>&,
                                       int);
template class Thermal<2>;
template class Thermal<3>;

}  // namespace hpfem::physics
