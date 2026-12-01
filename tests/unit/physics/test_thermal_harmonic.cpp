// Time-harmonic heat conduction in physics::Thermal (RTT-Fusion #168): the complex amplitude θ of
// T = T̄ + Re(θ e^(−iωt)) solves −∇·(κ∇θ) − iω ρc θ = q̂. Reference cases independent of the
// solver: the thermal wave in a half space driven by a surface flux (Carslaw & Jaeger), a plate of
// finite thickness (sinh / cosh), two layers (the 1D solution of the layered half space as a small
// linear system), a small disc on a half space in the axisymmetric form (the point source
// P/(2πκR) e^(−σR)), ω = 0 as the steady problem, a complex temperature through the elasticity,
// and the setup validation. σ = (1 − i)/μ, μ = √(2κ/(ρc ω)) the diffusion length.
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include <Eigen/Dense>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hpfem/assembly/h1_forms.hpp"
#include "hpfem/core/error.hpp"
#include "hpfem/fespace/dof_map.hpp"
#include "hpfem/mesh/generators.hpp"
#include "hpfem/mesh/geometry.hpp"
#include "hpfem/mesh/point_location.hpp"
#include "hpfem/physics/elasticity.hpp"
#include "hpfem/physics/thermal.hpp"

using Catch::Approx;
using hpfem::Complex;
using hpfem::Index;
using hpfem::Point;
using hpfem::Real;
using hpfem::Vector;
using hpfem::fespace::DofMap;
using hpfem::mesh::Mesh;
using hpfem::mesh::rectangle;
using hpfem::physics::Thermal;
using hpfem::physics::ThermalSetup;
namespace box_tag = hpfem::mesh::box_tag;

namespace {

Complex amplitude_at(const DofMap<2>& h1, const Vector& t, const Point<2>& x) {
  const hpfem::mesh::PointLocator<2> locator(h1.mesh());
  const auto value = hpfem::assembly::evaluate_h1<2>(h1, t, locator, x);
  REQUIRE(value.has_value());
  return *value;
}

/// σ = (1 − i)/μ with μ = √(2κ/(ρc ω)).
Complex sigma_of(Real kappa, Real rho_c, Real omega) {
  return Complex{1.0, -1.0} / std::sqrt(2.0 * kappa / (rho_c * omega));
}

/// A strip [x0, x1] × [0, w] whose x-nodes are `xs`, facet tags of the rectangle (kXMin …), cell
/// tag 1 where x < `interface`, 2 beyond.
Mesh<2> strip(const std::vector<Real>& xs, Real w, Real interface) {
  std::vector<Point<2>> vertices;
  const auto n = static_cast<Index>(xs.size());
  for (const Real y : {0.0, w}) {
    for (const Real x : xs) vertices.emplace_back(x, y);
  }
  std::vector<std::array<Index, 3>> cells;
  std::vector<hpfem::mesh::Tag> tags;
  for (Index i = 0; i + 1 < n; ++i) {
    cells.push_back({i, i + 1, n + i + 1});
    cells.push_back({i, n + i + 1, n + i});
    const auto k = static_cast<std::size_t>(i);
    const hpfem::mesh::Tag tag = 0.5 * (xs[k] + xs[k + 1]) < interface ? 1 : 2;
    tags.push_back(tag);
    tags.push_back(tag);
  }
  Mesh<2> mesh(vertices, cells, tags);
  for (const Index f : mesh.boundary_facets()) {
    const auto& fv = mesh.facet_vertices(f);
    const Point<2> a = mesh.vertex(fv[0]);
    const Point<2> b = mesh.vertex(fv[1]);
    if (std::abs(a(0) - xs.front()) < 1e-12 && std::abs(b(0) - xs.front()) < 1e-12) {
      mesh.set_facet_tag(f, box_tag::kXMin);
    } else if (std::abs(a(0) - xs.back()) < 1e-12 && std::abs(b(0) - xs.back()) < 1e-12) {
      mesh.set_facet_tag(f, box_tag::kXMax);
    } else {
      mesh.set_facet_tag(f, box_tag::kYMin);
    }
  }
  return mesh;
}

std::vector<Real> uniform(Real x0, Real x1, Index n) {
  std::vector<Real> xs;
  for (Index i = 0; i <= n; ++i)
    xs.push_back(x0 + (x1 - x0) * static_cast<Real>(i) / static_cast<Real>(n));
  return xs;
}

}  // namespace

TEST_CASE("thermal wave in a half space driven by a surface flux", "[physics][thermal][harmonic]") {
  // −κθ'' − iωρc θ = 0, −κθ'(0) = q̂: θ(x) = q̂/(κσ) e^(−σx); |θ(0)| = q̂ μ/(κ√2), arg θ(0) = 45°.
  // μ = 1; the strip is cut at 12 μ with θ = 0 there (e^(−12)).
  constexpr Real kKappa = 2.0;
  constexpr Real kRhoC = 4.0;
  constexpr Real kOmega = 1.0;  // μ = √(2·2/4) = 1
  constexpr Real kFlux = 3.0;
  const Complex sigma = sigma_of(kKappa, kRhoC, kOmega);
  const Mesh<2> mesh = rectangle(48, 1, Point<2>(0.0, 0.0), Point<2>(12.0, 0.2));
  const DofMap<2> h1(mesh, 4);
  ThermalSetup setup;
  setup.background_conductivity = kKappa;
  setup.background_heat_capacity = kRhoC;
  setup.angular_frequency = kOmega;
  setup.heat_flux[box_tag::kXMin] = kFlux;
  setup.fixed_temperature = {{box_tag::kXMax, 0.0}};
  const Thermal<2> thermal(h1, setup);
  const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
  for (const Real x : {0.0, 0.5, 1.3, 3.0}) {
    const Complex exact = kFlux / (kKappa * sigma) * std::exp(-sigma * x);
    REQUIRE(std::abs(amplitude_at(h1, t, Point<2>(x, 0.1)) - exact) < 1e-5 * std::abs(exact));
  }
  const Complex surface = amplitude_at(h1, t, Point<2>(0.0, 0.1));
  REQUIRE(std::abs(surface) == Approx(kFlux * 1.0 / (kKappa * std::numbers::sqrt2)).epsilon(1e-5));
  REQUIRE(std::arg(surface) == Approx(std::numbers::pi / 4).epsilon(1e-5));
}

TEST_CASE("time-harmonic plate on a fixed temperature; omega = 0 is the steady problem",
          "[physics][thermal][harmonic]") {
  // flux q̂ at x = 0, θ = 0 at x = d: θ(x) = q̂ sinh(σ(d − x)) / (κσ cosh(σd))
  constexpr Real kKappa = 1.5;
  constexpr Real kRhoC = 3.0;
  constexpr Real kD = 1.2;
  constexpr Real kFlux = 2.0;
  const Mesh<2> mesh = rectangle(12, 1, Point<2>(0.0, 0.0), Point<2>(kD, 0.1));
  const DofMap<2> h1(mesh, 4);
  ThermalSetup setup;
  setup.background_conductivity = kKappa;
  setup.background_heat_capacity = kRhoC;
  setup.heat_flux[box_tag::kXMin] = kFlux;
  setup.fixed_temperature = {{box_tag::kXMax, 0.0}};
  for (const Real omega : {0.7, 5.0}) {
    setup.angular_frequency = omega;
    const Vector t = Thermal<2>(h1, setup).solve(Vector::Zero(h1.num_dofs()));
    const Complex sigma = sigma_of(kKappa, kRhoC, omega);
    for (const Real x : {0.0, 0.4, 1.0}) {
      const Complex exact =
          kFlux * std::sinh(sigma * (kD - x)) / (kKappa * sigma * std::cosh(sigma * kD));
      REQUIRE(std::abs(amplitude_at(h1, t, Point<2>(x, 0.05)) - exact) < 1e-7 * std::abs(exact));
    }
  }
  // ω = 0 with a heat capacity: the steady plate T = q (d − x)/κ, real
  setup.angular_frequency = 0.0;
  const Vector steady = Thermal<2>(h1, setup).solve(Vector::Zero(h1.num_dofs()));
  REQUIRE(std::abs(amplitude_at(h1, steady, Point<2>(0.0, 0.05)) - kFlux * kD / kKappa) < 1e-11);
  REQUIRE(steady.imag().cwiseAbs().maxCoeff() < 1e-12);
}

TEST_CASE("two layers: the thermal wave reflected at the interface",
          "[physics][thermal][harmonic]") {
  // layer 1 (κ1, ρc1) on 0 < x < d on a substrate 2; flux q̂ at x = 0. In 1D: θ1 = A e^(−σ1 x) +
  // B e^(σ1 x), θ2 = C e^(−σ2 (x − d)), with −κ1θ1'(0) = q̂ and θ, κθ' continuous at d – a 3×3
  // system (its reflection is that of the effusivities, (e1 − e2)/(e1 + e2), e = √(κ ρc)).
  constexpr Real kOmega = 2.0;
  constexpr Real kK1 = 0.5;
  constexpr Real kC1 = 2.0;
  constexpr Real kK2 = 4.0;
  constexpr Real kC2 = 1.0;
  constexpr Real kD = 0.6;
  constexpr Real kFlux = 1.0;
  const Complex s1 = sigma_of(kK1, kC1, kOmega);  // μ1 = 0.5
  const Complex s2 = sigma_of(kK2, kC2, kOmega);  // μ2 = 2
  Eigen::Matrix3cd a;
  Eigen::Vector3cd b;
  a << kK1 * s1, -kK1 * s1, 0.0,                    //
      std::exp(-s1 * kD), std::exp(s1 * kD), -1.0,  //
      -kK1 * s1 * std::exp(-s1 * kD), kK1 * s1 * std::exp(s1 * kD), kK2 * s2;
  b << kFlux, 0.0, 0.0;
  const Eigen::Vector3cd abc = a.partialPivLu().solve(b);
  const auto exact = [&](Real x) {
    return x < kD ? abc(0) * std::exp(-s1 * x) + abc(1) * std::exp(s1 * x)
                  : abc(2) * std::exp(-s2 * (x - kD));
  };
  std::vector<Real> xs = uniform(0.0, kD, 12);
  const std::vector<Real> deep = uniform(kD, 24.0, 96);
  xs.insert(xs.end(), deep.begin() + 1, deep.end());
  const Mesh<2> mesh = strip(xs, 0.1, kD);
  const DofMap<2> h1(mesh, 4);
  ThermalSetup setup;
  setup.conductivity = {{1, kK1}, {2, kK2}};
  setup.heat_capacity = {{1, kC1}, {2, kC2}};
  setup.angular_frequency = kOmega;
  setup.heat_flux[box_tag::kXMin] = kFlux;
  setup.fixed_temperature = {{box_tag::kXMax, 0.0}};
  const Thermal<2> thermal(h1, setup);
  REQUIRE(thermal.heat_capacity(0) == kC1);
  const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
  for (const Real x : {0.0, 0.3, kD, 1.5}) {
    REQUIRE(std::abs(amplitude_at(h1, t, Point<2>(x, 0.05)) - exact(x)) <
            1e-5 * std::abs(exact(0.0)));
  }
}

TEST_CASE("axisymmetric: a small heated disc on a half space is the point source",
          "[physics][thermal][harmonic][axisymmetric]") {
  // a disc of radius a = μ/20 carrying the power P on a half space: at R ≫ a on the surface
  // θ = P/(2πκR) e^(−σR) (the point source on a semi-infinite solid); here per radian P/(2π)
  constexpr Real kKappa = 1.0;
  constexpr Real kRhoC = 1.0;
  constexpr Real kOmega = 2.0;  // μ = 1
  constexpr Real kA = 0.05;
  constexpr Real kFlux = 1.0;
  constexpr Real kDomain = 14.0;
  const Complex sigma = sigma_of(kKappa, kRhoC, kOmega);
  std::vector<Real> r = uniform(0.0, kA, 4);
  for (Real step = kA / 4; r.back() < kDomain;) {
    step = std::min(step * 1.25, 0.2);
    r.push_back(std::min(r.back() + step, kDomain));
  }
  std::vector<Real> z;
  for (const Real ri : r) z.push_back(-ri);
  std::reverse(z.begin(), z.end());
  std::vector<Point<2>> vertices;
  const auto nr = static_cast<Index>(r.size());
  for (const Real zj : z) {
    for (const Real ri : r) vertices.emplace_back(ri, zj);
  }
  std::vector<std::array<Index, 3>> cells;
  for (Index j = 0; j + 1 < static_cast<Index>(z.size()); ++j) {
    for (Index i = 0; i + 1 < nr; ++i) {
      const Index v = j * nr + i;
      cells.push_back({v, v + 1, v + nr + 1});
      cells.push_back({v, v + nr + 1, v + nr});
    }
  }
  Mesh<2> mesh(vertices, cells);
  constexpr hpfem::mesh::Tag kDisc = 21;
  constexpr hpfem::mesh::Tag kFar = 23;
  for (const Index f : mesh.boundary_facets()) {
    const auto& fv = mesh.facet_vertices(f);
    const Point<2> m = 0.5 * (mesh.vertex(fv[0]) + mesh.vertex(fv[1]));
    if (std::abs(m(1)) < 1e-12) {
      mesh.set_facet_tag(f, m(0) < kA ? kDisc : 22);
    } else if (std::abs(m(0)) > 1e-12) {
      mesh.set_facet_tag(f, kFar);
    }
  }
  const DofMap<2> h1(mesh, 3);
  ThermalSetup setup;
  setup.axisymmetric = true;
  setup.background_conductivity = kKappa;
  setup.background_heat_capacity = kRhoC;
  setup.angular_frequency = kOmega;
  setup.heat_flux[kDisc] = kFlux;
  setup.fixed_temperature = {{kFar, 0.0}};
  const Thermal<2> thermal(h1, setup);
  const Real power = 2 * std::numbers::pi * thermal.total_boundary_power();
  REQUIRE(power == Approx(kFlux * std::numbers::pi * kA * kA).epsilon(1e-12));
  const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
  for (const Real big_r : {0.5, 1.0, 2.0}) {
    const Complex exact =
        power / (2 * std::numbers::pi * kKappa * big_r) * std::exp(-sigma * big_r);
    REQUIRE(std::abs(amplitude_at(h1, t, Point<2>(big_r, 0.0)) - exact) < 1e-2 * std::abs(exact));
  }
}

TEST_CASE("a complex temperature amplitude through the elasticity: free expansion",
          "[physics][thermal][harmonic][elasticity]") {
  // a uniform complex amplitude θ: u = α θ x, linear in θ (real and imaginary part at once)
  constexpr Real kAlpha = 1e-5;
  const Complex theta{3.0, -4.0};
  const Mesh<2> mesh = rectangle(2, 2, Point<2>(0.0, 0.0), Point<2>(1.0, 1.0));
  const DofMap<2> h1(mesh, 1);
  hpfem::physics::ElasticitySetup<2> setup;
  setup.background = {70e9, 0.33};
  setup.axisymmetric = true;
  setup.axis_tag = box_tag::kXMin;
  setup.remove_rigid_modes = true;
  setup.temperature = Vector::Zero(h1.num_dofs());
  setup.temperature.head(mesh.num_vertices()).setConstant(theta);
  setup.background_expansion = kAlpha;
  const hpfem::physics::Elasticity<2> problem(h1, setup);
  const Vector u = problem.solve();
  // u_z up to the rigid translation along z the free body leaves open: against cell 0's point
  const Point<2> xi(0.3, 0.3);
  const auto g0 = hpfem::mesh::cell_geometry(mesh, 0)->evaluate(xi);
  const auto d0 = problem.displacement(u, 0, xi);
  Real err = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const auto g = hpfem::mesh::cell_geometry(mesh, c)->evaluate(xi);
    const auto d = problem.displacement(u, c, xi);
    err = std::max({err, std::abs(d(0) - kAlpha * theta * g.x(0)),
                    std::abs(d(1) - d0(1) - kAlpha * theta * (g.x(1) - g0.x(1)))});
  }
  REQUIRE(err < 1e-9 * kAlpha * std::abs(theta));
}

TEST_CASE("time-harmonic setup validation", "[physics][thermal][harmonic]") {
  const Mesh<2> mesh = rectangle(2, 2);
  const DofMap<2> h1(mesh, 1);
  ThermalSetup bad;
  bad.angular_frequency = 1.0;  // no heat capacity
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
  bad.background_heat_capacity = 1.0;
  REQUIRE_NOTHROW(Thermal<2>(h1, bad));
  bad.angular_frequency = -1.0;
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
  bad.angular_frequency = 1.0;
  bad.heat_capacity[0] = -2.0;
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
}
