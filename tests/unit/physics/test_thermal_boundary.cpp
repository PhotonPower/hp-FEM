// Heat flux and convection on the boundary of physics::Thermal and axisymmetric heat conduction
// (RTT-Fusion #166, #167): a strip with a flux and a fixed temperature (linear, exact), the same
// strip cooled by convection (no fixed temperature), the power balance, a flux on a grid, a
// uniform disc source on a half space (Carslaw & Jaeger), the radial conduction of a hollow
// cylinder (convergence rates), a solid cylinder and a ball with a uniform source (the axis
// inside), the axisymmetric temperature into the axisymmetric elasticity (free thermal
// expansion of a ball), and the setup validation.
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "hpfem/assembly/h1_forms.hpp"
#include "hpfem/core/error.hpp"
#include "hpfem/fespace/dof_map.hpp"
#include "hpfem/mesh/adaptive_mesh.hpp"
#include "hpfem/mesh/generators.hpp"
#include "hpfem/mesh/geometry.hpp"
#include "hpfem/mesh/point_location.hpp"
#include "hpfem/physics/elasticity.hpp"
#include "hpfem/physics/grid_field.hpp"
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

constexpr hpfem::mesh::Tag kAxis = 77;

/// The value of the temperature at x.
Real temperature_at(const DofMap<2>& h1, const Vector& t, const Point<2>& x) {
  const hpfem::mesh::PointLocator<2> locator(h1.mesh());
  const auto value = hpfem::assembly::evaluate_h1<2>(h1, t, locator, x);
  REQUIRE(value.has_value());
  return value->real();
}

/// Triangles on the tensor grid of `r` × `z` (both increasing), facet tags by a function of the
/// facet's midpoint.
template <class TagOf>
Mesh<2> tensor_mesh(const std::vector<Real>& r, const std::vector<Real>& z, TagOf tag_of) {
  std::vector<Point<2>> vertices;
  const auto nr = static_cast<Index>(r.size());
  for (const Real zj : z) {
    for (const Real ri : r) vertices.emplace_back(ri, zj);
  }
  std::vector<std::array<Index, 3>> cells;
  for (Index j = 0; j + 1 < static_cast<Index>(z.size()); ++j) {
    for (Index i = 0; i + 1 < nr; ++i) {
      const Index a = j * nr + i;
      cells.push_back({a, a + 1, a + nr + 1});
      cells.push_back({a, a + nr + 1, a + nr});
    }
  }
  Mesh<2> mesh(vertices, cells);
  for (const Index f : mesh.boundary_facets()) {
    const auto& fv = mesh.facet_vertices(f);
    const Point<2> mid = 0.5 * (mesh.vertex(fv[0]) + mesh.vertex(fv[1]));
    mesh.set_facet_tag(f, tag_of(mid));
  }
  return mesh;
}

/// The meridian half disc of radius 1 (curved), axis facets tagged kAxis, the arc kDiscBoundary.
Mesh<2> half_disc(Index n) {
  const Mesh<2> full = hpfem::mesh::disc(n, Point<2>::Zero(), 1.0, true);
  Mesh<2> half = hpfem::mesh::extract<2>(full, [](const Point<2>& c) { return c(0) > 0; });
  for (const Index f : half.boundary_facets()) {
    const auto& fv = half.facet_vertices(f);
    if (std::abs(half.vertex(fv[0])(0)) < 1e-12 && std::abs(half.vertex(fv[1])(0)) < 1e-12) {
      half.set_facet_tag(f, kAxis);
    }
  }
  return half;
}

/// Coefficients of a constant on an H1 map: the vertex functions carry it, the bubbles not.
Vector constant(const DofMap<2>& h1, Real value) {
  Vector q = Vector::Zero(h1.num_dofs());
  q.head(h1.mesh().num_vertices()).setConstant(value);
  return q;
}

}  // namespace

TEST_CASE("heat flux into a strip with a fixed temperature: linear profile",
          "[physics][thermal][flux]") {
  // flux q_s into the body at x = 0, T = T0 at x = L, adiabatic in y:
  // T(x) = T0 + q_s (L − x) / κ (exact for p >= 1, also with hanging nodes)
  constexpr Real kKappa = 3.0;
  constexpr Real kFlux = 120.0;
  constexpr Real kT0 = 290.0;
  constexpr Real kL = 2.0;
  constexpr Real kW = 0.5;
  const auto check = [&](const Mesh<2>& mesh) {
    const DofMap<2> h1(mesh, 2);
    ThermalSetup setup;
    setup.background_conductivity = kKappa;
    setup.fixed_temperature = {{box_tag::kXMax, kT0}};
    setup.heat_flux[box_tag::kXMin] = kFlux;
    const Thermal<2> thermal(h1, setup);
    const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
    for (const Real x : {0.0, 0.3, 1.1, 1.9}) {
      REQUIRE(temperature_at(h1, t, Point<2>(x, 0.2)) ==
              Approx(kT0 + kFlux * (kL - x) / kKappa).epsilon(1e-12));
    }
    // the power of the flux: q_s · width, from the setup and from the load
    REQUIRE(thermal.total_boundary_power() == Approx(kFlux * kW).epsilon(1e-12));
    REQUIRE(thermal.boundary_load().head(mesh.num_vertices()).real().sum() ==
            Approx(kFlux * kW).epsilon(1e-12));
    // balance: the residual K T − b on the vertices of the fixed temperature is the heat the
    // fixed temperature puts in, −(the flux that leaves there) = −q_s · width
    const Vector residual = thermal.stiffness() * t - thermal.boundary_load();
    Real put_in = 0;
    for (Index v = 0; v < mesh.num_vertices(); ++v) {
      if (std::abs(mesh.vertex(v)(0) - kL) < 1e-12) put_in += residual(v).real();
    }
    REQUIRE(put_in == Approx(-kFlux * kW).epsilon(1e-10));
  };
  const Mesh<2> mesh = rectangle(4, 2, Point<2>(0.0, 0.0), Point<2>(kL, kW));
  check(mesh);
  hpfem::mesh::AdaptiveMesh<2> adaptive(mesh);
  const std::vector<Index> marked{0, 5};
  adaptive.refine(marked);
  REQUIRE_FALSE(adaptive.mesh().is_conforming());
  check(adaptive.mesh());
}

TEST_CASE("strip heated at one end and cooled by convection at the other",
          "[physics][thermal][convection]") {
  // q_s at x = 0, transfer h to T∞ at x = L, no fixed temperature:
  // T(L) = T∞ + q_s / h, T(0) = T(L) + q_s L / κ
  constexpr Real kKappa = 1.5;
  constexpr Real kFlux = 50.0;
  constexpr Real kH = 25.0;
  constexpr Real kTinf = 300.0;
  constexpr Real kL = 1.0;
  const Mesh<2> mesh = rectangle(3, 2, Point<2>(0.0, 0.0), Point<2>(kL, 0.4));
  const DofMap<2> h1(mesh, 1);
  ThermalSetup setup;
  setup.background_conductivity = kKappa;
  setup.heat_flux[box_tag::kXMin] = kFlux;
  setup.convection[box_tag::kXMax] = {kH, kTinf};
  const Thermal<2> thermal(h1, setup);
  const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
  const Real t_end = kTinf + kFlux / kH;
  REQUIRE(temperature_at(h1, t, Point<2>(kL, 0.1)) == Approx(t_end).epsilon(1e-12));
  REQUIRE(temperature_at(h1, t, Point<2>(0.0, 0.3)) ==
          Approx(t_end + kFlux * kL / kKappa).epsilon(1e-12));
  // the convection matrix integrates h over the facets: 1ᵀ H 1 = h · width
  const Vector one = constant(h1, 1.0);
  REQUIRE((one.transpose() * (thermal.convection_matrix() * one))(0).real() ==
          Approx(kH * 0.4).epsilon(1e-12));
}

TEST_CASE("heat flux sampled on a grid equals the constant flux and a varying one integrates",
          "[physics][thermal][flux]") {
  const Mesh<2> mesh = rectangle(4, 4, Point<2>(0.0, 0.0), Point<2>(1.0, 1.0));
  const DofMap<2> h1(mesh, 3);
  ThermalSetup setup;
  setup.fixed_temperature = {{box_tag::kYMin, 0.0}};
  const Thermal<2> thermal(h1, setup);
  // a grid constant in x and y: the load of the constant flux
  const hpfem::physics::GridField<2> flat(
      {std::vector<Real>{0.0, 1.0}, std::vector<Real>{0.0, 1.0}}, {7.0, 7.0, 7.0, 7.0});
  const Vector from_grid = thermal.flux_load(box_tag::kYMax, flat);
  const Vector from_function =
      thermal.flux_load(box_tag::kYMax, [](const Point<2>&) { return 7.0; });
  REQUIRE((from_grid - from_function).norm() < 1e-12 * from_function.norm());
  // q_s = 3 x²: the power is 1 (the rule is exact for the polynomial)
  const Vector varying =
      thermal.flux_load(box_tag::kYMax, [](const Point<2>& x) { return 3.0 * x(0) * x(0); });
  REQUIRE(varying.head(mesh.num_vertices()).real().sum() == Approx(1.0).epsilon(1e-12));
  REQUIRE_THROWS_AS(thermal.flux_load(42, flat), hpfem::InvalidArgument);
}

TEST_CASE("axisymmetric: uniform flux on a disc of radius a on a half space",
          "[physics][thermal][axisymmetric][flux]") {
  // Carslaw & Jaeger: centre temperature rise q_s a / κ, mean over the disc 8 q_s a / (3 π κ);
  // the half space truncated at R = 200 a (T = 0 there: an error of order a / (2R))
  constexpr Real kA = 1.0;
  constexpr Real kR = 200.0;
  std::vector<Real> r;
  std::vector<Real> z;
  for (Index i = 0; i <= 8; ++i) r.push_back(kA * static_cast<Real>(i) / 8.0);
  for (Real step = kA / 8.0; r.back() < kR;) {
    step *= 1.35;
    r.push_back(std::min(r.back() + step, kR));
  }
  z.push_back(0.0);
  for (Real step = kA / 8.0; z.back() > -kR;) {
    z.push_back(std::max(z.back() - step, -kR));
    step *= 1.35;
  }
  std::reverse(z.begin(), z.end());
  constexpr hpfem::mesh::Tag kDisc = 21;
  constexpr hpfem::mesh::Tag kTop = 22;
  constexpr hpfem::mesh::Tag kFar = 23;
  const Mesh<2> mesh = tensor_mesh(r, z, [&](const Point<2>& m) -> hpfem::mesh::Tag {
    if (std::abs(m(0)) < 1e-12) return kAxis;
    if (std::abs(m(1)) < 1e-12) return m(0) < kA ? kDisc : kTop;
    return kFar;
  });
  const DofMap<2> h1(mesh, 3);
  ThermalSetup setup;
  setup.axisymmetric = true;
  setup.axis_tag = kAxis;
  setup.background_conductivity = 1.0;
  setup.fixed_temperature = {{kFar, 0.0}};
  setup.heat_flux[kDisc] = 1.0;
  const Thermal<2> thermal(h1, setup);
  REQUIRE(thermal.axisymmetric());
  // power per radian: q_s a² / 2
  REQUIRE(thermal.total_boundary_power() == Approx(0.5 * kA * kA).epsilon(1e-12));
  const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
  REQUIRE(temperature_at(h1, t, Point<2>(0.0, 0.0)) == Approx(kA).epsilon(5e-3));
  // mean over the disc: ∫ T r dr / (a²/2), the load of a unit flux against T
  const Vector unit = thermal.flux_load(kDisc, [](const Point<2>&) { return 1.0; });
  const Real mean = (unit.transpose() * t)(0).real() / (0.5 * kA * kA);
  REQUIRE(mean == Approx(8.0 * kA / (3.0 * std::numbers::pi)).epsilon(5e-3));
}

TEST_CASE("axisymmetric: radial conduction in a hollow cylinder converges at p + 1 / p",
          "[physics][thermal][axisymmetric]") {
  // T(a) = Ta, T(b) = Tb, adiabatic ends: T(r) = Ta + (Tb − Ta) ln(r/a) / ln(b/a)
  constexpr Real kA = 0.5;
  constexpr Real kB = 2.0;
  constexpr Real kTa = 10.0;
  constexpr Real kTb = 4.0;
  const Real span = std::log(kB / kA);
  const auto exact = [&](const Point<2>& x) {
    return Complex{kTa + (kTb - kTa) * std::log(x(0) / kA) / span, 0.0};
  };
  const auto gradient = [&](const Point<2>& x) {
    Eigen::Matrix<Complex, 2, 1> g;
    g << Complex{(kTb - kTa) / (span * x(0)), 0.0}, Complex{0.0, 0.0};
    return g;
  };
  for (const int p : {1, 2}) {
    std::vector<Real> l2;
    std::vector<Real> h1_semi;
    for (const Index n : {4, 8}) {
      const Mesh<2> mesh = rectangle(n, 2, Point<2>(kA, 0.0), Point<2>(kB, 0.5));
      const DofMap<2> h1(mesh, p);
      ThermalSetup setup;
      setup.axisymmetric = true;
      setup.fixed_temperature = {{box_tag::kXMin, kTa}, {box_tag::kXMax, kTb}};
      const Thermal<2> thermal(h1, setup);
      const Vector t = thermal.solve(Vector::Zero(h1.num_dofs()));
      const auto e = hpfem::assembly::h1_error<2>(h1, t, exact, gradient);
      l2.push_back(e.l2);
      h1_semi.push_back(e.h1_semi);
    }
    REQUIRE(std::log2(l2[0] / l2[1]) > p + 1 - 0.3);
    REQUIRE(std::log2(h1_semi[0] / h1_semi[1]) > p - 0.3);
  }
}

TEST_CASE("axisymmetric: solid cylinder and ball with a uniform source (the axis inside)",
          "[physics][thermal][axisymmetric]") {
  constexpr Real kQ = 6.0;
  constexpr Real kKappa = 2.0;
  {
    // cylinder of radius b, T(b) = Tb, adiabatic ends: T(r) = Tb + q (b² − r²) / (4κ),
    // exact for p >= 2; the power per radian is q b² H / 2
    constexpr Real kB = 1.5;
    constexpr Real kTb = 1.0;
    constexpr Real kH = 0.7;
    const Mesh<2> mesh = rectangle(3, 2, Point<2>(0.0, 0.0), Point<2>(kB, kH));
    const DofMap<2> h1(mesh, 2);
    ThermalSetup setup;
    setup.axisymmetric = true;
    setup.axis_tag = box_tag::kXMin;
    setup.background_conductivity = kKappa;
    setup.fixed_temperature = {{box_tag::kXMax, kTb}};
    const Thermal<2> thermal(h1, setup);
    const Vector q = constant(h1, kQ);
    REQUIRE(thermal.total_power(q) == Approx(0.5 * kQ * kB * kB * kH).epsilon(1e-12));
    const Vector t = thermal.solve(q);
    for (const Real r : {0.0, 0.4, 1.1}) {
      REQUIRE(temperature_at(h1, t, Point<2>(r, 0.3)) ==
              Approx(kTb + kQ * (kB * kB - r * r) / (4.0 * kKappa)).epsilon(1e-11));
    }
  }
  {
    // ball of radius 1, T = 0 on the sphere: T(ρ) = q (1 − ρ²) / (6κ) (quadratic geometry:
    // a small error of the curved boundary)
    const Mesh<2> mesh = half_disc(6);
    const DofMap<2> h1(mesh, 3);
    ThermalSetup setup;
    setup.axisymmetric = true;
    setup.axis_tag = kAxis;
    setup.background_conductivity = kKappa;
    setup.fixed_temperature = {{hpfem::mesh::kDiscBoundary, 0.0}};
    const Thermal<2> thermal(h1, setup);
    const Vector t = thermal.solve(constant(h1, kQ));
    for (const Point<2>& x : {Point<2>(0.0, 0.0), Point<2>(0.3, 0.4), Point<2>(0.1, -0.7)}) {
      REQUIRE(temperature_at(h1, t, x) ==
              Approx(kQ * (1.0 - x.squaredNorm()) / (6.0 * kKappa)).margin(2e-4));
    }
  }
}

TEST_CASE("axisymmetric temperature into axisymmetric elasticity: free thermal expansion",
          "[physics][thermal][axisymmetric][elasticity]") {
  // a ball at the uniform temperature T1 (from Thermal), reference T0, free: u = α (T1 − T0) x,
  // σ = 0 (exact for p >= 1 up to the curved boundary)
  constexpr Real kAlpha = 2.3e-5;
  constexpr Real kT0 = 293.0;
  constexpr Real kT1 = 353.0;
  const Mesh<2> mesh = half_disc(4);
  const DofMap<2> h1(mesh, 2);
  ThermalSetup thermal_setup;
  thermal_setup.axisymmetric = true;
  thermal_setup.axis_tag = kAxis;
  thermal_setup.fixed_temperature = {{hpfem::mesh::kDiscBoundary, kT1}};
  const Vector t = Thermal<2>(h1, thermal_setup).solve(Vector::Zero(h1.num_dofs()));
  hpfem::physics::ElasticitySetup<2> setup;
  setup.background = {70e9, 0.33};
  setup.axisymmetric = true;
  setup.axis_tag = kAxis;
  setup.remove_rigid_modes = true;
  setup.temperature = t;
  setup.reference_temperature = kT0;
  setup.background_expansion = kAlpha;
  const hpfem::physics::Elasticity<2> problem(h1, setup);
  const Vector u = problem.solve();
  const Real strain = kAlpha * (kT1 - kT0);
  Real err = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    for (const Point<2>& xi : {Point<2>(0.2, 0.3), Point<2>(0.6, 0.1)}) {
      const auto g = hpfem::mesh::cell_geometry(mesh, c)->evaluate(xi);
      const auto d = problem.displacement(u, c, xi);
      err = std::max({err, std::abs(d(0) - strain * g.x(0)), std::abs(d(1) - strain * g.x(1))});
    }
  }
  REQUIRE(err < 1e-6 * strain);
}

TEST_CASE("thermal boundary setup validation", "[physics][thermal]") {
  const Mesh<2> mesh = rectangle(2, 2);
  const DofMap<2> h1(mesh, 1);
  ThermalSetup bad;
  bad.heat_flux[42] = 1.0;  // no such facet tag
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
  bad = ThermalSetup{};
  bad.heat_flux[box_tag::kXMin] = std::nan("");
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
  bad = ThermalSetup{};
  bad.convection[box_tag::kXMax] = {-1.0, 300.0};
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
  bad = ThermalSetup{};
  bad.axisymmetric = true;
  bad.axis_tag = box_tag::kXMax;  // x = 1: not the axis
  REQUIRE_THROWS_AS(Thermal<2>(h1, bad), hpfem::InvalidArgument);
  const Mesh<2> shifted = rectangle(2, 2, Point<2>(-1.0, 0.0), Point<2>(1.0, 1.0));
  const DofMap<2> h1_shifted(shifted, 1);
  ThermalSetup axi;
  axi.axisymmetric = true;
  REQUIRE_THROWS_AS(Thermal<2>(h1_shifted, axi), hpfem::InvalidArgument);  // r < 0
  const Mesh<3> cube = hpfem::mesh::box(1, 1, 1);
  const DofMap<3> h1_cube(cube, 1);
  REQUIRE_THROWS_AS(Thermal<3>(h1_cube, axi), hpfem::InvalidArgument);  // 3D: no meridian
  axi.axisymmetric = false;
  REQUIRE_FALSE(Thermal<3>(h1_cube, axi).axisymmetric());
}
