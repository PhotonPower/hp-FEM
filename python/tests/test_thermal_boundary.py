"""Heat flux, convection and axisymmetric heat conduction from Python (RTT-Fusion #166, #167):
a strip heated by a flux and cooled by convection has the exact linear temperature, a flux on a
GridField equals the constant flux, and a solid cylinder with a uniform source on the meridian
has the exact quadratic profile with the power per radian."""

import numpy as np

import hpfem


def test_strip_with_flux_and_convection():
    kappa, flux, h, t_inf, length = 1.5, 50.0, 25.0, 300.0, 1.0
    mesh = hpfem.rectangle(3, 2, [0.0, 0.0], [length, 0.4])
    h1 = hpfem.DofMap2D(mesh, 1)
    setup = hpfem.ThermalSetup()
    setup.background_conductivity = kappa
    setup.heat_flux = {hpfem.box_tag.X_MIN: flux}
    setup.convection = {hpfem.box_tag.X_MAX: (h, t_inf)}
    thermal = hpfem.Thermal2D(h1, setup)
    t = thermal.solve(np.zeros(h1.num_dofs))
    locator = hpfem.PointLocator2D(mesh)
    t_end = t_inf + flux / h
    assert abs(hpfem.evaluate_h1(h1, t, locator, [length, 0.1]).real - t_end) < 1e-9
    t_start = t_end + flux * length / kappa
    assert abs(hpfem.evaluate_h1(h1, t, locator, [0.0, 0.3]).real - t_start) < 1e-9
    assert abs(thermal.total_boundary_power() - flux * 0.4) < 1e-12
    # a flux on a constant grid is the constant flux; a callable works as well
    grid = hpfem.GridField2D([[0.0, 1.0], [0.0, 1.0]], np.full(4, flux))  # values flat, C order
    from_grid = thermal.flux_load(hpfem.box_tag.X_MIN, grid)
    from_callable = thermal.flux_load(hpfem.box_tag.X_MIN, lambda x: flux)
    assert np.allclose(from_grid, from_callable, rtol=0, atol=1e-12 * np.abs(from_callable).max())


def test_axisymmetric_solid_cylinder_with_a_source():
    q, kappa, b, t_b, height = 6.0, 2.0, 1.5, 1.0, 0.7
    mesh = hpfem.rectangle(3, 2, [0.0, 0.0], [b, height])
    h1 = hpfem.DofMap2D(mesh, 2)
    setup = hpfem.ThermalSetup()
    setup.axisymmetric = True
    setup.axis_tag = hpfem.box_tag.X_MIN
    setup.background_conductivity = kappa
    setup.fixed_temperature = [(hpfem.box_tag.X_MAX, t_b)]
    thermal = hpfem.Thermal2D(h1, setup)
    assert thermal.axisymmetric
    source = np.zeros(h1.num_dofs, dtype=complex)
    source[: mesh.num_vertices] = q
    assert abs(thermal.total_power(source) - 0.5 * q * b * b * height) < 1e-10
    t = thermal.solve(source)
    locator = hpfem.PointLocator2D(mesh)
    for r in (0.0, 0.4, 1.1):
        exact = t_b + q * (b * b - r * r) / (4 * kappa)
        assert abs(hpfem.evaluate_h1(h1, t, locator, [r, 0.3]).real - exact) < 1e-9 * exact


def test_thermal_wave_of_a_modulated_flux():
    """Time-harmonic heating (#168): a flux q on a long strip, theta(0) = q / (kappa sigma) with
    sigma = (1 - i)/mu, mu = sqrt(2 kappa / (rho c omega)): |theta(0)| = q mu / (kappa sqrt 2),
    phase 45 degrees."""
    kappa, rho_c, omega, flux = 2.0, 4.0, 1.0, 3.0  # mu = 1
    mesh = hpfem.rectangle(48, 1, [0.0, 0.0], [12.0, 0.2])
    h1 = hpfem.DofMap2D(mesh, 4)
    setup = hpfem.ThermalSetup()
    setup.background_conductivity = kappa
    setup.background_heat_capacity = rho_c
    setup.angular_frequency = omega
    setup.heat_flux = {hpfem.box_tag.X_MIN: flux}
    setup.fixed_temperature = [(hpfem.box_tag.X_MAX, 0.0)]
    t = hpfem.Thermal2D(h1, setup).solve(np.zeros(h1.num_dofs))
    theta = hpfem.evaluate_h1(h1, t, hpfem.PointLocator2D(mesh), [0.0, 0.1])
    sigma = (1 - 1j) / 1.0
    assert abs(theta - flux / (kappa * sigma)) < 1e-5 * abs(theta)
    assert abs(np.angle(theta) - np.pi / 4) < 1e-5
