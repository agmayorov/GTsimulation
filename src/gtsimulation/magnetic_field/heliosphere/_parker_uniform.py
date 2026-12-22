import numpy as np
from numba import njit

from gtsimulation.magnetic_field.heliosphere import Parker
from gtsimulation.magnetic_field.heliosphere.Functions import transformations


class ParkerUniform(Parker):
    """
    Local approximation to the Parker spiral with optional slab and 2D turbulence.

    Use this model to study particle transport near a chosen point in the
    heliosphere. The regular Parker field is evaluated once at that point
    and held uniform throughout the simulation. The local spiral direction
    and turbulence scales are also fixed at the reference point.

    With turbulence enabled, the field varies with position. Slab modes vary
    along the local spiral direction and 2D modes vary in the plane normal
    to it. Both produce magnetic fluctuations in that plane.

    Parameters
    ----------
    x, y, z : float
        Heliocentric Cartesian coordinates of the reference point in AU.
    t : float, optional
        Model time in seconds for the regular field. Overrides the time
        derived from ``date`` when evaluating the field at the reference point.
    **kwargs
        Additional keyword arguments passed to `Parker`, including
        ``coeff_turb`` and ``coeff_2d``. The current sheet tilt is
        specified in radians and defaults to ``np.pi / 30`` (6 degrees).
        Set ``tilt_angle=0`` for a flat sheet.
        Turbulence is disabled by default.
        Set ``use_turb=True`` to enable it and select components with
        ``use_slab`` and ``use_2d``.

    Notes
    -----
    ``calc_field(x, y, z)`` requires heliocentric coordinates in AU and returns
    Cartesian field components in nT. With turbulence disabled, it returns
    the same field at every point. Calling ``update_state`` leaves the cached
    regular field unchanged.

    Examples
    --------
    Sample the turbulent field near a reference point at 1 AU.

    >>> from gtsimulation.magnetic_field.heliosphere import ParkerUniform
    >>> model = ParkerUniform(1.0, 0.0, 0.0, use_turb=True)
    >>> bx, by, bz = model.calc_field(1.0, 0.001, 0.0)
    """

    def __init__(self, x, y, z, t=None, **kwargs):
        super().__init__(**kwargs)
        self.ModelName = "ParkerUniform"
        self.x, self.y, self.z = x, y, z
        self.r, _, self.theta, self.phi = transformations.cart_to_sphere(x, y, z)
        self.wind = self.v_wind(self.theta, self.km2AU)

        if self.use_reg:
            self.Bx, self.By, self.Bz = self._calc_regular(
                self.r, self.theta, self.phi, self.wind, self.t if t is None else t,
                self.magnitude * self.polarity, self.omega, self.rs, self.tilt_angle, self.use_hcs,
            )
        else:
            self.Bx, self.By, self.Bz = 0., 0., 0.

        if self.use_turb:
            self._basis = self._local_basis()

    def calc_field(self, x, y, z):
        if not self.use_turb:
            return self.Bx, self.By, self.Bz

        Bx_turb, By_turb, Bz_turb = self._calc_turb(
            self.r, self._basis, x, y, z,
            self.A_az, self.alpha_az, self.delta_az,
            self.A_2D, self.alpha_2D, self.delta_2D,
            self.rs, self.k, self.dk, self.use_slab, self.use_2d, self.coeff_2d,
        )
        scale = self.magnitude * self.coeff_turb
        return (
            self.Bx + scale * Bx_turb,
            self.By + scale * By_turb,
            self.Bz + scale * Bz_turb,
        )

    def _local_basis(self):
        """Return the two transverse axes and the local spiral direction."""
        tanPsi = (self.r - self.rs) * np.sin(self.theta) / (self.wind / self.omega)
        cosPsi = 1. / np.sqrt(1 + tanPsi ** 2)
        sinPsi = tanPsi * cosPsi
        ex = transformations.sphere_to_cart(0., 1., 0., self.theta, self.phi)
        ey = transformations.sphere_to_cart(sinPsi, 0., cosPsi, self.theta, self.phi)
        ez = transformations.sphere_to_cart(cosPsi, 0., -sinPsi, self.theta, self.phi)
        return ex, ey, ez

    @staticmethod
    @njit(fastmath=True)
    def _calc_turb(r, basis, x, y, z,
                   A_az, alpha_az, delta_az,
                   A_2d, alpha_2d, delta_2d,
                   rs, k, dk, use_slab, use_2d, coeff_2d):
        if r <= rs:
            return 0., 0., 0.

        ex, ey, ez = basis
        x_new = ex[0] * x + ex[1] * y + ex[2] * z
        y_new = ey[0] * x + ey[1] * y + ey[2] * z
        z_new = ez[0] * x + ez[1] * y + ez[2] * z

        q_slab = 5 / 3
        q_2d = 8 / 3
        gamma = 3
        radial_scale = r ** (-gamma / 2)
        lam_2d = 0.04 * (r / (rs / 5)) ** 0.8 * (rs / 5)
        lam_slab = 2 * lam_2d

        Bx_local, By_local = 0., 0.
        for mod in range(len(k)):
            if use_slab:
                brk_slab = lam_slab * k[mod, 0] / r
                spectrum_slab = np.sqrt(dk[mod, 0] / (1 + brk_slab ** q_slab))
                phase_slab = k[mod, 0] * z_new / r + delta_az[mod, 0]
                B_slab = A_az[mod, 0] * radial_scale * spectrum_slab * np.cos(phase_slab)
                Bx_local += B_slab * np.cos(alpha_az[mod, 0])
                By_local += B_slab * np.sin(alpha_az[mod, 0])

            if use_2d:
                brk_2d = lam_2d * k[mod, 0] / r
                spectrum_2d = np.sqrt(2 * np.pi * dk[mod, 0] * k[mod, 0] / (1 + brk_2d ** q_2d))
                cos_alpha = np.cos(alpha_2d[mod, 0])
                sin_alpha = np.sin(alpha_2d[mod, 0])
                phase_2d = k[mod, 0] / r * (cos_alpha * x_new + sin_alpha * y_new) + delta_2d[mod, 0]
                B_2d = coeff_2d * A_2d[mod, 0] * radial_scale * spectrum_2d * np.cos(phase_2d)
                Bx_local += B_2d * cos_alpha
                By_local += B_2d * sin_alpha

        Bx = Bx_local * ex[0] + By_local * ey[0]
        By = Bx_local * ex[1] + By_local * ey[1]
        Bz = Bx_local * ex[2] + By_local * ey[2]
        return Bx, By, Bz

    def __str__(self):
        s = super().__str__().replace("Parker", "ParkerUniform")
        return s + f"\n\tCoordinates: {self.x}, {self.y}, {self.z} AU"
