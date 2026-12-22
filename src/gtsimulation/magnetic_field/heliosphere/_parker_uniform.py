import numpy as np
from numba import njit, prange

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
    coeff_turb : float, default=2
        Amplitude multiplier for the combined slab and 2D fluctuations.
    coeff_2d : float, default=2.1
        Additional amplitude multiplier for the 2D component.
    *args, **kwargs
        Other arguments passed to `Parker`. Turbulence is disabled by default.
        Set ``use_turb=True`` to enable it and select components with
        ``use_slab`` and ``use_2d``.

    Notes
    -----
    ``calc_field(x, y, z)`` takes heliocentric coordinates in AU and returns
    Cartesian field components in nT. With turbulence disabled, ``calc_field()``
    returns the uniform field. Calling ``update_state`` leaves the cached
    regular field unchanged.

    Examples
    --------
    Sample the turbulent field near a reference point at 1 AU.

    >>> from gtsimulation.magnetic_field.heliosphere import ParkerUniform
    >>> model = ParkerUniform(1.0, 0.0, 0.0, use_turb=True)
    >>> bx, by, bz = model.calc_field(1.0, 0.001, 0.0)
    """

    def __init__(self, x, y, z, t=None, coeff_turb=2, coeff_2d=2.1, *args, **kwargs):
        super().__init__(coeff_turb=coeff_turb, coeff_2d=coeff_2d, *args, **kwargs)
        self.ModelName = "ParkerUniform"
        kwargs["use_turb"] = False
        self.b = Parker(*args, **kwargs)
        self.Bx, self.By, self.Bz = self.b.calc_field(x, y, z, t=t)
        self.x, self.y, self.z = x, y, z
        self.r, _, self.theta, self.phi = transformations.cart_to_sphere(x, y, z)
        self.wind = self.v_wind(self.theta, self.km2AU)

    def calc_field(self, x=None, y=None, z=None):
        Bx, By, Bz = 0, 0, 0
        if self.use_reg:
            Bx += self.Bx
            By += self.By
            Bz += self.Bz

        if not self.use_turb:
            return Bx, By, Bz

        bx_turb, by_turb, bz_turb = self._calc_turb(
            self.r, self.theta, self.phi, self.wind / self.omega,
            x, y, z,
            self.A_az, self.alpha_az, self.delta_az,
            self.A_2D, self.alpha_2D, self.delta_2D,
            self.rs, self.k, self.dk, self.use_slab, self.use_2d, self.coeff_2d,
        )
        scale = self.magnitude * self.coeff_turb
        Bx += scale * bx_turb
        By += scale * by_turb
        Bz += scale * bz_turb

        return Bx, By, Bz

    @staticmethod
    @njit(fastmath=True)
    def _calc_turb(r_param, theta_param, phi_param, a,
                   x, y, z,
                   A_azimuth, alpha_azimuth, delta_azimuth,
                   A_2d, alpha_2d, delta_2d,
                   rs, k, dk, use_slab, use_2d, component_2d):
        """
        doi.org/10.3847/1538-4357/aca892/meta
        """
        q_slab = 5 / 3
        q_2d = 8 / 3
        p = 0
        gamma = 3

        cospsi = 1. / np.sqrt(1 + ((r_param - rs) * np.sin(theta_param) / a) ** 2)
        sinpsi = ((r_param - rs) * np.sin(theta_param) / a) / np.sqrt(1 + ((r_param - rs) * np.sin(theta_param) / a) ** 2)

        i = np.array([1, 0, 0])
        j = np.array([0, 1, 0])
        kk = np.array([0, 0, 1])

        e_r = np.sin(theta_param) * np.cos(phi_param) * i + np.sin(theta_param) * np.sin(phi_param) * j + np.cos(theta_param) * kk
        e_phi = -np.sin(phi_param) * i + np.cos(phi_param) * j
        e_theta = np.cos(theta_param) * np.cos(phi_param) * i + np.cos(theta_param) * np.sin(phi_param) * j - np.sin(theta_param) * kk

        ez = cospsi * e_r - sinpsi * e_phi
        ex = e_theta
        ey = sinpsi * e_r + cospsi * e_phi

        z_new = ez@np.array([x, y, z])
        x_new = ex@np.array([x, y, z])
        y_new = ey@np.array([x, y, z])

        lam_2d = 0.04 * (r_param / (rs / 5)) ** 0.8 * (rs / 5)
        lam_slab = 2 * lam_2d

        Bx_helio, By_helio = 0., 0.

        # TODO: calculation is point wise

        for mod in prange(len(k)):
            # Slab spectrum

            numer_slab = dk[mod, 0] * k[mod, 0] ** p
            B_azimuth = A_azimuth[mod, 0] * r_param ** (-gamma / 2)
            brk_azimuth = lam_slab * k[mod, 0] / r_param
            denom_azimuth = (1 + brk_azimuth ** (p + q_slab))
            spectrum_azimuth = np.sqrt(numer_slab / denom_azimuth)

            deltaB_azimuth = B_azimuth * spectrum_azimuth

            # 2d spectrum

            B_2d = A_2d[mod, 0] * r_param ** (-gamma / 2)
            brk_2d = lam_2d * k[mod, 0] / r_param
            denom_2d = (1 + brk_2d ** (p + q_2d))
            numer_2d = dk[mod, 0] * k[mod, 0] ** (p + 1)
            spectrum_2d = np.sqrt(2 * np.pi * numer_2d / denom_2d)
            deltaB_2d = B_2d * spectrum_2d

            # Slab polarization and phase
            phase_azimuth = k[mod, 0] * z_new/r_param + delta_azimuth[mod, 0]

            # 2d polarization and phase
            phase_2d = k[mod, 0]/r_param * (np.cos(alpha_2d[mod, 0]) * x_new + np.sin(alpha_2d[mod, 0]) * y_new) + \
                       delta_2d[mod, 0]

            # Slab field
            Bx_slab = deltaB_azimuth * np.cos(phase_azimuth) * np.cos(alpha_azimuth[mod, 0])
            By_slab = deltaB_azimuth * np.cos(phase_azimuth) * np.sin(alpha_azimuth[mod, 0])

            # 2D field
            Bx_2d = deltaB_2d * np.cos(phase_2d) * np.cos(alpha_2d[mod, 0])
            By_2d = deltaB_2d * np.cos(phase_2d) * np.sin(alpha_2d[mod, 0])

            # Total field
            coeff_slab = 0
            coeff_2d = 0
            if use_slab:
                coeff_slab = 1.

            if use_2d:
                coeff_2d = component_2d

            Bx_helio += coeff_2d * Bx_2d + coeff_slab * Bx_slab
            By_helio += coeff_2d * By_2d + coeff_slab * By_slab

        Bx = Bx_helio * i@ex + By_helio * i@ey
        By = Bx_helio * j@ex + By_helio * j@ey
        Bz = Bx_helio * kk@ex + By_helio * kk@ey

        return Bx * (r_param > rs), By * (r_param > rs), Bz * (r_param > rs)

    def __str__(self):
        s = super().__str__().replace("Parker", "ParkerUniform")
        return s + f"\n\tCoordinates: {self.x}, {self.y}, {self.z} AU"
