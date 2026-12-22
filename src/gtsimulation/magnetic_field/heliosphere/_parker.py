import datetime
import numpy as np
from numba import njit, prange

from gtsimulation.common import Units, Regions
from gtsimulation.magnetic_field import AbsBfield
from gtsimulation.magnetic_field.heliosphere.Functions import transformations


class Parker(AbsBfield):
    """
    Parker spiral model of the interplanetary magnetic field.

    The solar wind carries the magnetic field outward as the Sun rotates,
    winding the field lines into a spiral. The heliospheric current sheet
    (HCS) separates regions of opposite magnetic polarity. A fixed nonzero
    tilt produces a wavy sheet whose phase changes with time.

    Optional turbulence follows the approach of Laitinen et al. [1]_.
    The 2D modes describe fluctuations that vary across the spiral.
    Radial and azimuthal modes together approximate slab turbulence,
    which varies along the mean field.

    Parameters
    ----------
    date : datetime.datetime or int, default=0
        Initial epoch setting the rotation phase of the HCS. An integer
        gives elapsed seconds. For a datetime, the model uses 365.25 days
        per year, the one-based day of year and the time of day. Both
        forms include a fixed phase offset of 2,488,320 seconds.
    magnitude : float, default=2.09
        Strength of the radial field at 1 AU in nT, away from the HCS.
        This also sets the overall scale of the turbulent field.
    polarity : int, default=-1
        Sign of the radial field north of the HCS (+1 outward, -1 inward).
    tilt_angle : float, default=np.pi / 30
        Fixed HCS tilt in radians. The default corresponds to 6 degrees.
        At zero tilt the sheet lies in the solar equatorial plane.
    use_reg : bool, default=True
        Whether to include the regular Parker field (including HCS if enabled).
    use_hcs : bool, default=True
        Reverse the regular field across the HCS. If disabled, the radial
        field has the same polarity in both hemispheres.
    use_turb : bool, default=False
        Whether to add turbulent fluctuations.
    use_slab : bool, default=True
        Include radial and azimuthal slab modes when ``use_turb=True``.
    use_2d : bool, default=True
        Include 2D modes when ``use_turb=True``.
    num_turb : int, default=256
        Number of logarithmically spaced modes in each of the three spectra.
    log_kmin : float, default=1
        Base-10 logarithm of the minimum angular wavenumber κ (see Notes).
    log_kmax : float, default=6
        Base-10 logarithm of the maximum angular wavenumber κ (see Notes).
    coeff_turb : float, default=0.47
        The combined slab and 2D fluctuations are multiplied by
        ``magnitude * coeff_turb``.
    coeff_2d : float, default=2.9
        Additional amplitude multiplier for the 2D component. The resulting
        energy fraction also depends on the spectra and heliocentric distance.

    Notes
    -----
    ``calc_field(x, y, z)`` takes heliocentric Cartesian coordinates in AU
    and returns Cartesian field components in nT. In spherical coordinates,
    with heliocentric distance r and colatitude θ, the regular field is

    * ``B_r = polarity * magnitude * HCS / r²``
    * ``B_θ = 0``
    * ``B_φ = -B_r * (r - rs) * sin(θ) / a``

    Here ``rs = 5 R☉`` is the radius where the regular field is radial.
    The spiral scale ``a = v_sw / ω`` depends on the solar rotation rate ω
    and the solar wind speed ``v_sw = 300 + 475 (1 - sin⁸θ)`` in km/s.
    The faster polar wind produces a less tightly wound spiral. The HCS
    factor varies smoothly from +1 to -1 across the sheet following a
    hyperbolic tangent profile. It is 1 when ``use_hcs=False``.

    The spectra use angular wavenumbers κ in inverse radians. The spectral
    weights depend on ``κ/r`` for 2D and azimuthal slab modes and on
    ``κ/√(a r)`` for radial slab modes. The break scales separating the
    energy-containing and inertial ranges are ``λ⊥ = 0.04 (r/R☉)^0.8 R☉``
    for 2D modes and ``λ∥ = 2 λ⊥`` for slab modes. This implementation uses
    empirical amplitude normalizations and sets the turbulent field to
    zero for ``r <= rs``.

    References
    ----------
    .. [1] Laitinen, T., Dalla, S., Waterfall, C. O. G., and Hutchinson, A.
           (2023). An Analytical Model of Turbulence in Parker Spiral Geometry
           and Associated Magnetic Field Line Lengths. The Astrophysical
           Journal, 943, 108. https://doi.org/10.3847/1538-4357/aca892

    Examples
    --------
    >>> import numpy as np
    >>> from gtsimulation.magnetic_field.heliosphere import Parker

    Evaluate the regular field with the default 6-degree tilt.

    >>> model = Parker()
    >>> x, y, z = 0.0, -1.0, 0.15   # coordinates in AU
    >>> Bx, By, Bz = model.calc_field(x, y, z)
    >>> print(f"B = ({Bx:.2f}, {By:.2f}, {Bz:.2f}) nT")

    At this epoch, increasing the tilt to 15 degrees puts the same point
    on the opposite side of the current sheet.

    >>> model_tilt = Parker(tilt_angle=np.pi / 12)
    >>> Bx_t, By_t, Bz_t = model_tilt.calc_field(x, y, z)
    >>> print(f"B = ({Bx_t:.2f}, {By_t:.2f}, {Bz_t:.2f}) nT")
    """

    to_meters = Units.AU2m
    rs = 0.0232523
    omega = 2 * np.pi / 2160000
    km2AU = 1 / Units.AU2km

    def __init__(
            self,
            date: datetime.date | int = 0,
            magnitude=2.09,
            polarity=-1,
            tilt_angle=np.pi / 30,
            use_reg=True,
            use_hcs=True,
            use_turb=False,
            use_slab=True,
            use_2d=True,
            num_turb=256,
            log_kmin=1,
            log_kmax=6,
            coeff_turb=0.47,
            coeff_2d=2.9,
    ):
        super().__init__()
        self.Region = Regions.Heliosphere
        self.ModelName = "Parker"
        self.magnitude = magnitude
        self.polarity = polarity
        self.tilt_angle = tilt_angle
        self.use_reg = use_reg
        self.use_hcs = use_hcs
        self.use_slab = use_slab
        self.use_2d = use_2d
        self.coeff_turb = coeff_turb
        self.coeff_2d = coeff_2d
        self.__set_time(date)
        self._init_turb(use_turb, num_turb, log_kmin, log_kmax)

    def __set_time(self, date: int | datetime.datetime):
        self.Date = date
        self.t = 2488320  # To have a correct phase with ace data
        if isinstance(date, int):
            self.t += date
            return
        year = date.year
        doy = date.timetuple().tm_yday
        hour = date.hour
        minute = date.minute
        second = date.second
        self.t += (((year * 365.25 + doy) * 24 + hour) * 60 + minute) * 60 + second

    def calc_field(self, x, y, z, t=None):
        if t is not None:
            self.t = t

        r, _, theta, phi = transformations.cart_to_sphere(x, y, z)
        v_wind = self.v_wind(theta, self.km2AU)

        if self.use_reg:
            Bx, By, Bz = self._calc_regular(
                r, theta, phi, v_wind, self.t, self.magnitude * self.polarity,
                self.omega, self.rs, self.tilt_angle, self.use_hcs,
            )
        else:
            Bx, By, Bz = np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)

        if not self.use_turb:
            return Bx, By, Bz

        Bx_turb, By_turb, Bz_turb = self._calc_turb(
            r, theta, phi, v_wind / self.omega,
            self.A_rad, self.alpha_rad, self.delta_rad,
            self.A_az, self.alpha_az, self.delta_az,
            self.A_2D, self.alpha_2D, self.delta_2D,
            self.rs, self.k, self.dk, self.use_slab, self.use_2d, self.coeff_2d,
        )
        scale = self.magnitude * self.coeff_turb
        Bx += scale * Bx_turb
        By += scale * By_turb
        Bz += scale * Bz_turb

        return Bx, By, Bz

    def update_state(self, new_date):
        self.__set_time(new_date)

    @staticmethod
    @njit(fastmath=True)
    def _calc_regular(r, theta, phi, v_wind, t, A0, omega, rs, tilt_angle, use_hcs):
        HCS = 1.
        if use_hcs:
            theta0 = np.pi / 2
            if tilt_angle != 0.0:
                phase = phi + omega * (r - rs) / v_wind - omega * t
                theta0 += np.arctan(np.tan(tilt_angle) * np.sin(phase))
            L = 0.0002
            dt = r * (theta - theta0) / L
            HCS = -np.tanh(dt)

        Br = A0 / r ** 2 * HCS
        Bphi = -A0 / r ** 2 * (((r - rs) * omega) / v_wind) * np.sin(theta) * HCS
        return transformations.sphere_to_cart(Br, 0, Bphi, theta, phi)

    @staticmethod
    @njit(fastmath=True)
    def v_wind(theta, km2AU):
        return (300 + 475 * (1 - np.sin(theta) ** 8)) * km2AU

    def _init_turb(self, use_turb, num_turb, log_kmin, log_kmax):
        self.use_turb = use_turb
        if self.use_turb is False:
            return

        self.num_turb = num_turb
        self.log_kmin = log_kmin
        self.log_kmax = log_kmax

        self.k = np.logspace(log_kmin, log_kmax, self.num_turb)[:, np.newaxis]
        self.dk = self.k * (10 ** ((log_kmax - log_kmin) / (self.num_turb - 1)) - 1)

        # Keep the draw order fixed even when a component is disabled.
        self.A_2D, self.alpha_2D, self.delta_2D = self._generate_modes()
        self.A_rad, self.alpha_rad, self.delta_rad = self._generate_modes()
        self.A_az, self.alpha_az, self.delta_az = self._generate_modes()

        # Empirical normalization - check in future
        self.A_2D /= 130
        self.A_rad /= 1.5
        self.A_az /= 4.5

    def _generate_modes(self):
        A = np.random.randn(*self.k.shape)
        alpha = np.random.rand(*self.k.shape) * 2 * np.pi
        n = np.trunc(np.sin(alpha) * self.k)
        angle = np.arcsin(n / self.k)
        cos_alpha = np.cos(alpha)
        alpha = angle * (cos_alpha > 0) + (np.pi - angle) * (cos_alpha < 0)
        delta = np.random.rand(*self.k.shape) * 2 * np.pi
        return A, alpha, delta

    @staticmethod
    @njit(fastmath=True)
    def _calc_turb(r, theta, phi, a,
                   A_rad, alpha_rad, delta_rad,
                   A_az, alpha_az, delta_az,
                   A_2d, alpha_2d, delta_2d,
                   rs, k, dk, use_slab, use_2d, component_2d):
        """
        doi.org/10.3847/1538-4357/aca892/meta
        """
        q_slab = 5 / 3
        q_2d = 8 / 3
        p = 0
        gamma = 3

        cosPsi = 1. / np.sqrt(1 + ((r - rs) * np.sin(theta) / a) ** 2)
        sinPsi = ((r - rs) * np.sin(theta) / a) / np.sqrt(1 + ((r - rs) * np.sin(theta) / a) ** 2)

        cosPsi_ = 1. / np.sqrt(1 + ((r - rs) / a) ** 2)
        sinPsi_ = ((r - rs) / a) / np.sqrt(1 + ((r - rs) / a) ** 2)

        lam_2d = 0.04 * (r / (rs / 5)) ** 0.8 * (rs / 5)
        dlamd_2d = 0.032 * (rs / (5 * r)) ** 0.2
        lam_slab = 2 * lam_2d
        dlam_slab = 2 * dlamd_2d

        coeff_slab = 1 if use_slab else 0
        coeff_2d = component_2d if use_2d else 0
        Br, Btheta, Bphi = 0., 0., 0.

        # TODO: calculation is point wise

        for mod in prange(len(k)):
            numer_slab = dk[mod, 0] * k[mod, 0] ** p

            # Radial spectrum
            B_rad = A_rad[mod, 0] * r ** (-gamma / 2)
            brk_rad = lam_slab * k[mod, 0] / np.sqrt(a * r)
            denom_rad = (1 + brk_rad ** (p + q_slab))
            spectrum_rad = np.sqrt(numer_slab / denom_rad)
            deltaB_rad = 2 * B_rad * spectrum_rad * cosPsi_ * r * np.sqrt(r * a)

            # Azimuthal spectrum
            B_az = A_az[mod, 0] * r ** (-gamma / 2)
            brk_az = lam_slab * k[mod, 0] / r
            denom_az = (1 + brk_az ** (p + q_slab))
            spectrum_az = np.sqrt(numer_slab / denom_az)
            deltaB_az = B_az * spectrum_az
            dspectrum_az = -spectrum_az * (p + q_2d) * (denom_az - 1) * (r * dlam_slab - lam_slab) / (
                    denom_az * 2 * r * lam_slab)
            ddeltaB_az = B_az * dspectrum_az + spectrum_az * B_az * (-gamma / (2 * r))

            # 2d spectrum
            B_2d = A_2d[mod, 0] * r ** (-gamma / 2)
            brk_2d = lam_2d * k[mod, 0] / r
            denom_2d = (1 + brk_2d ** (p + q_2d))
            numer_2d = dk[mod, 0] * k[mod, 0] ** (p + 1)
            spectrum_2d = np.sqrt(2 * np.pi * numer_2d / denom_2d)
            deltaB_2d = B_2d * spectrum_2d

            dspectrum_2d = -spectrum_2d * (p + q_2d) * (denom_2d - 1) * (r * dlamd_2d - lam_2d) / (
                    denom_2d * 2 * r * lam_2d)
            ddeltaB_2d = B_2d * dspectrum_2d + spectrum_2d * B_2d * (-gamma / (2 * r))

            # Polarization and phase
            phase_rad = k[mod, 0] * np.sqrt(r / a) + delta_rad[mod, 0]
            phase_az = k[mod, 0] * phi + delta_az[mod, 0]
            phase_2d = k[mod, 0] * ((r / a + phi) * np.sin(alpha_2d[mod, 0]) +
                                    theta * np.cos(alpha_2d[mod, 0])) + delta_2d[mod, 0]

            # Radial field
            Br_rad = 0
            Btheta_rad = -deltaB_rad * a * np.sin(alpha_rad[mod, 0]) * np.cos(phase_rad) / (
                    2 * r * np.sin(theta) * np.sqrt(a * r))
            Bphi_rad = deltaB_rad * a * np.cos(alpha_rad[mod, 0]) * np.cos(phase_rad) / (
                    2 * r * np.sin(theta) * np.sqrt(a * r))

            # Azimuthal field
            Br_az     = -deltaB_az * sinPsi_ * np.cos(alpha_az[mod, 0]) * np.cos(phase_az)
            Btheta_az =  deltaB_az * sinPsi_ * np.sin(alpha_az[mod, 0]) * np.cos(phase_az)
            Bphi_az = np.sin(phase_az) * sinPsi_ / k[mod, 0] * (
                np.sin(theta) * np.cos(alpha_az[mod, 0]) * (2 * deltaB_az + deltaB_az * cosPsi_ ** 2 + r * ddeltaB_az) -
                np.cos(theta) * np.sin(alpha_az[mod, 0]) * deltaB_az
            )

            # 2d field
            Br_2d = -deltaB_2d / (k[mod, 0] * r) * sinPsi * (np.cos(phase_2d) * np.cos(alpha_2d[mod, 0]) * k[mod, 0] +
                                                             np.sin(phase_2d) * cosPsi ** 2 / np.tan(theta) +
                                                             np.sin(phase_2d) / np.tan(theta))
            Btheta_2d = deltaB_2d / (r * np.sin(theta)) * cosPsi * np.sin(alpha_2d[mod, 0]) * np.cos(phase_2d) \
                        - np.sin(theta) * cosPsi / (a * r * k[mod, 0]) * (
                                ddeltaB_2d * r * (r - rs) * np.sin(phase_2d) +
                                deltaB_2d * np.sin(phase_2d) * (2 * r - rs - r * sinPsi ** 2) +
                                k[mod, 0] * r * (r - rs) / a * np.sin(alpha_2d[mod, 0]) * np.cos(phase_2d) * deltaB_2d
                        )
            Bphi_2d = -deltaB_2d / (k[mod, 0] * r) * cosPsi * (np.cos(phase_2d) * np.cos(alpha_2d[mod, 0]) * k[mod, 0] -
                                                               np.sin(phase_2d) * sinPsi ** 2 / np.tan(theta))

            # Total field
            Br += coeff_2d * Br_2d + coeff_slab * (Br_az + Br_rad)
            Btheta += coeff_2d * Btheta_2d + coeff_slab * (Btheta_az + Btheta_rad)
            Bphi += coeff_2d * Bphi_2d + coeff_slab * (Bphi_az + Bphi_rad)

        Bx, By, Bz = transformations.sphere_to_cart(Br, Btheta, Bphi, theta, phi)
        return Bx * (r > rs), By * (r > rs), Bz * (r > rs)

    def __str__(self):
        s = (
            "Parker\n"
            f"\tRegular: {self.use_reg}\n"
            f"\tMagnitude: {self.magnitude}\n"
            f"\tHCS: {self.use_hcs}\n"
            f"\tPolarity: {self.polarity}\n"
            f"\tTurbulence: {self.use_turb}"
        )
        if self.use_turb:
            s += (
                f"\n\tMin wave length: {self.log_kmin}"
                f"\n\tMax wave length: {self.log_kmax}"
                f"\n\tNumber of waves: {self.num_turb}"
                f"\n\tTurbulence coefficient: {self.coeff_turb}"
                f"\n\t2D coefficient: {self.coeff_2d}"
                f"\n\tUsing Slab: {self.use_slab}"
                f"\n\tUsing 2D: {self.use_2d}"
            )
        return s
