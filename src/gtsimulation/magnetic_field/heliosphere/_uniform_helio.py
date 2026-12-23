import numpy as np
from numba import njit

from gtsimulation.common import Units, Regions
from gtsimulation.magnetic_field import AbsBfield


class UniformHelio(AbsBfield):
    """
    Uniform heliospheric magnetic field with periodic slab and 2D turbulence.

    Use this model to study particle transport in a fixed Cartesian frame
    and isolate the effects of each turbulence component. The regular field
    points along the positive z-axis and has a strength of ``B0``. Both
    turbulent components perturb the field in the xy-plane. The slab
    component varies only with z and the 2D component only with x and y.

    The model generates a static realization of each enabled component at
    initialization using inverse Fourier transforms with random phases.
    It samples the periodic grids by linear interpolation for slab turbulence
    and bilinear interpolation for 2D turbulence.

    Parameters
    ----------
    B0 : float, default=6
        Strength of the uniform background field in nT. Must be positive.
    turbulence_level : float, default=1
        Ratio of the total magnetic variance to ``B0²``. Must be nonnegative.
        Set to 0 for the uniform background field alone.
    fraction_2d : float, default=0.8
        Fraction of the turbulent variance in the 2D component, from 0
        (slab only) to 1 (2D only). The remainder goes to the slab component.
    q : float, default=1
        Spectral index of the energy-containing range of the 2D spectrum.
    nu : float, default=5/3
        Inertial-range spectral index of both components.
    p : float, default=2.61
        Dissipation-range spectral index of the slab spectrum.

    Notes
    -----
    For the slab and 2D spectra and the range of turbulence parameters
    at 1 AU, see Els et al. [1]_ (Eqs. 4–5 and Table 1).

    The slab generator synthesizes the magnetic field directly. The 2D
    generator first constructs a vector potential in Fourier space and
    takes its curl. After the inverse Fourier transform, each component
    is scaled so that ``var(Bx) + var(By)`` on its grid equals its share of
    ``B0² * turbulence_level``. The defaults give 28.8 nT² for 2D and
    7.2 nT² for slab. Components with zero variance require no grid.

    References
    ----------
    .. [1] Els, P. L., Engelbrecht, N. E., Lang, J. T., and Strauss, R. D.
           (2024). The Diffusion Tensor of Protons at 1 au: Comparing
           Simulation, Observation, and Theory. The Astrophysical Journal,
           975, 134. https://doi.org/10.3847/1538-4357/ad7c44

    Examples
    --------
    Sample the background field with slab turbulence only.
    Coordinates are in AU and the returned field components are in nT.

    >>> from gtsimulation.magnetic_field.heliosphere import UniformHelio
    >>> model = UniformHelio(fraction_2d=0)
    >>> bx, by, bz = model.calc_field(0.0, 0.0, 0.01)
    """

    to_meters = Units.AU2m

    def __init__(
            self,
            B0=6.,
            turbulence_level=1.,
            fraction_2d=0.8,
            q=1,
            nu=5/3,
            p=2.61,
    ):
        super().__init__()

        self.Region = Regions.Heliosphere
        self.ModelName = "UniformHelio"

        self.B0 = B0
        self.turbulence_level = turbulence_level
        self.fraction_2d = fraction_2d

        self.q = q
        self.nu = nu
        self.p = p

        # Largest scale, inertial and dissipation range onsets, smallest scale (AU).
        self.l0_slab = 3.51 * 1e7 / Units.AU2km
        self.l1_slab = 4.5 * 1e6 / Units.AU2km
        self.l2_slab = 1.98 * 1e3 / Units.AU2km
        self.l3_slab = 300 / Units.AU2km

        self.l0_2d = 1.38 * 1e7 / Units.AU2km
        self.l1_2d = 1e6 / Units.AU2km
        self.l3_2d = 3.6 * 1e4 / Units.AU2km

        self.Nz = 2 ** 19
        self.Nx = self.Ny = 2 ** 12

        variance = B0 ** 2 * turbulence_level
        variance_slab = variance * (1 - fraction_2d)
        variance_2d = variance * fraction_2d

        self.Bx_slab = self.By_slab = None
        self.Bx_2d = self.By_2d = None
        if variance_slab > 0:
            self.Bx_slab, self.By_slab = self._generate_slab(variance_slab)
        if variance_2d > 0:
            self.Bx_2d, self.By_2d = self._generate_2d(variance_2d)

    @staticmethod
    def _normalize(Bx, By, variance):
        scale = np.sqrt(variance / (np.var(Bx) + np.var(By)))
        Bx *= scale
        By *= scale
        return Bx, By

    def _generate_slab(self, variance):
        N = self.Nz
        h = self.l0_slab / N
        k = 2 * np.pi / self.l0_slab * np.arange(N) + 1e-12
        amplitude = np.sqrt(N * self.calc_spectrum_slab(k) / (2 * h))
        phase_x, phase_y = np.exp(2j * np.pi * np.random.rand(2, N))
        Bx = np.fft.ifft(amplitude * phase_x).real.copy()
        By = np.fft.ifft(amplitude * phase_y).real.copy()
        return self._normalize(Bx, By, variance)

    def calc_spectrum_slab(self, k_par):
        return self._calc_spectrum_slab(k_par, self.nu, self.p, self.l0_slab, self.l1_slab, self.l2_slab, self.l3_slab)

    @staticmethod
    @njit(fastmath=True)
    def _calc_spectrum_slab(k, s, p, l0, l1, l2, l3):
        k0 = 2 * np.pi / l0
        k1 = 2 * np.pi / l1
        k2 = 2 * np.pi / l2
        k3 = 2 * np.pi / l3

        return 1 * (k0 <= k) * (k < k1) + \
            (l1 * k / (2 * np.pi)) ** (-s) * (k1 <= k) * (k < k2) + \
            (l1 / l2) ** (-s) * (l2 * k / (2 * np.pi)) ** (-p) * (k2 <= k) * (k <= k3)

    def _generate_2d(self, variance):
        N = self.Ny
        h = self.l0_2d / N
        kx = 2 * np.pi / self.l0_2d * np.arange(N) + 1e-12
        ky = kx[:, None]
        k = np.sqrt(kx ** 2 + ky ** 2)
        A_m = self.calc_spectrum_2d(k) / k ** 3
        phase_x, phase_y = np.exp(2j * np.pi * np.random.rand(2, N))
        Z_m = np.sqrt(N * A_m / (2 * h)) * phase_x
        Z_m *= phase_y[:, None]
        del k, A_m

        Bx = np.fft.ifft2(ky * Z_m).real.copy()
        By = np.fft.ifft2(-kx * Z_m).real.copy()
        return self._normalize(Bx, By, variance)

    def calc_spectrum_2d(self, k_perp):
        return self._calc_spectrum_2d(k_perp, self.nu, self.q, self.l0_2d, self.l1_2d, self.l3_2d)

    @staticmethod
    @njit(fastmath=True)
    def _calc_spectrum_2d(k, s, q, l0, l1, l3):
        k0 = 2 * np.pi / l0
        k1 = 2 * np.pi / l1
        k3 = 2 * np.pi / l3

        return (l0 * k / (2 * np.pi)) ** (-q) * (k0 <= k) * (k < k1) + \
            (l0 / l1) ** (-q) * (l1 * k / (2 * np.pi)) ** (-s) * (k1 <= k) * (k <= k3)

    def update_state(self, new_date):
        pass

    def calc_field(self, x, y, z):
        Bx, By = self._calc_turb(
            x, y, z,
            self.Bx_slab, self.By_slab, self.l0_slab,
            self.Bx_2d, self.By_2d, self.l0_2d,
        )
        return Bx, By, self.B0

    @staticmethod
    @njit(fastmath=True)
    def _calc_turb(x, y, z, Bx_slab, By_slab, l0_slab, Bx_2d, By_2d, l0_2d):
        def periodic_cell(coord, length, size):
            pos = (coord % length) / length * size
            i = int(pos)
            return i % size, (i + 1) % size, pos - i

        def bilinear(grid, x_cell, y_cell):
            x0, x1, dx = x_cell
            y0, y1, dy = y_cell
            lower = (1 - dx) * grid[x0, y0] + dx * grid[x1, y0]
            upper = (1 - dx) * grid[x0, y1] + dx * grid[x1, y1]
            return (1 - dy) * lower + dy * upper

        Bx, By = 0., 0.
        if Bx_slab is not None:
            z0, z1, dz = periodic_cell(z, l0_slab, len(Bx_slab))
            Bx = (1 - dz) * Bx_slab[z0] + dz * Bx_slab[z1]
            By = (1 - dz) * By_slab[z0] + dz * By_slab[z1]

        if Bx_2d is not None:
            Nx, Ny = Bx_2d.shape
            x_cell = periodic_cell(x, l0_2d, Nx)
            y_cell = periodic_cell(y, l0_2d, Ny)
            Bx += bilinear(Bx_2d, x_cell, y_cell)
            By += bilinear(By_2d, x_cell, y_cell)

        return Bx, By

    def __str__(self):
        return (
            f"{self.ModelName}\n"
            f"\tB0: {self.B0} nT\n"
            f"\tTurbulence level: {self.turbulence_level}\n"
            f"\t2D variance fraction: {self.fraction_2d}\n"
            f"\tq: {self.q}\n"
            f"\tnu: {self.nu}\n"
            f"\tp: {self.p}"
        )
