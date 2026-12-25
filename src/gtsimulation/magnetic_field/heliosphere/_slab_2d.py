import numpy as np
from numba import njit

from gtsimulation.common import Units, Regions
from gtsimulation.magnetic_field import AbsBfield


class Slab2D(AbsBfield):
    """
    Magnetostatic slab + 2D turbulence based on the model of Els et al. [1]_.

    The model superposes transverse magnetic fluctuations on a uniform
    background field directed along the positive z-axis. Both turbulent
    components lie in the xy-plane. Slab fluctuations vary only along the
    background field (z), while 2D fluctuations vary only across it (x, y).

    Varying ``fraction_2d`` at fixed ``B0`` and ``turbulence_level`` lets you
    study how the spatial structure of turbulence affects particle transport
    at the same total turbulent energy.

    Parameters
    ----------
    B0 : float, optional
        Strength of the uniform background field in nT. Must be positive.
    turbulence_level : float, optional
        Ratio of the total turbulent magnetic variance to ``B0²``. Must be
        nonnegative. Zero gives the uniform background field alone.
    fraction_2d : float, optional
        Fraction of the turbulent energy in the 2D component, from 0
        (slab only) to 1 (2D only). The remainder goes to the slab component.
    q : float, optional
        Spectral index of the energy-containing range of the 2D spectrum.
    nu : float, optional
        Inertial-range spectral index of both components.
    p : float, optional
        Dissipation-range spectral index of the slab spectrum.

    Notes
    -----
    The defaults follow the nominal solar wind parameters in Table 1 of
    Els et al. [1]_. The spectral indices determine how energy is distributed
    across spatial scales within each component (Eqs. 4 and 5). Each
    component is normalized to its share of ``B0² * turbulence_level``.

    Each free Fourier mode has an independent random phase. The resulting
    field is static and periodic. Taking the curl of a vector potential makes
    the 2D field divergence-free in Fourier space. Bilinear interpolation
    between grid points preserves this property only approximately.

    References
    ----------
    .. [1] Els, P. L., Engelbrecht, N. E., Lang, J. T., and Strauss, R. D.
           (2024). The Diffusion Tensor of Protons at 1 au: Comparing
           Simulation, Observation, and Theory. The Astrophysical Journal,
           975, 134. https://doi.org/10.3847/1538-4357/ad7c44

    Examples
    --------
    Increase the slab share of the turbulent energy by reducing the 2D share.
    Coordinates are in AU and the returned field components are in nT.

    >>> from gtsimulation.magnetic_field.heliosphere import Slab2D
    >>> model = Slab2D(fraction_2d=0.6)
    >>> bx, by, bz = model.calc_field(0.0, 0.0, 0.01)
    """

    to_meters = Units.AU

    def __init__(
            self,
            B0=6.27,
            turbulence_level=15.91 / 6.27 ** 2,
            fraction_2d=0.8,
            q=1,
            nu=5/3,
            p=2.61,
    ):
        super().__init__()

        self.Region = Regions.Heliosphere
        self.ModelName = "Slab2D"

        self.B0 = B0
        self.turbulence_level = turbulence_level
        self.fraction_2d = fraction_2d

        self.q = q
        self.nu = nu
        self.p = p

        # Table 1 gives lengths in km. Fig. 1 gives the shortest wavelengths in AU.
        self.l0_slab = 3.51e7 / Units.AU2km
        self.l1_slab = 4.47e6 / Units.AU2km
        self.l2_slab = 1.83e3 / Units.AU2km
        self.l3_slab = 2.0e-6  # 299 km

        self.l0_2d = 1.38e7 / Units.AU2km
        self.l1_2d = 1.10e6 / Units.AU2km
        self.l3_2d = 2.4e-4  # 35900 km

        # Periods along and across the background field in AU.
        self.Lz = 10.
        self.Lxy = 1.
        self.Nz = 2 ** 23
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
        h = self.Lz / N
        k = 2 * np.pi * np.fft.rfftfreq(N, d=h)
        k[0] = np.inf  # Exclude the zero mode before evaluating negative powers.
        amplitude = np.sqrt(self._calc_spectrum_slab(
            k, self.nu, self.p, self.l0_slab, self.l1_slab, self.l2_slab, self.l3_slab
        ))
        amplitude[N // 2] = 0  # Omit the Nyquist mode as in the 2D grid.

        # Keep the random draw order for both polarizations and the 2D field.
        phase_x, phase_y = np.exp(2j * np.pi * np.random.rand(2, N)[:, :len(k)])
        Bx = np.fft.irfft(amplitude * phase_x)
        By = np.fft.irfft(amplitude * phase_y)
        return self._normalize(Bx, By, variance)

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
        N = self.Nx
        h = self.Lxy / N
        kx = 2 * np.pi * np.fft.fftfreq(N, d=h)[:, None]
        ky = 2 * np.pi * np.fft.rfftfreq(N, d=h)
        k = np.sqrt(kx ** 2 + ky ** 2)
        k[0, 0] = np.inf  # Exclude the zero mode before dividing by k³.
        amplitude = np.sqrt(self._calc_spectrum_2d(
            k, self.nu, self.q, self.l0_2d, self.l1_2d, self.l3_2d
        ) / k ** 3)
        Az_k = amplitude * np.exp(2j * np.pi * np.random.rand(*amplitude.shape))

        # Hermitian symmetry of the vector potential at ky = 0.
        m = np.arange(1, N // 2)
        Az_k[-m, 0] = Az_k[m, 0].conj()
        # Omit Nyquist modes whose derivative has no unique sign.
        Az_k[N // 2, :] = 0
        Az_k[:, N // 2] = 0

        Bx = np.fft.irfft2(1j * ky * Az_k)
        By = np.fft.irfft2(-1j * kx * Az_k)
        return self._normalize(Bx, By, variance)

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
        """
        Calculate the magnetic field at a point in the periodic domain.

        Parameters
        ----------
        x, y, z : float
            Cartesian coordinates in astronomical units (AU).

        Returns
        -------
        Bx, By, Bz : float
            Cartesian magnetic field components in nanotesla (nT).
        """
        Bx, By = self._calc_turb(
            x, y, z,
            self.Bx_slab, self.By_slab, self.Lz,
            self.Bx_2d, self.By_2d, self.Lxy,
        )
        return Bx, By, self.B0

    @staticmethod
    @njit(fastmath=True)
    def _calc_turb(x, y, z, Bx_slab, By_slab, Lz, Bx_2d, By_2d, Lxy):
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
            z0, z1, dz = periodic_cell(z, Lz, len(Bx_slab))
            Bx = (1 - dz) * Bx_slab[z0] + dz * Bx_slab[z1]
            By = (1 - dz) * By_slab[z0] + dz * By_slab[z1]

        if Bx_2d is not None:
            Nx, Ny = Bx_2d.shape
            x_cell = periodic_cell(x, Lxy, Nx)
            y_cell = periodic_cell(y, Lxy, Ny)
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
