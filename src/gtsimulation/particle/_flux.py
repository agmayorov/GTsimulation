import copy
from collections.abc import Sequence, Iterable

import numpy as np

from gtsimulation.particle.generator import AbsDistribution, AbsSpectrum, GeneratorModes
from gtsimulation.particle import CRParticle


class Flux(Sequence):
    def __init__(self, Spectrum: AbsSpectrum, Distribution: AbsDistribution, Names=None, PDGcode=None, Nevents: int = 1,
                 V0=None, Mode: GeneratorModes | str = GeneratorModes.Inward, *args, **kwargs):
        self.Mode = Mode if isinstance(Mode, GeneratorModes) else GeneratorModes[Mode]
        self.Nevents = Nevents
        self.name = Names
        self.pdg_code = PDGcode
        self._generate_by_name = Names is not None and PDGcode is None
        self.V0 = V0
        self.particles = []
        self.r = []
        self.v = []
        self.kinetic_energy = None
        self._spectrum = Spectrum
        self._spectrum.flux = self
        self._distribution = Distribution
        self._distribution.flux = self

    def generate(self):
        self.particles.clear()
        self.generate_particles()
        self.generate_coordinates()
        self.generate_energy_spectrum()
        for i in range(self.Nevents):
            self.particles[i].coordinates = self.r[i]
            self.particles[i].velocities = self.v[i]
            self.particles[i].T = self.kinetic_energy[i]
            self.particles[i].E = self.kinetic_energy[i] + self.particles[i].M

    def generate_particles(self):
        if self.name is None and self.pdg_code is None:
            self.name = ['proton'] * self.Nevents
            self.pdg_code = [2212] * self.Nevents
            proton = CRParticle(PDG=2212)
            self.particles = [copy.deepcopy(proton) for _ in range(self.Nevents)]
        elif self._generate_by_name:
            if isinstance(self.name, (Iterable, Sequence)) and not isinstance(self.name, str):
                if len(self.name) == self.Nevents:
                    unique_name, index_inverse = np.unique(self.name, return_inverse=True)
                    unique_particles = [CRParticle(Name=name) for name in unique_name]
                    self.particles = [copy.deepcopy(unique_particles[index]) for index in index_inverse]
                    self.pdg_code = [particle.PDG for particle in self.particles]
                else:
                    raise Exception("Wrong number of particles")
            else:
                cr_particle = CRParticle(Name=self.name)
                self.particles = [copy.deepcopy(cr_particle) for _ in range(self.Nevents)]
                self.name = [cr_particle.Name] * self.Nevents
                self.pdg_code = [cr_particle.PDG] * self.Nevents
        else:
            if isinstance(self.pdg_code, (Iterable, Sequence)) and not isinstance(self.pdg_code, int):
                if len(self.pdg_code) == self.Nevents:
                    unique_pdg_code, index_inverse = np.unique(self.pdg_code, return_inverse=True)
                    unique_particles = [CRParticle(PDG=pdg_code) for pdg_code in unique_pdg_code]
                    self.particles = [copy.deepcopy(unique_particles[index]) for index in index_inverse]
                    self.name = [particle.Name for particle in self.particles]
                else:
                    raise Exception("Wrong number of particles")
            else:
                cr_particle = CRParticle(PDG=self.pdg_code)
                self.particles = [copy.deepcopy(cr_particle) for _ in range(self.Nevents)]
                self.name = [cr_particle.Name] * self.Nevents

    def generate_coordinates(self, *args, **kwargs):
        self.r, self.v = self._distribution.generate_coordinates(*args, **kwargs)

    def generate_energy_spectrum(self, *args, **kwargs):
        self.kinetic_energy = self._spectrum.generate_energy_spectrum(*args, **kwargs)

    def __getitem__(self, item):
        return self.particles[item]

    def __len__(self):
        return len(self.particles)

    def __str__(self):
        s = f"\n\tNumber of particles: {self.Nevents}"
        if self.name is not None:
            s += f"\n\tParticles: {np.unique(self.name)}"
        s += (
            f"\n\tV: {self.V0 if self.V0 is not None else 'Isotropic'}"
            f"\n\tSpectrum: {self._spectrum}"
            f"\n\tDistribution: {self._distribution}"
        )
        return s


class FluxPitchPhase(Flux):
    def __init__(self, Bfield, Pitch=None, Phase=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Pitch = Pitch
        self.Phase = Phase
        self.Bfield = Bfield

    def __str__(self):
        return super().__str__() + (
            f"\n\tPitch Angle: {self.Pitch} [rad]"
            f"\n\tPhase Angles: {self.Phase} [rad]"
        )


class GyroCenterFlux(Flux):
    def __init__(self, Bfield, Pitchd, Phased, CooGyr, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coo_gyr = CooGyr

        if isinstance(Pitchd, np.ndarray):
            if len(Pitchd) == self.Nevents:
                self.pitchd = Pitchd[:, np.newaxis]
            else:
                raise Exception("Wrong number of pitch angles")
        else:
            self.pitchd = np.array([Pitchd] * self.Nevents)[:, np.newaxis]

        if isinstance(Phased, np.ndarray):
            if len(Phased) == self.Nevents:
                self.phased = Phased[:, np.newaxis]
            else:
                raise Exception("Wrong number of phase angles")
        else:
            self.phased = np.array([Phased] * self.Nevents)[:, np.newaxis]

        self.B = np.array(Bfield.get_field(*self.coo_gyr)) * 1e9
        self.Bm = np.linalg.norm(self.B)
        if not np.isfinite(self.Bm) or self.Bm == 0:
            raise ValueError("GyroCenterFlux requires a finite nonzero magnetic field")

    def generate(self):
        self.generate_particles()
        self.generate_energy_spectrum()
        masses = np.array([particle.M for particle in self.particles])
        charges = np.array([int(particle.Z) for particle in self.particles])

        r_lar = self.larmor(self.kinetic_energy, self.Bm, masses, charges, self.pitchd.flatten())[:, np.newaxis]
        B3 = self.B / self.Bm
        # Preserve the phase origin without dividing by the x component of B.
        B1 = np.cross(B3, [0., B3[2], -B3[1]])
        if B3[0] < 0:
            B1 = -B1
        if np.linalg.norm(B1) == 0:
            B1 = np.array([0., 1., 0.])
        else:
            B1 /= np.linalg.norm(B1)
        B2 = np.cross(B3, B1)

        pitch = np.deg2rad(self.pitchd)
        phase = np.deg2rad(self.phased)
        transverse = np.cos(phase) * B1 + np.sin(phase) * B2
        sin_pitch = np.where(self.pitchd == 180, 0., np.sin(pitch))
        init_v = sin_pitch * transverse + np.cos(pitch) * B3
        offset = np.cross(transverse, B3) * r_lar
        init_coo = self.coo_gyr - offset
        self.v = init_v
        self.r = init_coo
        for i in range(self.Nevents):
            self.particles[i].coordinates = self.r[i]
            self.particles[i].velocities = self.v[i]
            self.particles[i].T = self.kinetic_energy[i]
            self.particles[i].E = self.kinetic_energy[i] + self.particles[i].M

    @staticmethod
    def larmor(T, Bm, M, Z, pitchd):
        """
        :param T: kinetic energy in MeV
        :param Bm: Magnetic field intensity in nT
        :param M:  mass in MeV
        :param Z: charge number
        :param pitchd: pitch angle in degree

        :return: Output larmor radius in m
        """
        cc = 299_792_458.
        sin_pitch = np.where(pitchd == 180, 0., np.sin(np.deg2rad(pitchd)))
        return (np.sqrt((T + M) ** 2 - M ** 2) * 1e6 / cc * sin_pitch) / (Z * Bm * 1e-9)

    def __str__(self):
        return super().__str__() + (
            f"\n\tGyroCenter Coordinates: {self.coo_gyr} [m]"
            f"\n\tPitch Angle: {self.pitchd} [deg]"
            f"\n\tPhase Angles: {self.phased} [deg]"
        )
