from datetime import datetime
from pathlib import Path
import numpy as np

from gtsimulation.common import Units, Regions
from gtsimulation.magnetic_field import AbsBfield
from gtsimulation.magnetic_field.magnetosphere.Functions import transformations
from gtsimulation.magnetic_field.magnetosphere.Functions.gauss import LoadGaussCoeffs
from . import t89, t96, ts05, t15B
from ._inputs import load_inputs


class Tsyganenko(AbsBfield):
    """
    Tsyganenko empirical model of the external magnetospheric field.

    Parameters
    ----------
    date : datetime, optional
        Observation time in UTC. Defaults to 2000-01-01.
    ModCode : {"89", "96", "05", "15B"}, optional
        Model version. Defaults to "96". Use "05" for TS05.

    Notes
    -----
    TS05 is valid sunward of GSM x = -15 Earth radii. Its bundled five-minute
    `OMNI records <https://geo.phys.spbu.ru/~tsyganenko/TS05_data_and_stuff/>`_
    span 2020-01-01 00:50 to 2025-12-31 23:55 UTC. For times between consecutive
    five-minute samples, TS05 uses the next sample. Initialization and
    ``update_state`` raise ``ValueError`` for gaps and dates outside this range.

    Examples
    --------
    >>> from datetime import datetime
    >>> from gtsimulation.magnetic_field.magnetosphere import Tsyganenko
    >>> field = Tsyganenko(date=datetime(2023, 1, 3, 12), ModCode="05")
    """
    to_meters = Units.RE2m

    def __init__(self, date: datetime = datetime(2000, 1, 1), ModCode="96"):
        super().__init__()
        self.ModelName = "Tsyganenko"
        self.Region = Regions.Magnetosphere
        self.mod_code = str(ModCode)
        directory = Path(__file__).resolve().parent
        if self.mod_code == "05":
            self.T_input = load_inputs(directory / "T_input05_short.npz")
        elif self.mod_code == "15B":
            self.T_input = load_inputs(directory / "T_input15B_short.npz")
        elif self.mod_code in ["89", "96"]:
            self.T_input = load_inputs(directory / "T_input_short.npz")
        else:
            raise ValueError("Unknown Tsyganenko model.")
        if not self.T_input['date'][0] <= date <= self.T_input['date'][-1]:
            raise ValueError(f"Input date must be between {self.T_input['date'][0]} and {self.T_input['date'][-1]}.")
        self.__set_psi_ind(date)

    def __set_psi_ind(self, date):
        self.parmod = self._get_ind(date)
        self.Date = date
        self.year = self.Date.year
        self.doy = self.Date.timetuple().tm_yday
        self.sec = self.Date.second + 60 * self.Date.minute + 3600 * self.Date.hour
        self.DTnum = self.Date.toordinal()  # + 366
        self.ps = self._get_psi()
        if self.mod_code == "15B":
            self._t15b_state = t15B.prepare_t15B(self.parmod, self.ps)

    def _get_psi(self):
        self.g, self.h, _ = LoadGaussCoeffs(self.Date)
        # Direction of the centered geomagnetic dipole in GEO
        dipole_geo = transformations.get_dipole_direction(
            self.g, self.h
        )
        # Transform dipole direction GEO -> GSM
        x, _, _ = transformations.geo2gsm(
            dipole_geo[0],
            dipole_geo[1],
            dipole_geo[2],
            self.year,
            self.doy,
            self.sec,
            self.g,
            self.h
        )
        # In GSM coordinates: D_x = sin(psi)
        psi = np.arcsin(np.clip(x, -1.0, 1.0))
        return psi

    def _get_ind(self, date):
        dates = self.T_input["date"]
        if self.mod_code == "05":
            time = np.datetime64(date)
            i = dates.searchsorted(time)
            if i == len(dates) or time < dates[0]:
                raise ValueError("Date outside TS05 input range.")
            if dates[i] != time and dates[i] - dates[i - 1] > np.timedelta64(5, "m"):
                raise ValueError("Gap in TS05 input data.")
            return self.T_input["T05_input"][i]

        ia = np.argmax(dates >= date)
        match self.mod_code:
            case "89":
                return self.T_input['T89_input'][ia]
            case "96":
                return self.T_input['T96_input'][ia].astype(np.float32)
            case "15B":
                return self.T_input["T15B_input"][ia].astype(np.float32)
            case _:
                return None

    def calc_field(self, x, y, z):
        X, Y, Z = transformations.geo2gsm(x, y, z, self.year, self.doy, self.sec, self.g, self.h)
        Bx, By, Bz = 0, 0, 0
        if self.mod_code == "89":
            Bx, By, Bz = t89.t89(self.parmod, self.ps, X, Y, Z)
        elif self.mod_code == "96":
            Bx, By, Bz = t96.t96(self.parmod, self.ps, X, Y, Z)
        elif self.mod_code == "05":
            Bx, By, Bz = ts05.ts05(self.parmod, self.ps, X, Y, Z)
        elif self.mod_code == "15B":
            Bx, By, Bz = t15B.t15B(self._t15b_state, self.ps, X, Y, Z)

        Bx, By, Bz = transformations.geo2gsm(Bx, By, Bz, self.year, self.doy, self.sec, self.g, self.h, inverse=True)
        return Bx, By, Bz

    def update_state(self, new_date):
        self.__set_psi_ind(new_date)

    def __str__(self):
        return (
            "Tsyganenko\n"
            f"\tMode: {self.mod_code}\n"
            f"\tPsi: {self.ps}"
        )
