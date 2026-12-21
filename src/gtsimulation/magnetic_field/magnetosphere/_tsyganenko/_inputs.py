"""Lossless storage of the Tsyganenko input time series."""

import numpy as np


def save_inputs(path, data):
    """Store the first timestamp, successive time differences and parameter columns."""
    dates = data["date"].astype(np.int64)
    columns = {name: data[name].T.copy() for name in data.dtype.names[1:]}
    np.savez_compressed(path, schema=data[:0], date=np.diff(dates, prepend=0), **columns)


def load_inputs(path):
    """Restore the structured array with its original field names, shapes and types."""
    with np.load(path) as archive:
        dates = archive["date"].cumsum()
        data = np.empty(len(dates), dtype=archive["schema"].dtype)
        data["date"] = dates
        for name in data.dtype.names[1:]:
            data[name] = archive[name].T
    return data
