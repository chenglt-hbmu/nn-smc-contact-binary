#!/usr/bin/env python3
"""Reader for the ZTF contact-binary catalogue released with this article.

The catalogue is distributed as ``catalogue.csv.xz`` (164,894 systems, one row
per system).  Its summary columns are:

``object_id``
    Gaia DR3 source identifier, stored as a string of digits (15 to 19 digits).
    It must NOT be parsed as a number: source ids longer than about 16 digits
    are not representable exactly as a float64, and casting through a float
    rounds the ids and makes them unmatchable against Gaia.
``ra``, ``dec``
    Sky position in degrees (ICRS).
``n_obs``
    Number of g-band observations in the light curve.
``<param>_med``, ``<param>_lo``, ``<param>_hi``
    50th, 16th and 84th posterior percentiles for each of the nine fitted
    parameters:

    * ``Fillout_factor`` -- Roche-lobe fill-out factor f
    * ``Mass_ratio`` -- q = M2 / M1
    * ``Inclination`` -- orbital inclination in degrees
    * ``T_secondary`` -- T2 / T1
    * ``t_primary`` -- T1 in units of 10^4 K
    * ``Spot_lat`` -- spot latitude in degrees, given as co-latitude from the
      rotation axis
    * ``Spot_lon`` -- spot longitude in degrees
    * ``Spot_radius`` -- angular spot radius in degrees
    * ``Spot_temp_factor`` -- spot temperature ratio Ts / T1

``r2``
    Coefficient of determination of the neural-network reconstruction.
``chi2_nu``
    Reduced chi-squared at the posterior median using formal photometric
    errors.  Values above unity are expected because the formal errors omit a
    photometric error floor; the column is a flag, not a membership cut.
``rhat_max``
    Largest replicate-consistency statistic over the parameters.

Example
-------
>>> from read_catalogue import read_catalogue
>>> df = read_catalogue("catalogue.csv.xz")
>>> df.shape
(164894, 34)
>>> df["object_id"].iloc[0]
'430677884271678976'

The command-line entry point prints a short validation summary:

    python read_catalogue.py catalogue.csv.xz
"""

from __future__ import annotations

import argparse
from pathlib import Path

PARAMETERS = (
    "Fillout_factor",
    "Mass_ratio",
    "Inclination",
    "T_secondary",
    "t_primary",
    "Spot_lat",
    "Spot_lon",
    "Spot_radius",
    "Spot_temp_factor",
)

PARAMETER_DESCRIPTIONS = {
    "Fillout_factor": "Roche-lobe fill-out factor f",
    "Mass_ratio": "mass ratio q = M2/M1",
    "Inclination": "orbital inclination (deg)",
    "T_secondary": "temperature ratio T2/T1",
    "t_primary": "primary temperature T1 (10^4 K)",
    "Spot_lat": "spot co-latitude (deg)",
    "Spot_lon": "spot longitude (deg)",
    "Spot_radius": "spot angular radius (deg)",
    "Spot_temp_factor": "spot temperature ratio Ts/T1",
}

STATISTICS = ("r2", "chi2_nu", "rhat_max")

COLUMNS = (
    ["object_id", "ra", "dec", "n_obs"]
    + [
        f"{name}_{suffix}"
        for name in PARAMETERS
        for suffix in ("med", "lo", "hi")
    ]
    + list(STATISTICS)
)

EXPECTED_ROWS = 164_894


def read_catalogue(path, columns=None):
    """Read ``catalogue.csv.xz`` into a pandas DataFrame.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the catalogue file.  Both plain CSV and xz-compressed CSV are
        accepted; compression is inferred from the file name.
    columns : sequence of str, optional
        Subset of columns to read.  ``object_id`` is always kept with the
        original string dtype.

    Returns
    -------
    pandas.DataFrame
        The catalogue with ``object_id`` as a string column.
    """
    import pandas as pd

    path = Path(path)
    dtype = {"object_id": str}
    usecols = None
    if columns is not None:
        usecols = list(dict.fromkeys(["object_id", *columns]))
    df = pd.read_csv(path, dtype=dtype, usecols=usecols, compression="infer")
    if "object_id" in df.columns:
        # Guarantee text even if a caller selected columns in an unusual way.
        df["object_id"] = df["object_id"].astype(str)
    return df


def validate(df, expected_rows=None):
    """Check the catalogue invariants and return a dictionary summary."""
    expected_rows = EXPECTED_ROWS if expected_rows is None else expected_rows
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if len(df) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {len(df)}")
    ids = df["object_id"].astype(str)
    if not ids.str.fullmatch(r"\d{15,19}").all():
        raise ValueError("object_id contains non-digit or malformed identifiers")
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "object_id_dtype": str(df["object_id"].dtype),
        "object_id_sample": str(ids.iloc[0]),
    }


def _main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path",
        nargs="?",
        default="catalogue.csv.xz",
        help="path to catalogue.csv.xz (default: %(default)s)",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=0,
        help="also print the first N rows",
    )
    args = parser.parse_args()

    df = read_catalogue(args.path)
    summary = validate(df)
    print(f"rows: {summary['rows']}")
    print(f"columns: {summary['columns']}")
    print(
        "object_id: dtype=%s, first=%s"
        % (summary["object_id_dtype"], summary["object_id_sample"])
    )
    if args.head:
        with __import__("pandas").option_context(
            "display.max_columns", None, "display.width", 200
        ):
            print(df.head(args.head).to_string(index=False))


if __name__ == "__main__":
    _main()
