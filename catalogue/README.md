# ZTF contact-binary catalogue

`catalogue.csv.xz` is the machine-readable catalogue released with this
article: one row per contact-binary system, 164,894 rows. Unpack with
`xz -dc catalogue.csv.xz > catalogue.csv`, or read it directly with
`read_catalogue.py`.

## Membership

A system is included when its light-curve solution passed the PHOEBE
physical-consistency check, has a non-zero final effective sample size, and
satisfies max R-hat <= 1.15. The reduced chi-squared flag is not part of the
selection: values above unity reflect the propagated formal photometric errors
rather than fit quality, so high-chi2 systems are kept and flagged by the
`chi2_nu` column.

## Columns

| column | meaning |
|---|---|
| `object_id` | Gaia DR3 source id, **as a string of digits** |
| `ra`, `dec` | degrees, ICRS |
| `n_obs` | number of g-band observations in the light curve |
| `<param>_med`, `<param>_lo`, `<param>_hi` | 50th, 16th and 84th posterior percentiles |
| `r2` | coefficient of determination of the neural-network reconstruction |
| `chi2_nu` | reduced chi-squared at the posterior median (formal errors) |
| `rhat_max` | worst replicate-consistency statistic over the parameters |

The nine fitted parameters, in column order:

| parameter | meaning |
|---|---|
| `Fillout_factor` | Roche-lobe fill-out factor f |
| `Mass_ratio` | mass ratio q = M2/M1 |
| `Inclination` | orbital inclination in degrees |
| `T_secondary` | temperature ratio T2/T1 |
| `t_primary` | primary temperature T1 in units of 10^4 K |
| `Spot_lat` | spot latitude in degrees, given as co-latitude from the rotation axis |
| `Spot_lon` | spot longitude in degrees |
| `Spot_radius` | angular spot radius in degrees |
| `Spot_temp_factor` | spot temperature ratio Ts/T1 |

`object_id` is written as text because Gaia source ids (15 to 19 digits) are not
representable exactly as float64: casting the column through a float rounds the
ids and makes them unmatchable against Gaia. Use `dtype=str` in pandas or
`TEXT` in SQL.

## Reading the catalogue

`read_catalogue.py` uses only pandas and sets the identifier dtype for you:

```python
from read_catalogue import read_catalogue, validate
df = read_catalogue("catalogue.csv.xz")
print(validate(df))
print(df[["object_id", "ra", "dec", "Fillout_factor_med"]].head())
```

Or from the command line:

```bash
pip install pandas
python read_catalogue.py catalogue.csv.xz
```

The command prints the number of rows, the number of columns, and the dtype and
first value of `object_id`.

## Caveats

The posterior widths of `Spot_lat` and `Spot_temp_factor` are comparable to
their priors (contraction ratios 1.09 and 1.13), so their population
distributions are prior-dominated. All uncertainties are formal posterior
widths, not total error budgets.
