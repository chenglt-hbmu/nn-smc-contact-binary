# NN-SMC sampler — code and ZTF catalogue

This repository contains the SMC sampling pipeline, a minimal `spot_test`
configuration, and the machine-readable catalogue released with the paper. It
does not include the survey photometry, the training library, or run outputs.

## Layout

```text
main.py
pyproject.toml
environment.yml
src/smc_common/               # sampler, config, loaders, models, utilities
spot_test/
  config/smc.yaml             # relative paths to the test model and data
  load_dnn_observations.py    # observation loader for the test pickle
  model/wd_one_layer_spot.py  # test forward model
  model/dnn_gband_forward_V1.pth
  data/dnn_synthetic_spot_observations3000.pkl
catalogue/
  catalogue.csv.xz            # 164,894-system ZTF contact-binary catalogue
  read_catalogue.py           # reader that keeps object_id as a string
  README.md                   # column definitions and caveats
```

## Install

```bash
pip install -e .
```

or, without installing:

```bash
export PYTHONPATH=src
```

Create the pinned conda environment with:

```bash
conda env create -f environment.yml
conda activate smc-common
```

## Run

Run from this directory. Paths inside `spot_test/config/smc.yaml` are resolved
relative to the configuration file, while `output.dir` is relative to the
current working directory.

```bash
python main.py --config spot_test/config/smc.yaml --test-mode
```

`--test-mode` processes at most the first 10 observations and is intended as a
smoke test. A full run is:

```bash
python main.py --config spot_test/config/smc.yaml
```

The configuration also supports `--plan`, `--verify`, `--repair` and
`--output-dir`; see `python main.py --help`.

## Configuration

The test configuration uses:

- `../model/wd_one_layer_spot.py` and `../model/dnn_gband_forward_V1.pth`
- `../load_dnn_observations.py` and
  `../data/dnn_synthetic_spot_observations3000.pkl`
- `output` as the default output directory

## Catalogue

`catalogue/catalogue.csv.xz` holds one row per contact-binary system (164,894
rows, 34 columns) with posterior percentiles for the nine fitted parameters and
the Gaia DR3 identifier. Read it without installing anything beyond pandas:

```bash
python catalogue/read_catalogue.py catalogue/catalogue.csv.xz
```

```python
from catalogue.read_catalogue import read_catalogue
df = read_catalogue("catalogue/catalogue.csv.xz")
```

See `catalogue/README.md` for the column definitions and caveats. The
`object_id` column must be kept as text.
