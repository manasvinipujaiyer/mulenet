# MuleNet

Money laundering detection on IBM's synthetic AML transaction data (HI-Small),
using named transaction-network features and LightGBM, with results measured the
way an investigator would use them.

**Status:** the data can be loaded, explored, split and matched to laundering
patterns, and network features can be built for train and validation. A first
LightGBM model has been compared across feature groups on the validation days,
and two models have been named and pre-registered, but not yet scored on the
test period ([docs/preregistration.md](docs/preregistration.md)). The test
period has not been scored: there are no test results, and nothing to compare
with the paper yet.

## What MuleNet is

Planned for v1:

- transparent, named network features and LightGBM on HI-Small;
- the paper's temporal split and minority-class F1, compared with its published
  baselines;
- results by laundering pattern;
- investigator measures: alerts per day at a fixed budget, precision among the
  top alerts and time to detection;
- an account-level ranking of likely mule accounts.

A later v2 is to optimise for a fixed daily alert budget, evaluated on LI-Small.

## What MuleNet is not

- It is not a new method and does not claim to beat published results. The paper
  already reports graph features with LightGBM on this dataset
  (see [docs/baselines.md](docs/baselines.md)).
- It is not a production monitoring system. The data is synthetic.
- v1 never downloads, loads or reads LI-Small, which is reserved for v2.

## Data, licence and credit

The data is IBM's synthetic dataset,
[IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/),
released under the
[Community Data License Agreement – Sharing – Version 1.0](https://cdla.dev/sharing-1-0/)
(CDLA-Sharing-1.0). No data files are included in this repository, only file
hashes, aggregate statistics and code.

It is described in:

> E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel and
> K. Atasu. "Realistic Synthetic Financial Transactions for Anti-Money
> Laundering Models." NeurIPS 2023, Datasets and Benchmarks Track.
> [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)

The temporal split reimplements the rule in IBM's
[Multi-GNN](https://github.com/IBM/Multi-GNN) repository (Apache-2.0).

## Set up

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync
uv run ruff check .
uv run pytest
```

The tests use small made-up files, so they need no data.

## Load the data

1. Download `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` from the Kaggle page
   into `data/raw/`. Do not download any `LI-` file.
2. Check that the hashes match [data_sources.json](data_sources.json):

   ```bash
   shasum -a 256 data/raw/HI-Small_Trans.csv data/raw/HI-Small_Patterns.txt
   ```

3. Run these from the repository root, in order:

   ```bash
   uv run python -m mulenet.convert
   uv run python -m mulenet.eda
   uv run python -m mulenet.patterns
   uv run python -m mulenet.features
   ```

   They write Parquet files to `data/interim/` and `data/features/` and refresh
   the reports in `reports/`, including run times and peak memory. The highest
   recorded peak of these four was 1,337.1 MB, while building features
   ([week10_features.json](reports/week10_features.json)). The Week 11 runs
   (`mulenet.model`, `mulenet.diagnostics`) peaked at 1,299.6 MB and 1,521.3 MB
   ([week11_ablation.json](reports/week11_ablation.json),
   [week11_diagnostics.json](reports/week11_diagnostics.json)). The Week 12 runs
   peaked at no more than 1,444.5 MB
   ([week12_strict_minute.json](reports/week12_strict_minute.json),
   [week12_questions.json](reports/week12_questions.json),
   [week12_candidates.json](reports/week12_candidates.json)).

The split is already committed in [splits/split_v1.json](splits/split_v1.json),
so it does not need to be computed again.

Load a split in Python:

```python
from mulenet.data import load_split

train = load_split("train")  # a Polars LazyFrame
validation = load_split("validation")
```

`load_split("test")` is refused. The test period is scored once, as described in
the [evaluation plan](docs/evaluation_plan.md).

## Reports and documents

| File | Contents |
|---|---|
| [data_sources.json](data_sources.json) | Data files, sizes, hashes, licence and citation |
| [reports/week9_load.json](reports/week9_load.json) | Conversion: rows, types, account IDs, time and memory |
| [reports/week9_eda.json](reports/week9_eda.json) | Aggregate exploration; label statistics for train and validation only, plus full-data totals |
| [reports/week9_patterns.json](reports/week9_patterns.json) | Laundering patterns and matching, train and validation only |
| [reports/week10_features.json](reports/week10_features.json) | Features: rows, missing values, summaries, time and memory; no label statistics |
| [reports/week11_ablation.json](reports/week11_ablation.json) | LightGBM runs on the validation days, feature-group ablations with bootstrap intervals, kept features |
| [reports/week11_diagnostics.json](reports/week11_diagnostics.json) | Why train and validation differ in three feature quantities: by day and on matched history; no labels |
| [reports/week12_strict_minute.json](reports/week12_strict_minute.json) | The kept model on strict-minute features against the primary ones |
| [reports/week12_questions.json](reports/week12_questions.json) | Busy senders, 7-day effect by date, inflow-share gap and daily rows |
| [reports/week12_candidates.json](reports/week12_candidates.json) | Leaving 1 September out of the training rows |
| [reports/week13_dryrun.json](reports/week13_dryrun.json) | The test-run code run on validation with the second model, to show it runs; no decision is taken from it |
| [splits/split_v1.json](splits/split_v1.json) | Split boundaries, counts and history rules |
| [docs/features.md](docs/features.md) | Feature definitions, tie handling and limits |
| [docs/model.md](docs/model.md) | The model, threshold rule, feature-group comparison and its limits |
| [docs/baselines.md](docs/baselines.md) | The paper's published scores |
| [docs/preregistration.md](docs/preregistration.md) | The frozen models, measures and rules for the one test run |
| [docs/evaluation_plan.md](docs/evaluation_plan.md) | How v1 is evaluated, and its limits |

## Third-party licences

MuleNet's repository contains no third-party binaries. `uv sync` installs the
Python packages from `pyproject.toml` and `uv.lock`; only `libomp` is installed
separately. The table lists what Week 11 added for the model. NumPy, Polars,
pytest and ruff are not listed, and their bundled libraries were not re-checked:

| Package | Licence |
|---|---|
| LightGBM 4.7.0 | MIT |
| SciPy 1.18.1 (required by LightGBM) | BSD-3-Clause |
| narwhals 2.30.0 (required by LightGBM) | MIT |
| macOS `libomp` (Homebrew, needed by LightGBM) | Apache-2.0 with LLVM exceptions; installed separately. Checked on macOS arm64: LightGBM's package folder holds only its own `lib_lightgbm.dylib` |

LightGBM's installed package carries only its own MIT licence file and names no
third-party notices. Eigen (vendored in LightGBM): MPL-2.0; LightGBM builds with
`EIGEN_MPL2_ONLY`. Confirmed from LightGBM v4.7.0 source, not from the installed
wheel. It is used unmodified inside the wheel and is not redistributed by MuleNet.
Other code vendored in LightGBM's source tree was not audited. On Linux,
LightGBM's wheel may bundle an OpenMP runtime (`libgomp`, GPL-3.0-or-later WITH
GCC-exception-3.1); this was not checked on the CI runner.

SciPy's binary wheel can bundle other libraries, depending on the platform:

- OpenBLAS (BSD-3-Clause) and LAPACK (BSD-3-Clause-Open-MPI);
- the GCC runtime (`libgfortran`, `libgcc`): GPL-3.0-or-later WITH
  GCC-exception-3.1;
- `libquadmath`: LGPL-2.1-or-later, used unmodified as a bundled shared library.

On macOS arm64 the wheel was checked and contains `libgcc_s.1.1.dylib`,
`libgfortran.5.dylib` and `libquadmath.0.dylib`, with no OpenBLAS library. On
Linux, per SciPy's licence file, the wheel may include libgfortran, libgcc,
libquadmath and OpenBLAS; this was not checked on the CI runner. MuleNet does not
modify or redistribute these libraries. The project owner has accepted the
GPL-with-runtime-exception and LGPL libraries above as unmodified libraries
bundled inside the SciPy wheel (and the GPL-with-runtime-exception `libgomp` if
LightGBM's Linux wheel bundles it), and MPL-2.0 Eigen as an unmodified library
compiled into LightGBM. No other copyleft licence is accepted. If a
Docker image is ever published, the
bundled licence texts must be included in it.

## Code licence

MIT, see [LICENSE](LICENSE). This covers the code only, not the data.
