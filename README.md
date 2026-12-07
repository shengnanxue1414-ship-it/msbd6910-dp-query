# Differentially private aggregates on TPC-H Query 5

MSBD 6910 research implementation of LP truncation and R2T, with an exact single-owner Shifted Inverse extension. Python, SQLite and SciPy/HiGHS; no commercial solver is required.

## What is implemented

- A scalar revenue SUM adapted from TPC-H Q5: six-table join, ASIA, orders in calendar year 1994. Nation grouping and output ordering are removed from the target; bag semantics are retained.
- **Main experiment:** Customer and Supplier are protected roots. Sparse LP truncation feeds R2T; ordinary Laplace and a prespecified fixed-threshold LP are baselines.
- **Extension:** exact one-owner (`l=1`) Shifted Inverse for SUM, MAX, MIN and upper MEDIAN. Only Customer is protected. A separate R2T-Customer SUM baseline uses the same privacy model and allowed domain.
- Three scale factors (0.01, 0.1, 1), eight privacy budgets (0.1 to 16), and 200 repetitions: 14,400 main outputs plus 24,000 extension outputs. Thirteen automated tests and independent saved-result audits are included.

The two privacy settings are distinct. Do not compare the dual-root R2T numbers with customer-only Shifted Inverse as equal-privacy experiments. The extension does not implement joint-owner ApproxShiftedInverse, distinct count or maximum frequency.

## Setup

Tested experiment environment: Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, macOS arm64. See the saved environment JSON files and `requirements-lock.txt`. The data-generation script targets macOS/Linux and requires a C compiler (`cc`).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
```

### Obtain the data generator

Obtain the **TPC-H V3.0.1 tools** from the [TPC tools page](https://www.tpc.org/tpc_documents_current_versions/current_specifications5.asp). This repository does not redistribute TPC source code, specifications, generated databases or course materials. Point `TPCH_DBGEN_DIR` at the extracted `dbgen` folder containing `dists.dss`, `dss.ddl` and the C sources:

```sh
export TPCH_DBGEN_DIR='/absolute/path/to/TPC-H V3.0.1/dbgen'
```

Alternatively, place it at `TPC-H V3.0.1/dbgen` under the repository root. The script compiles it unchanged into `build/dbgen`. Tables and SQLite databases are created under `data/sf_<scale>/`; generation uses dbgen's default deterministic seeds. The full grid takes several GB. Completed databases are reused; incomplete data is rejected rather than overwritten.

## Reproduce

A small main-experiment run (keeps the supplied saved results intact):

```sh
MPLCONFIGDIR=build/matplotlib python scripts/run_experiments.py --scales 0.01 --output results/smoke
```

Full experiments, followed by independent audits:

```sh
MPLCONFIGDIR=build/matplotlib python scripts/run_experiments.py
python scripts/audit_requirements.py
MPLCONFIGDIR=build/matplotlib python scripts/run_shifted_experiments.py
python scripts/audit_shifted.py
```

Run the main experiment first: the extension and audits reuse its three SQLite databases. Full reruns overwrite corresponding saved result filenames. Timing values will differ by machine. Seeds reproduce random streams in the recorded numerical environment; numerical solver/library differences can affect low-order digits.

## Repository map

| Location | Purpose |
| --- | --- |
| `sql/q5_join.sql` | Join predicates, owner identifiers and exact revenue units |
| `src/database.py` | Loading, eight foreign-key checks and SQL/Decimal money validation |
| `src/mechanisms.py` | Sparse LP truncation and R2T |
| `src/shifted_inverse.py` | Deletion profiles, interval sampler, reflected MIN and private-count MEDIAN |
| `configs/` | Public parameters, grids, repetitions and seeds |
| `tests/` | Reference optimization, adjacency, probability and composition checks |
| `results/q5/` | Main raw draws, LP optima, statistics, timings and audit |
| `results/shifted_inverse/` | Extension raw draws, profiles, statistics, timings and audit |
| `docs/methods.md` | Privacy scope, algorithm conventions and interpretation |

Saved `source_hashes.json` files describe the sources used for the original experiments. The release adds external dbgen path support to the loader/generator without changing query or mechanism logic; `release_manifest.json` records the published source hashes. Results are from synthetic data; this is not an audited production DP library.

## References

1. Dong et al. *R2T: Instance-optimal Truncation for Differentially Private Query Evaluation with Foreign Keys*. SIGMOD 2022, 759-772. [DOI](https://doi.org/10.1145/3514221.3517844).
2. Fang, Dong and Yi. *Shifted Inverse: A General Mechanism for Monotonic Functions under User Differential Privacy*. CCS 2022, 1009-1022. [DOI](https://doi.org/10.1145/3548606.3560567).
3. TPC. *TPC Benchmark H Standard Specification*, Revision 3.0.1. [TPC-H](https://www.tpc.org/tpch/).
