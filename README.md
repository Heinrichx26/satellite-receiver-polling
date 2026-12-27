# Deadline-Constrained Polling for Receiver Selection in Satellite Dual Downlinks

Yanhong Lu

A satellite can serve two receivers during a shared pass. At the instant the receivers must start tracking it, some weather reports can still be in transit. Which stations should the controller poll to decide whether to change its reservation, and how much extra joint visibility can it guarantee?

This repository contains the polling algorithms, processed observations, simulations, per-window results and figure sources. The simulations use historical orbits of Mozi and Flying Laptop and weather observations at 29 sites with joint visibility. The requests, timeouts and reservation choices are simulated. The service measure is joint visibility in seconds under the cloud screen.

## Check the results offline

Use Python 3.11 in a fresh environment. Run the commands from the repository root. Once the dependencies are installed, these tests read the supplied data locally.

```sh
python -m pip install -r requirements.txt
python src/verify_results.py
python src/tmc_trace_check.py
python src/tmc_testscores.py
```

The first command after installation cross-checks the window records against the policy totals, comparison policies, service calculations and 10,032 forecast evaluations. The second rebuilds the launch counts and waiting decisions. The third compares compressed and enumerated scores on 480 cases.

The traces contain 638 windows and 4,091 feasible combinations of window and round duration. At five seconds per round, 627 windows admit a request. With one specified reservation, a single batch needs 3,428 requests. Up to three rounds use 1,248 and preserve 3,800 seconds of guaranteed gain at the observation time. With the two leading reservations the saving is 47.1%. If every reservation remains available, the upper bound on the saving is 1.3%. Each comparison uses the single batch for the same set of plans.

## Recompute the decisions

Start with the small runs. The programs use the processed traces and stored forecast outputs. The contact calculation reads the extra observations in `data/tmc/contacts/additional.csv` when `--fetch` is set.

```sh
python src/tmc_replay.py
python src/tmc_policy.py
python src/tmc_cover_policy.py
python src/tmc_flexible.py
python src/tmc_test_policy.py
python src/tmc_contact_weather.py --fetch
python src/tmc_forecast_eval.py
```

Run the full replay in a working copy. These commands replace the corresponding result files. The first two generate the final-round comparisons and the adaptive policies. The next three compare covers, flexibility in the choice of plan and alternative test selection rules. The last two analyses vary weather alignment and forecast inputs.

```sh
python src/tmc_replay.py --all
python src/tmc_policy.py --all
python src/tmc_cover_policy.py --all
python src/tmc_flexible.py --all
python src/tmc_test_policy.py --all
python src/tmc_contact_weather.py --all --fetch
python src/tmc_forecast_eval.py --all --seeds 17 29 43
python src/verify_results.py
```

## Read the data

- `data/sky/` holds the Mozi trace and the shared training observations. The subdirectory `flying/` holds the Flying Laptop trace. The corresponding period identifiers are `mozi` and `transfer`. Times are in Coordinated Universal Time.
- In each trace, `passes_5_10.parquet` gives the window start, pair, start offset and shared duration. `rises.parquet` gives each site's acquisition time. `arrivals.parquet` distinguishes observation and receipt times. Recognized cloud categories 0–2 pass the screen; 3–4 fail. Missing reports leave the status unresolved.
- `results/sky/` contains the feasible launch schedules and the reference decisions. `results/tmc/policy_windows.csv` has one row per period, start time and round duration in seconds. `eligible` flags a feasible launch, `single_cost` counts final-batch requests, `cost` counts adaptive requests, `floor` is the lower bound and `gain` is the guaranteed improvement in seconds. The files `covers.csv`, `flexible.csv`, `testing.csv` and `contact.csv` give the comparisons. The `forecasts/` directory records predictions, settings and evaluation results.

## Data sources and optional reconstruction

- [Archived CelesTrak records](https://github.com/jtmiclat/celestrak-historical) supply the orbit histories. The manifest `data/sky/orbits.csv` lists source URLs and file checksums for catalog numbers 41731 and 42831. The [General Catalog of Artificial Space Objects](https://planet4589.org/space/gcat/tsv/cat/satcat.tsv) gives the Mozi cutoff. To check the geometry against the original sources online, run `python src/tmc_trace_check.py --geometry sample` for one day per satellite, then use `--geometry all` for all days.
- The [Federal Aviation Administration airport list](https://aspm.faa.gov/aspmhelp/index/Core_30.html) defines 30 sites. Coordinates, elevations and training observations come from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml). Honolulu has no simultaneous partner in the traces.
- Observation and receipt times come from the [Meteorological Assimilation Data Ingest System](https://madis-data.ncep.noaa.gov/madisPublic/data/archive/). The additional hours for the service check are listed in `data/tmc/contacts/sources.csv`.

## Optional forecast training

The recorded predictions support the policy comparisons on a CPU. Training uses a CUDA device. The reference environment used PyTorch 2.11.0 with CUDA 12.8. Install the matching CUDA build of PyTorch and then the training dependencies. The download script retrieves the implementations of xPatch, PatchMLP, Amplifier, TimeKAN and DUET from the [Time Series Forecasting Benchmark](https://github.com/decisionintelligence/TFB) and checks all 29 files against `data/literature/tmc/tfb_files.json`. Run the small training job first. Retraining can change predictions across hardware or library versions; the offline checks target the supplied results.

```sh
python -m pip install -r requirements-training.txt
python src/tmc_benchmark_sources.py
python src/tmc_forecasts.py
python src/tmc_forecasts.py --all --seeds 17 29 43
python src/tmc_forecast_eval.py --all --seeds 17 29 43
```

## Figures and terms of use

Run `python src/tmc_figures.py` to redraw the nine data plots from saved results. The two diagrams are editable in diagrams.net. On Windows, `src/tmc_diagrams.ps1` exports them using draw.io Desktop and Inkscape. Vector outputs and diagram sources are in `article/tmc/figures/`.

The MIT license covers the original code. The source archives and third-party implementations retain their respective terms. See the source links and the benchmark manifest for attribution.
