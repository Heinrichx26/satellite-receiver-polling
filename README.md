# Deadline-Constrained Status Reporting for Satellite Dual Downlinks

Yanhong Lu

A satellite needs two clear paths at the same time. Which ground stations must report a change in local conditions before telescope acquisition, and when is a second exchange worth its cost? The reference decision is the reservation and the guaranteed improvement in joint visibility that would follow from all available reports.

This repository contains the status reporting and polling algorithms, processed inputs, per-window results and editable figures. The simulations use historical orbits of Mozi and Flying Laptop, surface weather reports at 29 US sites and hourly cloud fields at 11 European laser ranging locations. The receiver networks, messages and reservation choices are simulated. Service is screened joint visibility in seconds.

## Check the results offline

Use Python 3.11 in a fresh environment. Run the commands from the repository root. Once the dependencies are installed, these tests read the supplied data locally.

```sh
python -m pip install -r requirements.txt
python src/verify_results.py
python src/tmc_trace_check.py
python src/tmc_testscores.py
```

The first command after installation cross-checks the window records against the policy totals, comparison policies, service calculations and 10,032 forecast evaluations. The second rebuilds the launch counts and waiting decisions. The third compares compressed and enumerated scores on 480 cases.

**Advance plan.** In 627 US windows with five-second stages, minimum one-way traffic is 3,791 status packets under mandatory silence for missing measurements. With a release bit and common binary forecasts, a certificate for the predicted observations gives 1,590 messages. Optimizing whole stations gives 1,330. Sending reservation failures and passes outside the plan on longer edges first costs 631. Optimizing the stage of each outcome gives 517, including 37 release messages. A public assignment with 149 paid changes uses 682. Forecasting missing data as a third outcome gives 1,296 messages by station and 481 by outcome. The sum of the input-specific lower bounds is 230. Decisions and gains are identical: 85 switches and 8,330 additional seconds at observation time, with a lower total of 3,885 seconds under the two service-time alignments.

**Polling alongside automatic updates.** The traces contain 638 windows and 4,091 feasible combinations of window and round duration. At five seconds per round, 627 windows admit a request. With one specified reservation, a single batch needs 3,428 requests. Up to three rounds use 1,248 and preserve 3,800 seconds of guaranteed gain at the observation time. With the two leading reservations the saving is 47.1%. If every reservation remains available, the upper bound on the saving is 1.3%. Each comparison uses the single batch for the same set of plans.

**Individually addressed commands.** Optimizing for individual requests costs 1,406 messages by station and 563 by outcome. With just one mode bit in the reservation the two outcome schedules use 585 messages. They also save traffic at all 200 European trajectory/cutoff combinations. The cutoffs share weather fields. The earlier station policy using a dependence bound costs 1,760 messages and saves traffic at 188 combinations, ties at nine and uses up to six extra packets at three.

**Value of additional information.** Requiring the best confirmed pair as well increases the one-way minimum from 3,791 to 3,825 and the input-specific floor from 230 to 1,139. With every plan kept open the numbers become 5,961 and 3,072. The floors hold for the same 627 windows including eight with only one stage. The optimal assignment for an individual input can depend on that input; deployed schedules choose the assignment before the snapshot. The exhaustive check compares the floor with all first-stage assignments in 63,360 cases and checks the sharp grouping bound for one to four disjoint plans.

## Recompute outcome schedules

The optional optimizer uses a C++17 compiler with GNU built-ins (tested with MinGW-w64 g++ 13.2 on Windows). Set CXX to the compiler executable if it is not named g++. Python builds a local library in results/tmc/build. Reading the supplied results and redrawing figures require no compiler. The measurements in split_runtime.csv include the Python interface and exclude compilation. Times depend on the host.

Run the smoke tests from a working copy, then check the results before the full replay:

```sh
python src/tmc_split_check.py
python src/tmc_split_replay.py
python src/tmc_split_service.py
python src/tmc_split_forecast.py
```

```sh
python src/tmc_split_check.py --all
python src/tmc_split_replay.py --all
python src/tmc_split_service.py --all
python src/tmc_split_forecast.py --all
python src/tmc_split_audit.py
python src/verify_results.py
```

- The graph check enumerates ternary inputs and compares transcript witnesses, expected costs and optimized schedules with independent enumeration. The optimizer minimizes forecast cost for a fixed assignment of reports to two stages followed by the specified release, bitmap or unicast rule. The decision is exact for every observation pattern.
- In results/tmc, split.csv, split_mozi.csv and split_transfer.csv give potential two-stage costs before the deadline test. Use tmc_split_replay.timed(frame, 5) to retain eligible windows and apply the single-stage fallback. The five-second totals also appear in split_curve.csv (89 breakpoints) and the two European split_*_totals.csv files. The bit, mask and direct columns count release, bitmap and individual requests including replies. The bit_yes column uses reservation failures and passes outside the plan on longer edges first. The _group suffix constrains both signs at each station to the same stage. The _paid suffix includes separate assignment broadcasts. The _either suffix selects one of two schedules in the reservation. Columns starting with menu compare support for all possible plans. Positional masks use the sorted list of sites for each window; bit zero is the first site.
- split_intervals.csv uses paired calendar-day blocks. split_service.csv records the input-specific floors (floor, backup_floor, menu_floor) with the one-way costs (one, backup_one, menu_one), the extra task of finding the best confirmed pair (station and outcome under binary forecasts, backup_station and backup_outcome under ternary forecasts), and the ternary forecasts for the original task (fixed_station and fixed_outcome). For the extra task, binary costs are 1,674 by station and 1,700 by outcome; modeling missing data changes these to 1,590 and 1,521. split_forecasts.csv fixes the reservations and changes only the stage-assignment forecasts across five architectures and three seeds each. It uses the stored model predictions.

## Recompute certificate-based station schedules

Use a working copy. First run the small graph enumeration, two trace samples and the contact-time check:

```sh
python src/tmc_reporting_replay.py
python src/tmc_frontier.py
python src/tmc_frontier.py --transfer
python src/tmc_contact_weather.py --advance --fetch
python src/tmc_switch_cost.py
python src/tmc_unicast.py
```

Next recompute all cases. These commands use the local processed observations. The assignment rule uses the previous observation and training frequencies before collecting current replies. It scans at most 16 binary patterns for the public group.

```sh
python src/tmc_reporting_replay.py --all
python src/tmc_frontier.py --all
python src/tmc_frontier.py --transfer --all
python src/tmc_contact_weather.py --advance --fetch --all
python src/tmc_switch_cost.py --all
python src/tmc_unicast.py --all
python src/verify_results.py
```

The unicast runs verify the probability bounds against independent linear programs. In the two unicast CSV files under results/tmc, all_polled defers every remaining site after the public group. The selective and robust policies choose individual sites using public frequencies, with and without independence. The flag, cautious and guarded policies use one mode bit with recent forecasts, respectively assuming independence, allowing arbitrary dependence, and additionally allowing one unspecified marginal outside the first group. One and two stages have the same timing as in the broadcast comparisons. Requests and positive replies are charged separately. Each alternative is checked against full collection.

## Recompute polling decisions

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

- `data/tmc/laser/` and its `flying/` subdirectory contain the European locations, pair geometries, acquisition times and hourly cloud fields. The Flying Laptop weather file includes the common Mozi training period. The cloud cutoffs are 100 sensitivity settings on the same weather fields.
- In `results/tmc/`, `reporting.csv` supplies potential protocols before imposing a time limit. Use `reporting_deadline.csv` for five-second stages and `reporting_curve.csv` for all 89 time breakpoints. The `one`, `predicted`, `shared` and `adaptive` columns give the one-way, preassigned, public and selectively reassigned message counts. `protected` and `worst` are intact and maximum single-erasure costs for selective repetition. The sorted cumulative differences give the worst additional traffic at each loss budget. `reporting_levels.csv` and `reporting_flying_levels.csv` aggregate per-cutoff results by subset. `reporting_contact.csv` gives the service bounds. `reporting_switching.csv` evaluates a common cost per switch in equivalent seconds. Each row covers [lower, upper), with the service value at the start, its left limit at the end and any break-even cost inside. Pooling the traces gives 38 positive thresholds and a break-even cost of 179.25 seconds.
- `data/sky/` holds the Mozi trace and the shared training observations. The subdirectory `flying/` holds the Flying Laptop trace. The corresponding period identifiers are `mozi` and `transfer`. Times are in Coordinated Universal Time.
- In each trace, `passes_5_10.parquet` gives the window start, pair, start offset and shared duration. `rises.parquet` gives each site's acquisition time. `arrivals.parquet` distinguishes observation and receipt times. Recognized cloud categories 0–2 pass the screen; 3–4 fail. Missing reports leave the status unresolved.
- `results/sky/` contains the feasible launch schedules and the reference decisions. `results/tmc/policy_windows.csv` has one row per period, start time and round duration in seconds. `eligible` flags a feasible launch, `single_cost` counts final-batch requests, `cost` counts adaptive requests, `floor` is the lower bound and `gain` is the guaranteed improvement in seconds. The files `covers.csv`, `flexible.csv`, `testing.csv` and `contact.csv` give the comparisons. The `forecasts/` directory records predictions, settings and evaluation results.

## Data sources and optional reconstruction

- [Archived CelesTrak records](https://github.com/jtmiclat/celestrak-historical) supply the orbit histories. The manifest `data/sky/orbits.csv` lists source URLs and file checksums for catalog numbers 41731 and 42831. The [General Catalog of Artificial Space Objects](https://planet4589.org/space/gcat/tsv/cat/satcat.tsv) gives the Mozi cutoff. To check the geometry against the original sources online, run `python src/tmc_trace_check.py --geometry sample` for one day per satellite and receiver network, then use `--geometry all` for all days.
- The [Federal Aviation Administration airport list](https://aspm.faa.gov/aspmhelp/index/Core_30.html) defines 30 sites. Coordinates, elevations and training observations come from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml). Honolulu has no simultaneous partner in the traces.
- Observation and receipt times come from the [Meteorological Assimilation Data Ingest System](https://madis-data.ncep.noaa.gov/madisPublic/data/archive/). The additional hours for the service check are listed in `data/tmc/contacts/sources.csv` and `data/tmc/reporting_contacts/sources.csv`.
- [International Laser Ranging Service](https://ilrs.gsfc.nasa.gov/network/stations/active/) station pages supply the European coordinates. [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) supplies hourly ERA5 cloud cover under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The station sources, checksums and exact weather query URLs are in the two `locations.csv` files. The hourly series have been aligned by time, merged and converted to integer percentages. Contains modified Copernicus Climate Change Service information (2025–2026). The European Commission and ECMWF bear no responsibility for the use of this information.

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

Run `python src/tmc_figures.py` to redraw nine data plots from saved results and `python src/tmc_reporting_figure.py` for the feedback, switching-cost and erasure comparisons. The two diagrams are editable in diagrams.net. On Windows, `src/tmc_diagrams.ps1` exports them using draw.io Desktop and Inkscape. Vector outputs and diagram sources are in `article/tmc/figures/`.

The MIT license covers the original code. The source archives and third-party implementations retain their respective terms. See the source links and the benchmark manifest for attribution.
