# Dynamic Pricing and Fleet Allocation

This repository contains the BlendED AI+X Project-Based Learning (PBL) Track 1 work on online learning for dynamic pricing and inventory management. It models ride-hailing demand in New York City and studies how learning-based platforms allocate vehicles and set surge multipliers under monopoly and competition.

## Research question

Can independent reinforcement-learning (RL) agents operating competing ride-hailing platforms learn pricing behaviour that resembles tacit coordination, or does competition produce a price war? The experiments compare:

- **Monopoly:** one platform runs zone-level EXP3 over its pooled fleet.
- **Oligopoly:** each platform runs the same zone-level EXP3 policy and competes for the same demand.

Experiments use one policy configuration for both market structures. A future learner needs a matching single-platform and multi-platform implementation before it can replace EXP3 in these comparisons.

Demand is estimated from NYC For-Hire Vehicle High Volume (FHVHV) trip data. The simulation combines latent Poisson demand, destination-choice probabilities from a neural-network predictor, baseline origin-destination fares, passenger price sensitivity, and fleet reallocation between time steps.

## Repository layout

```text
src/
  data.py                              Raw trip preparation, baseline fares, and input loading
  demand.py                            Historical and latent demand
  destination.py                       Origin–destination prediction
  algorithms.py                        Q-learning and EXP3
  benchmark.py                         One-zone monopoly and duopoly payoff tables
  market.py                            Hourly monopoly and oligopoly transitions
  runner.py                            Episode loops
  experiments.py                       Study profiles and freeze/unfreeze protocols
  reporting.py                         Summary tables, charts, and CSV exports
  cli.py                               The pricing command and parallel runs
notebooks/
  main.ipynb                           Public study with saved full-profile charts
results/
  *.ipynb                              Individual experiment configurations and results
tests/
  test_fleet_size.py                   Fleet-size validation test
data/                                  Raw trip file and optional prepared inputs
experiments/                           Saved experiment outputs
archive/                               Archived algorithms and earlier work
```

## Requirements

- Install [uv](https://docs.astral.sh/uv/). The project uses Python 3.12 or newer.
- Dependencies are declared in [`pyproject.toml`](pyproject.toml) and resolved in [`uv.lock`](uv.lock).
- Place `fhvhv_tripdata_2026-01.parquet` in `data/` to reproduce the notebook from raw trips. Demand, fares, and the trained predictor are derived from this file.

Sync the locked environment:

```bash
uv sync --locked
```

## Run the notebook

Open [`notebooks/main.ipynb`](notebooks/main.ipynb) to see the full study and its saved charts. The notebook imports the modules in `src/` through the installed `dynamic_pricing` package. Execute it from the repository root with:

```bash
uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/main.ipynb
```

The notebook reuses prepared inputs from `experiments/notebook/prepared/` or `data/` if they match the current demand model and taxi price sensitivity. It rebuilds stale demand from the raw parquet and reuses the destination predictor when available. Set `REBUILD_INPUTS = True` to regenerate all inputs, including the predictor.

The full profile runs by default. Set `PROFILE = "quick"` for shorter episodes and fewer training and evaluation rounds. At the default cost, the public notebook saves new runs under `experiments/notebook/average_fare_logit_v1/exp3/mc_0.5_of_base_fare/<profile>/`. The saved full-study charts show the earlier demand model and zero-cost runs.

## Run an individual experiment

Use a titled notebook in `results/` for each new experiment. The [80,000-taxi duopoly notebook](results/courthoud_duopoly_80000_taxis.ipynb) runs the Courthoud study with two 40,000-taxi fleets. The package infers the number of platforms from an explicit fleet tuple and defaults to two when dividing a total fleet size. The public notebook supplies four fleets explicitly.

```bash
uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 results/courthoud_duopoly_80000_taxis.ipynb
```

## Run the main experiments

### One-zone benchmark and decision logs

The [one-zone benchmark](results/one_zone_benchmark.ipynb) runs only a synthetic zone. It has 100 expected potential riders per hour, a $10 baseline fare, and enough taxis to serve everyone who requests one. There are no other zones or fleet movements. The benchmark uses the same demand choice and surge menu as the NYC simulation.

```bash
uv run --locked pricing benchmark
```

The payoff CSVs report expected rides, gross revenue, cost, and profit for every allowed price combination. A Nash row has zero gain from a unilateral price change for every firm. A joint optimum maximizes their combined expected profit. Each decision CSV traces a separate EXP3 training run and reports action probabilities, the sampled price, observed demand and completed trips, gross revenue, cost, profit, and the weight update. The trace includes the completed trips’ baseline fare total and the offered margin in baseline-fare units. Compare a sampled price with other prices in the payoff table while holding the rival's price fixed.

To log selected zones while running the whole NYC simulation, add `--trace-zones 161 237` to `pricing compare`, `pricing freeze`, or `pricing parallel-freeze`. The numbers are pickup-zone IDs. With tracing enabled, fixed-price phases record their posted prices and outcomes alongside the learning phases.

### NYC market comparison

The `pricing compare` command runs the monopoly and four-platform oligopoly simulations:

```bash
uv run --locked pricing compare --episodes 100 --evaluation-episodes 70 --steps 120
```

Both markets train for `--episodes` and use their learned expected surge held fixed for `--evaluation-episodes`. The evaluation length defaults to the training length. `--gamma`, `--eta`, and `--reward-normalizer` configure the shared EXP3 policy. Run `uv run --locked pricing compare --help` for the full list.

The runner writes generated outputs under `tests/`:

- `tests/monopoly_results.png` and `tests/oligopoly_results.png` — revenue plots
- `tests/logs/monopoly_rewards_history.csv` — monopoly episode revenue
- `tests/logs/monopoly_multipliers_summary.csv` — fixed monopoly evaluation multiplier by pickup zone
- `tests/logs/oligopoly_platform_<n>_summary.csv` — fixed evaluation multiplier by pickup zone and platform

These are generated artifacts and may be overwritten by subsequent runs.

## Prepare data and train the destination model

The `pricing prepare-demand` command transforms the raw FHVHV parquet, estimates baseline fares, and derives historical and latent demand. It reads `data/fhvhv_tripdata_2026-01.parquet` by default and writes `new.parquet`, `graph.csv`, `historical_mle_params.csv`, and `latent_mle_params.csv` to `data/`:

```bash
uv run --locked pricing prepare-demand
```

After creating `new.parquet`, train and save the destination predictor and its model weights:

```bash
uv run --locked pricing train-destination
```

The default workflow samples up to 300,000 records, evaluates the model, and saves `data/destination_predictor.pkl`.

## Freeze/unfreeze experiments

Use `uv run --locked pricing freeze --variant retain` for a single run. To run a treatment across deviators and random seeds:

```bash
uv run --locked pricing parallel-freeze \
  --variant reset \
  --deviators 0 1 2 3 \
  --seeds 42 43 \
  --cores 4 \
  --out-dir experiments/parallel_runs
```

Each freeze run trains and evaluates its own matched EXP3 monopoly reference, using the same total fleet, phase lengths, and settings as the platforms being compared. The plots use the mean reference revenue beyond the evaluation window. Each parallel run receives its own output directory and `simulation.log`. Use `uv run --locked pricing parallel-freeze --help` to see the episode, freeze, and evaluation controls.

## Tests

The fleet-size test checks scalar and per-platform fleet configurations using a synthetic zone:

```bash
uv run --locked pytest tests
```

## Notes and assumptions

- We assume marginal cost is **0.5× the route's baseline fare** for every completed trip. At surge multiplier `m`, fare, cost, and profit per trip are `m`, `0.5`, and `m - 0.5` in baseline-fare units. A $10 baseline fare therefore means $5 in cost at any surge. This is a simplified platform cost model and assigns zero cost to idle time and repositioning. Use `--marginal-cost-ratio 0` for a zero-cost control.
- Every active experiment uses fare multipliers `0.5`, `1.0`, `1.5`, `2.0`, and `2.5`. EXP3 learns from zone profit, which is fare revenue minus completed-trip costs. It divides profit by the reward normalizer and clips it to `[0, 1]`. Losses therefore get the same learning signal as zero profit. Outputs report revenue, costs, and profit separately.
- The prepared trip data covers **262 pickup zones**. EXP3 learns a price distribution per zone without using inventory bins as policy inputs.
- Riders first choose between taxi and subway. Taxi utility is `-theta * (mean_multiplier - 1)`, where `mean_multiplier` is the arithmetic mean across firms in that zone and `theta` defaults to `0.4`. The subway has utility zero. Conditional on taking a taxi, riders choose a firm via a softmax over the firms' individual fare utilities. At equal prices, monopoly and oligopoly have the same total taxi share.
- For historical demand, both taxi options use the completed trip's implied multiplier. The model averages the probability of choosing either taxi by pickup zone, weekday, and hour, then divides observed demand by that probability. All simulated market structures use this shared estimate of latent demand.
- The competition benchmark divides monopoly revenue by the number of platforms. The four-platform study uses one quarter and the duopoly uses one half.
- Results are simulations for research and education; they are not production pricing recommendations.

## Future work

Two platforms can quote different fares to the same rider at the same time. Completed-trip records typically reveal the winning fare, leaving the alternative offer unobserved. The gap could reflect platform-specific surge, promotions, pickup times, or vehicle availability. Paired quotes would let us test the equal-price assumption. Records of requests without a completed taxi trip would help estimate the outside-option share. Identifying subway use specifically would also require observing how those riders traveled.

A model with a fixed subway share has a drawback. A market-wide fare increase could shift taxi riders between firms if their relative fares change, while the model gives riders no way to switch to the subway. The average-fare model lets higher average fares increase subway use. Its trade-off is that fare dispersion has no effect on the taxi-versus-subway split when the average fare stays the same.

## License and attribution

This project was developed as part of BlendED's AI+X PBL programme. Add the project's intended license and data-use attribution here before public distribution.
