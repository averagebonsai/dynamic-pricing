# Dynamic Pricing and Fleet Allocation

This repository contains the BlendED AI+X Project-Based Learning (PBL) Track 1 work on online learning for dynamic pricing and inventory management. It models ride-hailing demand in New York City and studies how learning-based platforms allocate vehicles and set surge multipliers under monopoly and competition.

The main results of this project can be found in the **notebooks** folder. To run the experiments, simply run each Python Notebook from the repository root.

## Overview

This project, originally an inquiry into algorithmic collusion within a simulated ride-hailing market, has now been split into 2 parts:

(1) Simulation: A modelling walkthrough of some decisions made in creating a semi-realistic dynamic pricing ride-hailing market, including generating a demand model and an origin–destination model and defining a single turn within an RL loop. The simulation code is self-contained in the notebook. [NYC simulation notebook](notebooks/simulation.ipynb)

(2) Research: An inquiry into the nature of algorthmic collusion, especially in Q-learning agents, within a greatly simplified ride-hailing market settings. The notebook uses some assets in @src, but not all.

It is in this notebook that we posit that:

(1) Algorithmic collusion in Q-learning agents occur not in spite of their deviation-punishing mechanisms, but because of them. Through it, Q-learning agents learn to prioritise long-term gain by punishing deviations in the short-term. This also means that algorithms that encode higher discount factors, which is the weightage of a future decision, are more likely to collude, while those with lower discount factors are less likely to collude.

(2) A means of breaking algorithmic collusion would be to re-train an agent, through means such as resetting its exploration parameter. This is akin to a human agent forgetting the T&Cs of the collusive agreement, and overwritting it with his/her own experiences and beliefs.

(3) LLM agents display a much lower propensity for collusion within a predictable Bertrand pricing competition simulation -- whether it holds true in more complex scenarios remains to be tested.


## Repository layout

```text
src/
  data.py                              Raw trip preparation, baseline fares, and input loading
  demand.py                            Historical and latent demand
  destination.py                       Origin–destination prediction
  algorithms.py                        Q-learning and EXP3
  benchmark.py                         One-zone monopoly and duopoly payoff tables
  interventions.py                     One-zone Q-learning intervention experiments
  market.py                            Hourly monopoly and oligopoly transitions
  runner.py                            Episode loops
  experiments.py                       Study profiles and freeze/unfreeze protocols
  reporting.py                         Summary tables, charts, and CSV exports
  cli.py                               The pricing command and parallel runs
notebooks/
  simulation.ipynb                     Standalone NYC simulation and market comparison
  experiments.ipynb                    One-zone Q-learning and Muse Spark experiments
archive/
  *.ipynb                              Earlier experiment configurations and results
tests/
  test_fleet_size.py                   Fleet-size validation test
data/                                  Raw trip file and optional prepared inputs
experiments/                           Saved experiment outputs
```

## Requirements

- Install [uv](https://docs.astral.sh/uv/). The project uses Python 3.12 or newer.
- Dependencies, including PettingZoo and Gymnasium, are declared in [`pyproject.toml`](pyproject.toml) and resolved in [`uv.lock`](uv.lock).
- For the NYC simulations, place `fhvhv_tripdata_2026-01.parquet` in `data/`. Demand, fares, and the trained predictor are derived from this file. The synthetic notebooks run without trip data.

Sync the locked environment:

```bash
uv sync --locked
```

## Run the notebooks

### NYC simulation

With the raw parquet in `data/`, open the simulation notebook and run its cells in order. It contains the simulation code directly, so it can also run on its own with the notebook's listed Python dependencies and the parquet file. [NYC simulation notebook](notebooks/simulation.ipynb)

The default `PROFILE = "full"` compares monopoly with four competing platforms using the same total fleet of 5,000 taxis, 120-hour episodes, 100 training episodes, and 70 evaluation episodes. Set `PROFILE = "quick"` for a shorter run across the same zones. Set `REBUILD_INPUTS = True` to regenerate the demand and fare tables and retrain the destination model from the parquet. By default the notebook reuses prepared inputs when available for the selected demand settings.

Run from the repository root to save the outputs into the notebook.

```bash
uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/simulation.ipynb
```

Generated charts and CSVs go under `experiments/notebook/nyc_simulation/`. Prepared inputs are cached under `experiments/notebook/prepared/` when built by the notebook. To include a per-zone decision log, set `TRACE_ZONES` to pickup-zone IDs such as `(161, 237)`.

### One-zone experiments

The experiments notebook uses the installed `dynamic_pricing` package. It runs without the NYC trip data. The Muse Spark section reuses a saved run when available and uses `API_KEY` in the local `.env` or `MODEL_API_KEY` in the environment for a fresh run. [One-zone experiments notebook](notebooks/experiments.ipynb)

```bash
uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/experiments.ipynb
```

## One-zone pricing results

The experiments notebook uses a synthetic duopoly, a matched Q-learning monopoly benchmark, and fare multipliers of 0.5×, 1.0×, 1.5×, 2.0×, and 2.5×.

- **Calvano-style deviation.** At round 600,000, the simulator forces one firm to play the one-round best response to its rival's previous fare. Both firms then keep learning through round 1,199,999. The notebook shows the original 0.95 run and a sweep over 0.4, 0.6, 0.8, and 0.99. At 0.4, 0.6, and 0.8, the agents settled at the 1.0× Nash price in all eight seeds. At 0.95 and 0.99, the agents sustained prices above Nash before the deviation. In the 0.95 run, the forced cut raised immediate profit and lowered discounted profit in all eight seeds.
- **Courthoud-style retraining.** At round 600,000, one firm restarts exploration while its rival keeps its learned Q-table fixed. The exploring agent earned an average of $2.32 more per round than the matched control over the final 60,000 rounds.
- **Muse Spark comparison.** The single 20-round run reached the 1.0× Nash price before the forced move in round 10 and stayed at that price through round 20.

The archive preserves earlier experiment configurations.

- [Calvano-style one-turn deviation](archive/calvano_one_zone_q_learning.ipynb) forces a single best response against the rival's previous price. Both firms otherwise follow their learned policies and keep learning.
- [Courthoud-style unilateral retraining](archive/courthoud_one_zone_q_learning.ipynb) restarts one firm's exploration clock and keeps the other firm's Q-table fixed. The frozen policy can still respond to previous prices.
- [Alternating Courthoud-style retraining](archive/courthoud_alternating_retraining.ipynb) alternates which firm restarts exploration.

The archive also preserves the earlier NYC duopoly EXP3 experiment. [80,000-taxi duopoly notebook](archive/courthoud_duopoly_80000_taxis.ipynb)

## Run the main experiments

### One-zone benchmark and decision logs

The one-zone benchmark uses a synthetic zone with 100 expected potential riders per hour, a $10 baseline fare, and enough taxis to serve everyone who requests one. It uses the same demand choice and surge menu as the NYC simulation. [One-zone benchmark notebook](archive/one_zone_benchmark.ipynb)

```bash
uv run --locked pricing benchmark --out-dir experiments/one_zone_benchmark
```

The payoff CSVs report expected rides, gross revenue, cost, and profit for every allowed price combination. A Nash row has zero gain from a unilateral price change for every firm. A joint optimum maximizes their combined expected profit. Each decision CSV traces a separate EXP3 training run and reports action probabilities, the sampled price, observed demand and completed trips, gross revenue, cost, profit, and the weight update. The trace includes the completed trips’ baseline fare total and the offered margin in baseline-fare units. Compare a sampled price with other prices in the payoff table while holding the rival's price fixed.

To log selected zones while running the whole NYC simulation, add `--trace-zones 161 237` to `pricing compare`, `pricing freeze`, or `pricing parallel-freeze`. The numbers are pickup-zone IDs. With tracing enabled, fixed-price phases record their posted prices and outcomes alongside the learning phases.

### NYC market comparison

The [pricing environment](src/market.py) uses PettingZoo's parallel interface. Each platform supplies a vector of zone multipliers through a Gymnasium `Box` action space. Each platform observes the inventory bins for its fleet and receives total profit as its reward. The environment also reports profit by zone so that the existing EXP3 learner can update each zone's price weights. [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/)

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

## License and attribution

This project was developed as part of BlendED's AI+X PBL programme. Add the project's intended license and data-use attribution here before public distribution.