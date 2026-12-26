"""Command-line entry points for preparation, pricing studies, and parallel runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from time import monotonic
from traceback import print_exc

import matplotlib
import numpy as np

matplotlib.use("Agg")

from .algorithms import DEFAULT_EXP3_POLICY, Exp3Policy
from .benchmark import run_one_zone_benchmark
from .data import RAW_TRIP_FILENAME, load_inputs, prepare_demand, prepare_inputs
from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA, DEMAND_MODEL
from .destination import train_and_evaluate_workflow
from .experiments import Scenario, Study, run_freeze_study, run_market_comparison
from .market import DEFAULT_MARGINAL_COST_RATIO, resolve_fleets


def _parser():
    parser = argparse.ArgumentParser(description="NYC ride-hailing pricing experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    demand = commands.add_parser("prepare-demand", help="Prepare fares and demand from raw trips")
    demand.add_argument("--data-dir", type=Path, default=Path("data"))
    demand.add_argument("--raw-trips", type=Path)
    _demand_arguments(demand)

    destination = commands.add_parser("train-destination", help="Train the origin–destination predictor")
    destination.add_argument("--data-dir", type=Path, default=Path("data"))
    destination.add_argument("--sample-size", type=int, default=300_000)

    benchmark = commands.add_parser("benchmark", help="Solve and trace a synthetic one-zone pricing game")
    benchmark.add_argument("--out-dir", type=Path)
    benchmark.add_argument("--arrivals", type=float, default=100)
    benchmark.add_argument("--base-fare", type=float, default=10)
    benchmark.add_argument("--marginal-cost-ratio", type=float, default=DEFAULT_MARGINAL_COST_RATIO,
                           help="Cost per completed trip as a fraction of its baseline fare")
    _demand_arguments(benchmark)
    benchmark.add_argument("--episodes", type=int, default=100)
    benchmark.add_argument("--steps", type=int, default=120)
    benchmark.add_argument("--seed", type=int, default=42)

    comparison = commands.add_parser("compare", help="Compare monopoly and platform competition")
    _market_arguments(comparison, n_states=1)
    comparison.add_argument("--out-dir", type=Path, default=Path("tests"))
    comparison.add_argument("--seed", type=int, default=42)
    comparison.add_argument("--evaluation-episodes", type=int)

    freeze = commands.add_parser("freeze", help="Run one Courthoud freeze/unfreeze experiment")
    _freeze_arguments(freeze, default_variant="retain")
    freeze.add_argument("--seed", type=int, default=42)
    deviator = freeze.add_mutually_exclusive_group()
    deviator.add_argument("--deviator", type=int, default=0)
    deviator.add_argument("--random-deviator", action="store_true")

    parallel = commands.add_parser("parallel-freeze", help="Run freeze tests across seeds and deviators")
    _freeze_arguments(parallel, default_variant="reset")
    parallel.add_argument("--deviators", type=int, nargs="+", default=[0, 1, 2, 3])
    parallel.add_argument("--seeds", type=int, nargs="+", default=[42])
    parallel.add_argument("--cores", type=int)

    return parser


def _demand_arguments(parser):
    parser.add_argument("--theta", type=float, default=DEFAULT_TAXI_THETA,
                        help="Price sensitivity when choosing a ride-hailing firm")
    parser.add_argument("--theta-mode", type=float, default=DEFAULT_MODE_THETA,
                        help="Price sensitivity when choosing between ride-hailing and subway")


def _market_arguments(parser, *, n_states):
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--taxis", type=int, nargs="+", default=[5000])
    parser.add_argument("--n-states", type=int, default=n_states)
    parser.add_argument("--bin-size", type=int, default=10)
    _demand_arguments(parser)
    parser.add_argument("--gamma", type=float, default=DEFAULT_EXP3_POLICY.gamma)
    parser.add_argument("--eta", type=float, default=DEFAULT_EXP3_POLICY.eta)
    parser.add_argument("--reward-normalizer", type=float, default=DEFAULT_EXP3_POLICY.reward_normalizer)
    parser.add_argument("--marginal-cost-ratio", type=float, default=DEFAULT_MARGINAL_COST_RATIO,
                           help="Cost per completed trip as a fraction of its baseline fare")
    parser.add_argument("--trace-zones", type=int, nargs="+", default=(), metavar="PICKUP_ZONE")


def _freeze_arguments(parser, *, default_variant):
    _market_arguments(parser, n_states=10)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--variant", choices=("retain", "reset"), default=default_variant)
    parser.add_argument("--baseline-eval-episodes", type=int, default=70)
    parser.add_argument("--freeze-episodes", type=int, default=70)
    parser.add_argument("--unfreeze-at", type=int)
    parser.add_argument("--post-unfreeze-episodes", type=int, default=70)
    parser.add_argument("--start-day", type=int, default=0)
    parser.add_argument("--start-hour", type=int, default=0)
    parser.add_argument("--ma-window", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--monopoly-scale", type=float)


def _policy(args):
    return Exp3Policy(gamma=args.gamma, eta=args.eta, reward_normalizer=args.reward_normalizer)


def _run_comparison(args):
    run_market_comparison(
        load_inputs(args.data_dir, theta=args.theta, theta_mode=args.theta_mode), args.out_dir,
        episodes=args.episodes, steps=args.steps, fleet_size=args.taxis, seed=args.seed,
        num_platforms=4 if len(args.taxis) == 1 else None,
        theta=args.theta, theta_mode=args.theta_mode, n_states=args.n_states, bin_size=args.bin_size,
        evaluation_episodes=args.evaluation_episodes, policy=_policy(args),
        marginal_cost_ratio=args.marginal_cost_ratio, trace_zones=args.trace_zones,
    )


def _run_freeze(args, fleet, deviator, seed, out_dir):
    freeze_episodes = (
        args.freeze_episodes if args.unfreeze_at is None else args.unfreeze_at - args.baseline_eval_episodes
    )
    if freeze_episodes <= 0:
        raise ValueError("Unfreeze iteration must be after freeze iteration.")
    study = Study(
        args.steps, 0, args.episodes, args.baseline_eval_episodes, freeze_episodes,
        (Scenario("cli", fleet, (deviator,), args.post_unfreeze_episodes),),
    )
    run_freeze_study(
        load_inputs(args.data_dir, theta=args.theta, theta_mode=args.theta_mode), out_dir, study,
        seed=seed, theta=args.theta, theta_mode=args.theta_mode, variants=(args.variant,), n_states=args.n_states,
        bin_size=args.bin_size, start_day=args.start_day, start_hour=args.start_hour,
        policy=_policy(args),
        log_every=args.log_every, ma_window=args.ma_window, dpi=args.dpi,
        monopoly_scale=args.monopoly_scale, flat_output=True,
        marginal_cost_ratio=args.marginal_cost_ratio, trace_zones=args.trace_zones,
    )


def _parallel_job(args, fleet, deviator, seed, root):
    out_dir = root / f"deviator_{deviator}_seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "simulation.log"
    print(f"Starting deviator {deviator}, seed {seed}. Log: {log_path}", flush=True)
    start = monotonic()
    with log_path.open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            _run_freeze(args, fleet, deviator, seed, out_dir)
        except Exception:
            print_exc()
            return log_path, monotonic() - start, False
    return log_path, monotonic() - start, True


def _run_parallel(args, fleet):
    root = args.out_dir or Path("experiments/parallel_runs")
    jobs = dict.fromkeys((deviator, seed) for seed in args.seeds for deviator in args.deviators)
    failures = 0
    with ProcessPoolExecutor(max_workers=args.cores) as pool:
        futures = [pool.submit(_parallel_job, args, fleet, deviator, seed, root) for deviator, seed in jobs]
        for future in as_completed(futures):
            log, duration, success = future.result()
            failures += not success
            status = "Succeeded" if success else "Failed"
            print(f"{status} in {duration:.1f}s. Log: {log}")
    print(f"{len(jobs) - failures}/{len(jobs)} parallel runs succeeded.")
    return int(failures > 0)


def main():
    args = _parser().parse_args()
    if args.command == "benchmark":
        output = args.out_dir or Path("results/one_zone_benchmark") / DEMAND_MODEL / f"mc_{args.marginal_cost_ratio:g}_of_base_fare"
        run_one_zone_benchmark(
            output, arrivals=args.arrivals, base_fare=args.base_fare,
            marginal_cost_ratio=args.marginal_cost_ratio, theta=args.theta, theta_mode=args.theta_mode,
            episodes=args.episodes, steps=args.steps, seed=args.seed,
        )
        print(f"Saved one-zone payoffs and decision logs to {output}")
    elif args.command == "prepare-demand":
        prepare_demand(args.raw_trips or args.data_dir / RAW_TRIP_FILENAME, args.data_dir, theta=args.theta, theta_mode=args.theta_mode)
    elif args.command == "train-destination":
        train_and_evaluate_workflow(
            args.data_dir / "new.parquet", args.data_dir / "destination_model_weights",
            args.data_dir / "destination_predictor.pkl", sample_size=args.sample_size,
        )
    else:
        args.data_dir = prepare_inputs(args.data_dir, args.data_dir / ".prepared", theta=args.theta, theta_mode=args.theta_mode)
        if args.command == "compare":
            _run_comparison(args)
            return 0
        fleet = tuple(resolve_fleets(args.taxis, 4 if len(args.taxis) == 1 else None))
        if args.command == "parallel-freeze":
            return _run_parallel(args, fleet)
        deviator = int(np.random.default_rng(args.seed).integers(len(fleet))) if args.random_deviator else args.deviator
        suffix = "_reset" if args.variant == "reset" else ""
        out_dir = args.out_dir or Path(f"experiments/courthoud_freeze_unfreeze_monopoly{suffix}")
        _run_freeze(args, fleet, deviator, args.seed, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
