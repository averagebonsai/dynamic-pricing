"""Experiment configurations, interventions, and their results."""

from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .algorithms import DEFAULT_EXP3_POLICY
from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA
from .market import DEFAULT_MARGINAL_COST_RATIO, MonopolyTaxiEnv, OligopolyTaxiEnv, PricingParallelEnv, resolve_fleets
from .reporting import export_market_comparison, export_monopoly_evaluation, plot_freeze_revenue, save_freeze_summary
from .runner import DecisionLog, make_exp3_agents, run_exp3_episode


@dataclass(frozen=True)
class Scenario:
    name: str
    fleet: tuple[int, ...]
    deviators: tuple[int, ...]
    post_episodes: int

    def __post_init__(self):
        if len(self.fleet) < 2 or any(size <= 0 for size in self.fleet):
            raise ValueError("A freeze study needs two or more positive platform fleets.")
        if not self.deviators or any(not 0 <= firm < len(self.fleet) for firm in self.deviators):
            raise ValueError("Choose at least one deviator with a valid platform index.")


@dataclass(frozen=True)
class Study:
    steps: int
    comparison_episodes: int
    training_episodes: int
    evaluation_episodes: int
    freeze_episodes: int
    scenarios: tuple[Scenario, ...]

    @property
    def fleet_size(self):
        return sum(self.scenarios[0].fleet)


def study_profile(profile):
    equal = (1250, 1250, 1250, 1250)
    unequal = (2000, 1000, 1000, 1000)
    if profile == "quick":
        return Study(6, 10, 5, 3, 3, (
            Scenario("equal", equal, (0,), 5),
            Scenario("unequal", unequal, (0, 1), 5),
        ))
    if profile == "full":
        return Study(120, 70, 100, 70, 70, (
            Scenario("equal", equal, (0,), 140),
            Scenario("unequal", unequal, (0, 1), 70),
            Scenario("unequal_extended", unequal, (0, 1), 140),
        ))
    raise ValueError(f"Unknown study profile {profile!r}")


@dataclass
class MarketComparison:
    monopoly: np.ndarray
    revenue: pd.DataFrame
    surge: pd.DataFrame
    out_dir: Path


@dataclass
class FreezeResult:
    study: str
    variant: str
    seed: int
    deviator: int
    summary: pd.DataFrame
    timeline: pd.DataFrame
    out_dir: Path


def _market(kind, inputs, fleet, *, steps, theta, theta_mode, n_states, bin_size, start_day=0, start_hour=0,
            marginal_cost_ratio=DEFAULT_MARGINAL_COST_RATIO):
    latent, graph, predictor, destinations, fares = inputs
    market = kind(
        latent, graph, predictor, destinations, fleet_size=fleet,
        n_states=n_states, bin_size=bin_size, theta=theta, theta_mode=theta_mode, steps_per_episode=steps,
        start_day=start_day, start_hour=start_hour, marginal_cost_ratio=marginal_cost_ratio, **fares,
    )
    return PricingParallelEnv(market)


def _train_exp3(market, policy, seed, steps, episodes, log_every=0, *, trace=None):
    if steps < 1 or episodes < 1:
        raise ValueError("EXP3 training needs at least one episode and one step.")
    agents = make_exp3_agents(market.market, policy, seed)
    _phase(market, agents, steps, episodes, log_every, "baseline train", trace=trace, seed=seed)
    return agents


def _expected_prices(agents):
    return np.stack([agent.expected_multipliers() for agent in agents])


def _evaluate_fixed(market, agents, prices, steps, episodes, log_every=0, *, trace=None):
    if episodes < 1:
        raise ValueError("The fixed-policy evaluation needs at least one episode.")
    return _phase(
        market, agents, steps, episodes, log_every, "baseline evaluation", prices=prices, learners=(), trace=trace,
    )


def _monopoly_evaluation(
    inputs, fleet_size, seed, policy, episodes, evaluation_episodes, market_params, *, trace_path=None, trace_zones=(),
):
    if evaluation_episodes < 1:
        raise ValueError("The monopoly benchmark needs at least one evaluation episode.")
    print(f"Monopoly EXP3: {episodes} training episodes, {evaluation_episodes} evaluation episodes", flush=True)
    monopoly = _market(MonopolyTaxiEnv, inputs, fleet_size, **market_params)
    steps = market_params["steps"]
    trace = DecisionLog(trace_path, monopoly.market, trace_zones) if trace_zones else None
    agents = _train_exp3(monopoly, policy, seed, steps, episodes, trace=trace)
    prices = _expected_prices(agents)
    scores = _evaluate_fixed(monopoly, agents, prices, steps, evaluation_episodes, trace=trace)
    revenue = np.array([score.revenue[0] for score in scores])
    costs = np.array([score.operating_cost[0] for score in scores])
    return revenue, costs, prices[0], list(monopoly.market.idx_to_pu.values())


def run_monopoly_benchmark(
    inputs, *, fleet_size, episodes, steps, evaluation_episodes=None, seed=42, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA,
    policy=DEFAULT_EXP3_POLICY, n_states=1, bin_size=10, start_day=0, start_hour=0,
    marginal_cost_ratio=DEFAULT_MARGINAL_COST_RATIO,
):
    """Train EXP3 and return monopoly revenue from a separate fixed-policy evaluation."""
    params = dict(
        steps=steps, theta=theta, theta_mode=theta_mode, n_states=n_states, bin_size=bin_size, start_day=start_day, start_hour=start_hour,
        marginal_cost_ratio=marginal_cost_ratio,
    )
    evaluation_episodes = episodes if evaluation_episodes is None else evaluation_episodes
    revenue, _, _, _ = _monopoly_evaluation(inputs, fleet_size, seed, policy, episodes, evaluation_episodes, params)
    return revenue


def run_market_comparison(
    inputs, out_dir, *, episodes, steps, evaluation_episodes=None, fleet_size=5000, num_platforms=None,
    seed=42, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA, policy=DEFAULT_EXP3_POLICY, n_states=1, bin_size=10,
    marginal_cost_ratio=DEFAULT_MARGINAL_COST_RATIO, trace_zones=(),
):
    out_dir = Path(out_dir)
    params = dict(steps=steps, theta=theta, theta_mode=theta_mode, n_states=n_states, bin_size=bin_size,
                  marginal_cost_ratio=marginal_cost_ratio)
    fleets = resolve_fleets(fleet_size, num_platforms)
    evaluation_episodes = episodes if evaluation_episodes is None else evaluation_episodes
    monopoly_revenue, monopoly_cost, monopoly_prices, zones = _monopoly_evaluation(
        inputs, sum(fleets), seed, policy, episodes, evaluation_episodes, params,
        trace_path=out_dir / "monopoly_decisions.csv", trace_zones=trace_zones,
    )
    print(
        f"EXP3 across {len(fleets)} platforms: {episodes} training episodes, "
        f"{evaluation_episodes} evaluation episodes",
        flush=True,
    )
    competition = _market(OligopolyTaxiEnv, inputs, fleets, **params)
    trace = DecisionLog(out_dir / "oligopoly_decisions.csv", competition.market, trace_zones) if trace_zones else None
    agents = _train_exp3(competition, policy, seed, steps, episodes, trace=trace)
    competition_prices = _expected_prices(agents)
    evaluated = _evaluate_fixed(competition, agents, competition_prices, steps, evaluation_episodes, trace=trace)
    competition_revenue = np.stack([score.revenue for score in evaluated])
    competition_cost = np.stack([score.operating_cost for score in evaluated])
    revenue, surge = export_market_comparison(
        monopoly_revenue, competition_revenue, monopoly_prices, competition_prices, zones, out_dir,
        theta=theta, theta_mode=theta_mode, policy=policy, seed=seed, training_episodes=episodes, fleet_size=sum(fleets),
        monopoly_cost=monopoly_cost, competition_cost=competition_cost, marginal_cost_ratio=marginal_cost_ratio,
    )
    return MarketComparison(monopoly_revenue, revenue, surge, out_dir)


def _phase(market, agents, steps, episodes, log_every, label, *, prices=None, learners=None, trace=None, seed=None):
    rows = []
    for episode in range(episodes):
        result = run_exp3_episode(
            market, agents, steps, fixed_prices=prices, learners=learners, trace=trace, phase=label, episode=episode,
            seed=seed if episode == 0 else None,
        )
        rows.append(result)
        if log_every and (episode == 0 or (episode + 1) % log_every == 0):
            print(f"{label} {episode + 1}/{episodes} | revenue={result.revenue.round(2)} | profit={result.profit.round(2)} | avg_mult={result.average_surge.round(3)}")
    return rows


def _timeline(phases, fleet, deviator):
    before, during, after = phases
    freeze_at, unfreeze_at = len(before), len(before) + len(during)
    rows = []
    for episode, result in enumerate(before + during + after):
        for firm, size in enumerate(fleet):
            in_freeze = freeze_at <= episode < unfreeze_at
            frozen = in_freeze and firm != deviator
            if episode < freeze_at:
                phase = "before_freeze_expected_policy_eval"
            elif in_freeze:
                phase = "after_freeze_expected_policy_frozen" if frozen else "after_freeze_deviator_learning"
            else:
                phase = "after_unfreeze_all_learning"
            rows.append({
                "iteration": episode, "phase": phase, "firm_id": firm,
                "profit": result.profit[firm], "avg_multiplier": result.average_surge[firm],
                "gross_revenue": result.revenue[firm], "operating_cost": result.operating_cost[firm],
                "is_deviator": int(firm == deviator), "is_frozen": int(frozen),
                "freeze_iteration": freeze_at, "unfreeze_iteration": unfreeze_at,
                "revenue_per_taxi": result.revenue[firm] / size, "profit_per_taxi": result.profit[firm] / size,
            })
    return pd.DataFrame(rows)


def _write_freeze_result(scenario, variant, seed, deviator, phases, benchmark, folder, ma_window, dpi):
    timeline = _timeline(phases, scenario.fleet, deviator)
    timeline.to_csv(folder / f"courthoud_freeze_unfreeze_timeline_deviator_firm_{deviator}.csv", index=False)
    if benchmark is not None:
        benchmark = np.asarray(benchmark, dtype=float)[:timeline["iteration"].nunique()]
        missing = timeline["iteration"].nunique() - len(benchmark)
        if missing:
            benchmark = np.pad(benchmark, (0, missing), constant_values=benchmark.mean())
    reset = variant == "reset"
    summary = save_freeze_summary(timeline, folder, deviator, scenario.fleet, reset_weights=reset)
    plot_freeze_revenue(timeline, folder, deviator, ma_window, dpi, benchmark, scenario.fleet, reset_weights=reset)
    return FreezeResult(scenario.name, variant, seed, deviator, summary, timeline, folder)


def run_freeze_study(
    inputs, out_dir, study, *, seed=42, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA, variants=("retain", "reset"),
    n_states=10, bin_size=10, start_day=0, start_hour=0, policy=DEFAULT_EXP3_POLICY,
    log_every=10, ma_window=10, dpi=170, monopoly_scale=None,
    flat_output=False, marginal_cost_ratio=DEFAULT_MARGINAL_COST_RATIO, trace_zones=(),
):
    """Use one EXP3 policy for the competitive treatments and their monopoly benchmarks."""
    if flat_output and (len(study.scenarios) != 1 or len(study.scenarios[0].deviators) != 1 or len(variants) != 1):
        raise ValueError("Flat output requires one scenario, deviator, and variant.")
    out_dir = Path(out_dir)
    params = dict(
        steps=study.steps, theta=theta, theta_mode=theta_mode, n_states=n_states, bin_size=bin_size,
        start_day=start_day, start_hour=start_hour, marginal_cost_ratio=marginal_cost_ratio,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    totals = dict.fromkeys(sum(scenario.fleet) for scenario in study.scenarios)
    for total in totals:
        revenues, costs, _, _ = _monopoly_evaluation(
            inputs, total, seed, policy, study.training_episodes, study.evaluation_episodes, params,
            trace_path=out_dir / f"monopoly_{total}_decisions_seed_{seed}.csv", trace_zones=trace_zones,
        )
        totals[total] = revenues
        filename = (
            f"monopoly_benchmark_seed_{seed}.csv" if len(totals) == 1
            else f"monopoly_benchmark_{total}_taxis_seed_{seed}.csv"
        )
        export_monopoly_evaluation(
            out_dir / filename, revenues, theta=theta, theta_mode=theta_mode, policy=policy, seed=seed,
            training_episodes=study.training_episodes, fleet_size=total, operating_cost=costs,
            marginal_cost_ratio=marginal_cost_ratio,
        )

    results = []
    for fleet in dict.fromkeys(scenario.fleet for scenario in study.scenarios):
        scale = 1 / len(fleet) if monopoly_scale is None else monopoly_scale
        benchmark = totals[sum(fleet)] * scale
        scenarios = [scenario for scenario in study.scenarios if scenario.fleet == fleet]
        market = _market(OligopolyTaxiEnv, inputs, fleet, **params)
        print(f"Freeze study, fleet {fleet}, seed {seed}", flush=True)
        log_dir = out_dir if flat_output else out_dir / scenarios[0].name
        log_dir.mkdir(parents=True, exist_ok=True)
        training_log = nullcontext() if flat_output else (log_dir / f"training_seed_{seed}.log").open("w")
        trace = DecisionLog(log_dir / f"baseline_decisions_seed_{seed}.csv", market.market, trace_zones) if trace_zones else None
        with training_log as log, (redirect_stdout(log) if log else nullcontext()):
            agents = _train_exp3(market, policy, seed, study.steps, study.training_episodes, log_every, trace=trace)
        prices = _expected_prices(agents)
        phase_log_every = log_every if flat_output else 0
        before = _evaluate_fixed(market, agents, prices, study.steps, study.evaluation_episodes, phase_log_every, trace=trace)
        rng_after_evaluation = market.market.rng.get_state()

        for deviator in dict.fromkeys(firm for scenario in scenarios for firm in scenario.deviators):
            applicable = [scenario for scenario in scenarios if deviator in scenario.deviators]
            market.market.rng.set_state(rng_after_evaluation)
            deviating_agents = deepcopy(agents)
            freeze_trace = (DecisionLog(log_dir / f"freeze_decisions_{deviator}_seed_{seed}.csv", market.market, trace_zones)
                            if trace_zones else None)
            during = _phase(
                market, deviating_agents, study.steps, study.freeze_episodes, phase_log_every,
                "freeze", prices=prices, learners=(deviator,), trace=freeze_trace,
            )
            rng_after_freeze = market.market.rng.get_state()
            for variant in variants:
                print(f"  Deviator {deviator}, {variant} rival weights", flush=True)
                market.market.rng.set_state(rng_after_freeze)
                responders = deepcopy(deviating_agents)
                if variant == "reset":
                    for firm, agent in enumerate(responders):
                        if firm != deviator:
                            agent.log_weights.fill(0.0)
                folders = [
                    out_dir if flat_output else out_dir / scenario.name / variant / f"deviator_{deviator}_seed_{seed}"
                    for scenario in applicable
                ]
                for folder in folders:
                    folder.mkdir(parents=True, exist_ok=True)
                longest = max(range(len(applicable)), key=lambda index: applicable[index].post_episodes)
                response_log = nullcontext() if flat_output else (folders[longest] / "simulation.log").open("w")
                post_trace = (DecisionLog(folders[longest] / "post_unfreeze_decisions.csv", market.market, trace_zones)
                              if trace_zones else None)
                with response_log as log, (redirect_stdout(log) if log else nullcontext()):
                    after = _phase(market, responders, study.steps, applicable[longest].post_episodes, log_every, "post-unfreeze", trace=post_trace)
                for scenario, folder in zip(applicable, folders):
                    if folder != folders[longest]:
                        (folder / "simulation.log").write_text(
                            f"Shared episode prefix. See {folders[longest].relative_to(out_dir) / 'simulation.log'}.\n"
                        )
                    results.append(_write_freeze_result(
                        scenario, variant, seed, deviator, (before, during, after[:scenario.post_episodes]),
                        benchmark, folder, ma_window, dpi,
                    ))
    ordering = {scenario.name: index for index, scenario in enumerate(study.scenarios)}
    return sorted(results, key=lambda result: (ordering[result.study], result.deviator, variants.index(result.variant)))
