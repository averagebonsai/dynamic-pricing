"""One-zone Q-learning experiments with matched intervention and control runs."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .algorithms import SURGE_MULTIPLIERS
from .benchmark import OneZoneMarket, _payoffs
from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA
from .market import DEFAULT_MARGINAL_COST_RATIO


@dataclass(frozen=True)
class OneZoneStudy:
    seeds: tuple[int, ...] = tuple(range(42, 50))
    training_turns: int = 1_500_000
    turns: int = 300
    intervention_turn: int = 100
    alpha: float = 0.15
    beta: float = 2e-5
    discount: float = 0.95
    arrivals: float = 100
    base_fare: float = 10
    cost_ratio: float = DEFAULT_MARGINAL_COST_RATIO
    theta: float = DEFAULT_TAXI_THETA
    theta_mode: float = DEFAULT_MODE_THETA
    multipliers: tuple[float, ...] = SURGE_MULTIPLIERS

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Supply at least one seed and use each seed only once.")
        if self.training_turns < 1 or not 1 <= self.intervention_turn < self.turns:
            raise ValueError("The intervention needs prior learning and at least one subsequent turn.")
        if not (0 < self.alpha <= 1 and 0 < self.beta < np.inf and 0 <= self.discount < 1):
            raise ValueError("Invalid Q-learning rate, exploration decay, or discount.")
        if len(self.multipliers) < 2 or not all(
            np.isfinite(m) and m > 0 for m in self.multipliers
        ) or not np.all(np.diff(self.multipliers) > 0):
            raise ValueError("The price menu needs at least two positive, distinct, ascending multipliers.")


class _IndependentQLearners:
    """Independent Q-tables for each seed and firm, with last round's profile as state."""

    def __init__(self, payoffs, study):
        self.payoffs = payoffs
        self.firms = payoffs.shape[1]
        self.multipliers = np.asarray(study.multipliers)
        self.actions = len(self.multipliers)
        self.study = study
        self.runs = np.arange(len(study.seeds))[:, None]
        self.firm_ids = np.arange(self.firms)
        self.profile_weights = self.actions ** np.arange(self.firms - 1, -1, -1)
        action_payoffs = payoffs.reshape((self.actions,) * self.firms + (self.firms,))
        initial = np.stack([
            action_payoffs[..., firm].mean(axis=tuple(i for i in self.firm_ids if i != firm))
            for firm in self.firm_ids
        ]) / (1 - study.discount)
        self.q = np.broadcast_to(
            initial[None, :, None, :], (len(self.runs), self.firms, len(payoffs), self.actions),
        ).copy()
        self.state = np.zeros(len(self.runs), dtype=int)

    def step(self, explore_draws, random_actions, epsilon, *, forced_action=None, frozen_firm=None):
        q = self.q
        state = self.state[:, None]
        greedy = q[self.runs, self.firm_ids, state].argmax(axis=-1)
        actions = np.where(explore_draws < epsilon, random_actions, greedy)
        if forced_action is not None:
            actions[:, 0] = forced_action
        self.state = actions @ self.profile_weights
        profit = self.payoffs[self.state]
        future = q[self.runs, self.firm_ids, self.state[:, None]].max(axis=-1)
        selected = (self.runs, self.firm_ids, state, actions)
        update = self.study.alpha * (profit + self.study.discount * future - q[selected])
        if frozen_firm is not None:
            update[:, frozen_firm] = 0.0
        q[selected] += update
        return actions, profit, update

    def draws(self, rngs, turns):
        shape = (turns, self.firms)
        explore = np.stack([rng.random(shape) for rng in rngs], axis=1)
        actions = np.stack([rng.integers(self.actions, size=shape) for rng in rngs], axis=1)
        return explore, actions

    def train(self, *, record=False, detailed_rounds=range(0)):
        rngs = [np.random.default_rng([seed, self.firms, 0]) for seed in self.study.seeds]
        initial_actions = np.stack([rng.integers(self.actions, size=self.firms) for rng in rngs])
        self.state = initial_actions @ self.profile_weights
        windows, stable, details = self.play_windows(
            rngs, 0, self.study.training_turns, record=record, track_stability=record,
            detailed_rounds=detailed_rounds,
        )
        return rngs, windows, stable, details

    def play_windows(self, rngs, first_round, end_round, *, record=True, track_stability=False,
                     frozen_firm=None, exploration_origin=0, detailed_rounds=range(0),
                     force_best_response=False, discount_profits=False, previous_stable_rounds=None):
        last_change = (
            np.zeros(len(self.runs), dtype=int)
            if previous_stable_rounds is None else first_round - previous_stable_rounds
        )
        windows, details = [], []
        for start in range(first_round, end_round, 8192):
            stop = min(start + 8192, end_round)
            explore, actions = self.draws(rngs, stop - start)
            age = np.arange(start, stop) - exploration_origin
            epsilon = np.repeat(np.exp(-self.study.beta * age)[:, None], self.firms, axis=1)
            if frozen_firm is not None:
                epsilon[:, frozen_firm] = 0
            total_prices = np.zeros((len(self.runs), self.firms))
            total_profit = np.zeros_like(total_prices)
            discounted_profit = np.zeros_like(total_prices)
            discounts = self.study.discount ** np.arange(start - first_round, stop - first_round) if discount_profits else None
            for turn, (draws, random_actions, rate) in enumerate(zip(explore, actions, epsilon), start=start):
                log_round = turn in detailed_rounds
                if track_stability or log_round:
                    previous_state = self.state[:, None]
                    selection = (self.runs, self.firm_ids, previous_state)
                    q_before = self.q[selection]
                if track_stability:
                    # Only the state just played can have its greedy action change.
                    before = q_before.argmax(axis=-1)
                forced = force_best_response and turn == first_round
                if forced:
                    best, _ = self.best_response()
                    played, profit, _ = self.step(draws, random_actions, rate, forced_action=best, frozen_firm=0)
                else:
                    played, profit, _ = self.step(draws, random_actions, rate, frozen_firm=frozen_firm)
                if track_stability:
                    changed = np.any(self.q[selection].argmax(axis=-1) != before, axis=1)
                    last_change[changed] = turn + 1
                if record:
                    total_prices += self.multipliers[played]
                    total_profit += profit
                if discounts is not None and discounts[turn - start] > 0:
                    discounted_profit += discounts[turn - start] * profit
                if log_round:
                    previous_actions = (previous_state // self.profile_weights) % self.actions
                    chosen_q_before = np.take_along_axis(q_before, played[..., None], axis=-1)
                    chosen_q_after = self.q[self.runs, self.firm_ids, previous_state, played]
                    details.append(pd.DataFrame({
                        "turn": turn,
                        "seed": np.repeat(self.study.seeds, self.firms),
                        "firm": np.tile(self.firm_ids, len(self.runs)),
                        "multiplier": self.multipliers[played].ravel(),
                        "previous_multiplier": self.multipliers[previous_actions].ravel(),
                        "expected_profit": profit.ravel(),
                        "q_before": chosen_q_before.ravel(),
                        "q_after": chosen_q_after.ravel(),
                        "greedy_multiplier_before": self.multipliers[q_before.argmax(axis=-1)].ravel(),
                        "forced": forced & (np.tile(self.firm_ids, len(self.runs)) == 0),
                    }))
            if record:
                count = stop - start
                window = pd.DataFrame({
                    "first_round": start,
                    "last_round": stop - 1,
                    "firms": self.firms,
                    "seed": np.repeat(self.study.seeds, self.firms),
                    "firm": np.tile(self.firm_ids, len(self.runs)),
                    "multiplier": total_prices.ravel() / count,
                    "expected_profit": total_profit.ravel() / count,
                    "epsilon": np.tile(epsilon.mean(axis=0), len(self.runs)),
                    "start_epsilon": np.tile(epsilon[0], len(self.runs)),
                    "end_epsilon": np.tile(epsilon[-1], len(self.runs)),
                })
                if discount_profits:
                    window["discounted_profit"] = discounted_profit.ravel()
                windows.append(window)
        return windows, end_round - last_change, details

    def best_response(self):
        rival = self.state % self.actions
        previous = self.state // self.actions
        profits = self.payoffs[:, 0].reshape(self.actions, self.actions)[:, rival]
        best = profits.argmax(axis=0)
        previously_best = np.isclose(profits[previous, np.arange(len(previous))], profits.max(axis=0))
        return np.where(previously_best, previous, best), profits.max(axis=0) - self.payoffs[self.state, 0]

    def rollout(self, protocol, arm, *, draws=None):
        if draws is None:
            rngs = [np.random.default_rng([seed, self.firms, 1]) for seed in self.study.seeds]
            draws = self.draws(rngs, self.study.turns)
        explore, random_actions = draws
        n_seeds = len(self.study.seeds)
        rows = []
        for turn, (draws, random) in enumerate(zip(explore, random_actions), start=1):
            age = self.study.training_turns + turn - 1
            epsilon = np.full(self.firms, np.exp(-self.study.beta * age))
            forced_action, best_response_gain, frozen_firm = None, None, None
            previous = (self.state[:, None] // self.profile_weights) % self.actions
            if protocol == "courthoud" and turn >= self.study.intervention_turn:
                epsilon[1] = 0
                frozen_firm = 1
                if arm == "intervention":
                    epsilon[0] = np.exp(-self.study.beta * (turn - self.study.intervention_turn))
            if protocol == "calvano" and arm == "intervention" and turn == self.study.intervention_turn:
                forced_action, best_response_gain = self.best_response()
                frozen_firm = 0
            actions, profit, update = self.step(
                draws, random, epsilon, forced_action=forced_action, frozen_firm=frozen_firm,
            )
            rows.append(pd.DataFrame({
                "seed": np.repeat(self.study.seeds, self.firms),
                "turn": turn,
                "firm": np.tile(self.firm_ids, n_seeds),
                "multiplier": self.multipliers[actions].ravel(),
                "previous_multiplier": self.multipliers[previous].ravel(),
                "expected_profit": profit.ravel(),
                "epsilon": np.tile(epsilon, n_seeds),
                "q_update": update.ravel(),
                "forced": (forced_action is not None) & (np.tile(self.firm_ids, n_seeds) == 0),
                "best_response_gain": (
                    np.column_stack((best_response_gain, np.full(n_seeds, np.nan))).ravel()
                    if best_response_gain is not None else np.nan
                ),
                "arm": arm,
            }))
        return pd.concat(rows, ignore_index=True)


def _one_zone_game(firms, study):
    market = OneZoneMarket(
        firms, study.arrivals, study.base_fare, study.cost_ratio, study.theta, study.seeds[0],
        theta_mode=study.theta_mode,
    )
    table = _payoffs(market, study.multipliers)
    profit_columns = [f"firm_{i + 1}_expected_profit" for i in range(firms)]
    return _IndependentQLearners(table[profit_columns].to_numpy(), study), table


def run_one_zone_intervention(protocol, study=OneZoneStudy()):
    """Train one and two firms, then compare matched runs over the study horizon."""
    if protocol not in {"calvano", "courthoud"}:
        raise ValueError("Choose calvano or courthoud.")
    benchmarks = {}
    rollouts = []
    for firms in (1, 2):
        learners, benchmarks[firms] = _one_zone_game(firms, study)
        learners.train()
        if firms == 1:
            rollouts.append(learners.rollout("monopoly", "monopoly"))
        else:
            initial_q, initial_state = learners.q.copy(), learners.state.copy()
            for arm in ("control", "intervention"):
                learners.q, learners.state = initial_q.copy(), initial_state.copy()
                rollouts.append(learners.rollout(protocol, arm))
    return pd.concat(rollouts, ignore_index=True), benchmarks


def run_calvano_stability_experiment(learning_rounds=500_000, response_rounds=300, stability_rounds=100_000, *,
                                     multipliers=SURGE_MULTIPLIERS, require_stability=True):
    """Track learning from round zero and branch at a verified stable policy."""
    if not 1 <= stability_rounds <= learning_rounds:
        raise ValueError("The stability window must fit within the learning rounds.")
    study = OneZoneStudy(
        training_turns=learning_rounds, turns=response_rounds, intervention_turn=1, multipliers=multipliers,
    )
    benchmarks, learning, stability, traces = {}, [], [], []
    for firms in (1, 2):
        learners, benchmarks[firms] = _one_zone_game(firms, study)
        rngs, windows, stable, _ = learners.train(record=True)
        learning.extend(windows)
        stability.append(pd.DataFrame({"firms": firms, "seed": study.seeds, "stable_rounds": stable}))
        if require_stability and firms == 2 and np.any(stable < stability_rounds):
            unsettled = np.asarray(study.seeds)[stable < stability_rounds].tolist()
            raise ValueError(f"Duopoly policies have not met the stability criterion in seeds {unsettled}.")
        draws = learners.draws(rngs, response_rounds)
        if firms == 1:
            traces.append(learners.rollout("monopoly", "monopoly", draws=draws))
            continue
        initial_q, initial_state = learners.q.copy(), learners.state.copy()
        for arm in ("control", "intervention"):
            learners.q, learners.state = initial_q.copy(), initial_state.copy()
            traces.append(learners.rollout("calvano", arm, draws=draws))

    trace = pd.concat(traces, ignore_index=True)
    trace["turn"] += learning_rounds - 1
    return pd.concat(learning, ignore_index=True), pd.concat(stability, ignore_index=True), trace, benchmarks


def run_calvano_long_experiment(intervention_round=600_000, total_rounds=1_200_000, *,
                               zoom_rounds=50, multipliers=SURGE_MULTIPLIERS, discount=OneZoneStudy.discount):
    """Run a long, matched response with a round-by-round trace around the shock."""
    if not 1 <= zoom_rounds <= intervention_round or intervention_round + zoom_rounds >= total_rounds:
        raise ValueError("The close-up must fit on both sides of the intervention.")
    study = OneZoneStudy(training_turns=intervention_round, multipliers=multipliers, discount=discount)
    before_zoom = range(intervention_round - zoom_rounds, intervention_round)
    after_zoom = range(intervention_round, intervention_round + zoom_rounds + 1)
    monopoly, monopoly_payoffs = _one_zone_game(1, study)
    rngs, before, _, _ = monopoly.train(record=True)
    after, _, _ = monopoly.play_windows(rngs, intervention_round, total_rounds)
    windows = [pd.concat(before + after, ignore_index=True).assign(arm="monopoly")]

    duopoly, duopoly_payoffs = _one_zone_game(2, study)
    rngs, before, stable, closeup = duopoly.train(record=True, detailed_rounds=before_zoom)
    windows.append(pd.concat(before, ignore_index=True).assign(arm="baseline"))
    details = [pd.concat(closeup, ignore_index=True).assign(arm="baseline")]
    initial_q, initial_state = duopoly.q.copy(), duopoly.state.copy()
    for arm in ("control", "intervention"):
        duopoly.q, duopoly.state = initial_q.copy(), initial_state.copy()
        after, _, closeup = duopoly.play_windows(
            deepcopy(rngs), intervention_round, total_rounds, detailed_rounds=after_zoom,
            force_best_response=arm == "intervention", discount_profits=True,
        )
        windows.append(pd.concat(after, ignore_index=True).assign(arm=arm))
        details.append(pd.concat(closeup, ignore_index=True).assign(arm=arm))
    stability = pd.DataFrame({"seed": study.seeds, "stable_rounds": stable})
    return (
        pd.concat(windows, ignore_index=True), pd.concat(details, ignore_index=True),
        stability, {1: monopoly_payoffs, 2: duopoly_payoffs},
    )


def run_courthoud_retraining_experiment(reset_round=500_000, total_rounds=1_000_000, stability_rounds=100_000, *,
                                       multipliers=SURGE_MULTIPLIERS, require_stability=True):
    """Continue from a stable duopoly with only one firm's learning active."""
    if not 1 <= stability_rounds <= reset_round < total_rounds:
        raise ValueError("Choose a stability window before the reset and a horizon after it.")
    study = OneZoneStudy(training_turns=reset_round, multipliers=multipliers)
    late_start = reset_round + (total_rounds - reset_round) * 9 // 10
    monopoly, _ = _one_zone_game(1, study)
    rngs, before, _, _ = monopoly.train(record=True)
    after, _, _ = monopoly.play_windows(rngs, reset_round, total_rounds)
    monopoly_windows = pd.concat(before + after, ignore_index=True).assign(arm="monopoly")

    duopoly, _ = _one_zone_game(2, study)
    rngs, before, stable, _ = duopoly.train(record=True)
    if require_stability and np.any(stable < stability_rounds):
        unsettled = np.asarray(study.seeds)[stable < stability_rounds].tolist()
        raise ValueError(f"Duopoly policies have not met the stability criterion in seeds {unsettled}.")
    results = [monopoly_windows, pd.concat(before, ignore_index=True).assign(arm="baseline")]
    initial_q, initial_state = duopoly.q.copy(), duopoly.state.copy()
    for arm, origin in (("control", 0), ("intervention", reset_round)):
        duopoly.q, duopoly.state = initial_q.copy(), initial_state.copy()
        arm_rngs = deepcopy(rngs)
        early, _, _ = duopoly.play_windows(arm_rngs, reset_round, late_start, frozen_firm=1, exploration_origin=origin)
        late, _, _ = duopoly.play_windows(arm_rngs, late_start, total_rounds, frozen_firm=1, exploration_origin=origin)
        results.append(pd.concat(early + late, ignore_index=True).assign(arm=arm))
    stability = pd.DataFrame({"seed": study.seeds, "stable_rounds": stable})
    return pd.concat(results, ignore_index=True), stability, late_start


def run_alternating_courthoud_experiment(first_reset=300_000, interval=200_000, resets=6, *,
                                         multipliers=SURGE_MULTIPLIERS):
    """Alternate which firm retrains, carrying both policies from one phase to the next."""
    if min(first_reset, interval, resets) < 1:
        raise ValueError("The initial horizon, reset interval, and number of resets must all be positive.")
    study = OneZoneStudy(training_turns=first_reset, multipliers=multipliers)
    duopoly, _ = _one_zone_game(2, study)
    rngs, before, stable, _ = duopoly.train(record=True)
    results = [pd.concat(before, ignore_index=True).assign(phase=0, retraining_firm=-1)]
    stability = []
    for phase in range(1, resets + 1):
        start = first_reset + (phase - 1) * interval
        retraining_firm = (phase - 1) % 2
        stability.append(pd.DataFrame({
            "phase": phase,
            "reset_round": start,
            "retraining_firm": retraining_firm,
            "seed": study.seeds,
            "stable_rounds": stable,
        }))
        windows, stable, _ = duopoly.play_windows(
            rngs, start, start + interval, track_stability=True, frozen_firm=1 - retraining_firm,
            exploration_origin=start, previous_stable_rounds=stable,
        )
        results.append(pd.concat(windows, ignore_index=True).assign(phase=phase, retraining_firm=retraining_firm))
    return pd.concat(results, ignore_index=True), pd.concat(stability, ignore_index=True)
