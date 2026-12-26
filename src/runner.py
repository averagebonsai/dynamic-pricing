"""Episode loops and optional decision traces for EXP3."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .algorithms import SURGE_MULTIPLIERS, ZoneExp3Adapter


@dataclass
class EpisodeResult:
    revenue: np.ndarray
    operating_cost: np.ndarray
    average_surge: np.ndarray

    @property
    def profit(self):
        return self.revenue - self.operating_cost


class DecisionLog:
    def __init__(self, path, market, pickup_zones):
        self.path = Path(path)
        indices = {zone: idx for idx, zone in market.idx_to_pu.items()}
        unknown = set(pickup_zones) - indices.keys()
        if unknown:
            raise ValueError(f"Unknown pickup zones for decision logging: {sorted(unknown)}")
        self.zones = {zone: indices[zone] for zone in dict.fromkeys(pickup_zones)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.started = False

    def append(self, rows):
        if not rows:
            return
        with self.path.open("a" if self.started else "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            if not self.started:
                writer.writeheader()
            writer.writerows(rows)
        self.started = True


def make_exp3_agents(market, policy, seed):
    return [
        ZoneExp3Adapter(
            market.n_arms, SURGE_MULTIPLIERS, policy.gamma, policy.eta, policy.reward_normalizer,
            np.random.default_rng(seed + 10_000 + firm),
        )
        for firm in range(market.num_platforms)
    ]


def run_exp3_episode(env, agents, steps, *, fixed_prices=None, learners=None,
                     trace=None, phase="training", episode=0, seed=None):
    """Run one episode, updating active learners from profit after trip costs."""
    if steps < 1:
        raise ValueError("An episode needs at least one step.")
    env.reset(seed=seed)
    market = env.market
    agent_ids = env.possible_agents
    if learners is None:
        learners = range(len(agents))
    revenue = np.zeros(len(agents))
    operating_cost = np.zeros(len(agents))
    multiplier_sum = np.zeros(len(agents))
    rows = []
    for step in range(steps):
        actions = {firm: agents[firm].select_actions() for firm in learners}
        if fixed_prices is None:
            prices = np.empty((len(agents), market.n_arms))
        else:
            prices = fixed_prices.copy()
        for firm, action in actions.items():
            prices[firm] = agents[firm].multipliers[action]
        if trace is not None:
            selected = list(trace.zones.values())
            probabilities = [agent.probabilities()[selected] for agent in agents]
            weights_before = [agent.log_weights[selected] for agent in agents]
            taxis = getattr(market, "taxis", None)
            availability = None if taxis is None else np.atleast_2d(taxis)[:, selected].copy()
        _, _, terminations, truncations, info = env.step(dict(zip(agent_ids, prices)))
        updates = {
            firm: agents[firm].update(action, info[agent_ids[firm]]["zone_profit"])
            for firm, action in actions.items()
        }
        if trace is not None:
            for row_index, (zone, idx) in enumerate(trace.zones.items()):
                for firm, agent in enumerate(agents):
                    firm_info = info[agent_ids[firm]]
                    scaled, increments = updates.get(firm, (None, None))
                    action = int(actions[firm][idx]) if firm in actions else None
                    rows.append({
                        "phase": phase, "episode": episode, "step": step, "pickup_zone": zone, "firm_id": firm,
                        "surge_options": json.dumps(agent.multipliers.tolist()),
                        "action_index": action, "chosen_multiplier": prices[firm, idx],
                        "market_multipliers": json.dumps(prices[:, idx].tolist()),
                        "selection_probabilities": json.dumps(probabilities[firm][row_index].tolist()) if firm in actions else None,
                        "log_weights_before": json.dumps(weights_before[firm][row_index].tolist()),
                        "available_taxis": None if availability is None else availability[firm, row_index],
                        "taxi_requests": firm_info["taxi_requests"][idx],
                        "rides_served": firm_info["rides_served"][idx],
                        "baseline_fare_total": firm_info["baseline_fare_total"][idx],
                        "marginal_cost_ratio": market.marginal_cost_ratio,
                        "offered_margin_multiple": prices[firm, idx] - market.marginal_cost_ratio,
                        "gross_revenue": firm_info["gross_revenue"][idx],
                        "operating_cost": firm_info["operating_cost"][idx],
                        "profit": firm_info["zone_profit"][idx],
                        "scaled_reward": None if scaled is None else scaled[idx],
                        "selected_weight_increment": None if increments is None else increments[idx],
                        "log_weights_after": json.dumps(agent.log_weights[idx].tolist()),
                    })
        for firm, agent_id in enumerate(agent_ids):
            revenue[firm] += info[agent_id]["gross_revenue"].sum()
            operating_cost[firm] += info[agent_id]["operating_cost"].sum()
        multiplier_sum += prices.mean(axis=1)
        if all(terminations[agent] or truncations[agent] for agent in agent_ids):
            break
    if trace is not None:
        trace.append(rows)
    return EpisodeResult(revenue, operating_cost, multiplier_sum / (step + 1))
