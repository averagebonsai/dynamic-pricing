"""One-zone expected payoffs and an EXP3 decision trace without fleet constraints."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .algorithms import DEFAULT_EXP3_POLICY, SURGE_MULTIPLIERS
from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA, DEMAND_MODEL, ride_choice_probabilities, validate_theta
from .market import DEFAULT_MARGINAL_COST_RATIO, PricingParallelEnv
from .runner import DecisionLog, make_exp3_agents, run_exp3_episode


class OneZoneMarket:
    n_arms = 1
    n_states = 1
    idx_to_pu = {0: 0}  # Synthetic zone, independent of the NYC data.

    def __init__(self, firms, arrivals, base_fare, marginal_cost_ratio, theta, seed, *,
                 theta_mode=DEFAULT_MODE_THETA, steps=120):
        self.num_platforms = firms
        self.arrivals = arrivals
        self.base_fare = base_fare
        self.marginal_cost_ratio = marginal_cost_ratio
        self.trip_cost = base_fare * marginal_cost_ratio
        self.theta = theta
        self.theta_mode = theta_mode
        self.rng = np.random.default_rng(seed)
        self.steps = steps

    def reset(self, *, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        return self._get_states()

    def expected_rides(self, prices):
        return self.arrivals * ride_choice_probabilities(prices, self.theta, theta_mode=self.theta_mode)[:-1]

    def step_prices(self, prices):
        # Poisson thinning gives one independent count per taxi option.
        rides = self.rng.poisson(self.expected_rides(prices))
        baseline_fare_total = rides * self.base_fare
        revenue = baseline_fare_total * prices
        costs = rides * self.trip_cost
        info = {"gross_revenue": revenue, "operating_cost": costs, "baseline_fare_total": baseline_fare_total,
                "taxi_requests": rides, "rides_served": rides}
        self.current_step += 1
        return self._get_states(), revenue - costs, self.current_step >= self.steps, info

    def _get_states(self):
        return np.zeros((self.num_platforms, 1), dtype=int)


def _payoffs(market, multipliers=SURGE_MULTIPLIERS):
    profiles = list(product(multipliers, repeat=market.num_platforms))
    prices = np.asarray(profiles)
    rides = market.expected_rides(prices.T).T
    profits = (prices * market.base_fare - market.trip_cost) * rides
    by_profile = dict(zip(profiles, profits))
    data = {}
    for firm in range(market.num_platforms):
        number = firm + 1
        data[f"firm_{number}_multiplier"] = prices[:, firm]
        data[f"firm_{number}_fare"] = prices[:, firm] * market.base_fare
        data[f"firm_{number}_margin_multiple"] = prices[:, firm] - market.marginal_cost_ratio
        data[f"firm_{number}_expected_rides"] = rides[:, firm]
        data[f"firm_{number}_expected_revenue"] = prices[:, firm] * market.base_fare * rides[:, firm]
        data[f"firm_{number}_expected_cost"] = market.trip_cost * rides[:, firm]
        data[f"firm_{number}_expected_profit"] = profits[:, firm]
        data[f"firm_{number}_best_response_gain"] = [
            max(by_profile[p[:firm] + (action,) + p[firm + 1:]][firm] for action in multipliers)
            - payoff[firm]
            for p, payoff in zip(profiles, profits)
        ]
    result = pd.DataFrame(data).assign(
        demand_model=DEMAND_MODEL, base_fare=market.base_fare, cost_per_trip=market.trip_cost,
        marginal_cost_ratio=market.marginal_cost_ratio, taxi_theta=market.theta, theta_mode=market.theta_mode,
        potential_riders_per_hour=market.arrivals, expected_subway_riders=market.arrivals - rides.sum(axis=1),
    )
    gains = result.filter(like="_best_response_gain")
    joint = profits.sum(axis=1)
    result["total_expected_profit"] = joint
    result["is_nash"] = (gains <= 1e-9).all(axis=1)
    result["is_joint_optimum"] = np.isclose(joint, joint.max(), rtol=0, atol=1e-9)
    return result


def run_one_zone_benchmark(
    out_dir, *, arrivals=100, base_fare=10.0,
    marginal_cost_ratio=DEFAULT_MARGINAL_COST_RATIO, theta=DEFAULT_TAXI_THETA,
    episodes=100, steps=120, seed=42, policy=DEFAULT_EXP3_POLICY, theta_mode=DEFAULT_MODE_THETA,
):
    """Enumerate every monopoly and duopoly price on the menu, then trace EXP3."""
    validate_theta(theta)
    validate_theta(theta_mode, label="Mode price sensitivity")
    if not all(np.isfinite(x) and x >= 0 for x in (arrivals, marginal_cost_ratio)):
        raise ValueError("Arrivals and the marginal cost ratio must be finite and nonnegative.")
    if not np.isfinite(base_fare) or base_fare <= 0 or episodes < 1 or steps < 1:
        raise ValueError("Base fare, episodes, and steps must be positive.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, firms in (("monopoly", 1), ("duopoly", 2)):
        market = OneZoneMarket(firms, arrivals, base_fare, marginal_cost_ratio, theta, seed, theta_mode=theta_mode, steps=steps)
        payoffs = _payoffs(market)
        payoffs.to_csv(out_dir / f"{name}_payoffs.csv", index=False)
        agents = make_exp3_agents(market, policy, seed)
        env = PricingParallelEnv(market)
        trace = DecisionLog(out_dir / f"{name}_decisions.csv", market, (0,))
        for episode in range(episodes):
            run_exp3_episode(env, agents, steps, trace=trace, episode=episode)
        results[name] = payoffs
    return results
