"""Episode loops that connect EXP3 learners to a market."""

import numpy as np

from .algorithms import SURGE_MULTIPLIERS, ZoneExp3Adapter


def make_exp3_agents(market, policy, seed):
    return [
        ZoneExp3Adapter(
            market.n_arms, SURGE_MULTIPLIERS, policy.gamma, policy.eta, policy.reward_normalizer,
            np.random.default_rng(seed + 10_000 + firm),
        )
        for firm in range(market.num_platforms)
    ]


def run_exp3_episode(market, agents, steps, *, fixed_prices=None, learners=None):
    """Run an episode with price draws and updates for the active learners."""
    if steps < 1:
        raise ValueError("An episode needs at least one step.")
    market.reset()
    if learners is None:
        learners = range(len(agents))
    revenue = np.zeros(len(agents))
    multiplier_sum = np.zeros(len(agents))
    for step in range(steps):
        actions = {firm: agents[firm].select_actions() for firm in learners}
        if fixed_prices is None:
            prices = np.empty((len(agents), market.n_arms))
        else:
            prices = fixed_prices.copy()
        for firm, action in actions.items():
            prices[firm] = agents[firm].multipliers[action]
        _, rewards, done, _ = market.step_prices(prices)
        for firm, action in actions.items():
            agents[firm].update(action, rewards[firm])
        revenue += rewards.sum(axis=1)
        multiplier_sum += prices.mean(axis=1)
        if done:
            break
    return revenue, multiplier_sum / (step + 1)
