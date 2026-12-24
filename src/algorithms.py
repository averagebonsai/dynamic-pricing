"""Tabular reinforcement learning and adversarial bandits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SURGE_MULTIPLIERS = (0.5, 1.0, 1.5, 2.0, 2.5)


@dataclass(frozen=True)
class Exp3Policy:
    """Shared settings for each platform's zone-level EXP3 learner."""

    gamma: float = 0.1
    eta: float = 0.1
    reward_normalizer: float = 50_000.0

    def __post_init__(self):
        if not 0 <= self.gamma <= 1:
            raise ValueError("EXP3 gamma must be between zero and one.")
        if not np.isfinite(self.eta) or self.eta < 0:
            raise ValueError("EXP3 eta must be finite and nonnegative.")
        if not np.isfinite(self.reward_normalizer) or self.reward_normalizer <= 0:
            raise ValueError("The EXP3 reward normalizer must be finite and positive.")


DEFAULT_EXP3_POLICY = Exp3Policy()


def unpack_step(result: Tuple[Any, ...]) -> Tuple[Any, Any, bool, Dict[str, Any]]:
    """
    Normalize different environment step return formats.

    Supported formats:
    - (next_state, reward)
    - (next_state, reward, done, info)
    - (next_state, reward, terminated, truncated, info)
    """
    if len(result) == 2:
        next_state, reward = result
        return next_state, reward, False, {}

    if len(result) == 4:
        next_state, reward, done, info = result
        return next_state, reward, bool(done), dict(info or {})

    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        done = bool(terminated) or bool(truncated)
        return next_state, reward, done, dict(info or {})

    raise ValueError("Unsupported env.step(...) return format.")


def select_action(
    q_values: Sequence[float],
    eps: float = 0.1,
    policy: str = "epsilon_greedy",
    temperature: float = 1.0,
) -> int:
    """
    Select an action from Q-values.

    Parameters
    ----------
    q_values:
        Action values for the current state.
    eps:
        Exploration probability for epsilon-greedy.
    policy:
        One of: "epsilon_greedy", "softmax", "greedy", "random".
    temperature:
        Softmax temperature. Larger values produce more exploration.
    """
    q = np.asarray(q_values, dtype=float)
    n_actions = len(q)

    if n_actions == 0:
        raise ValueError("q_values must contain at least one action value.")

    if policy == "random":
        return int(np.random.randint(n_actions))

    if policy == "greedy":
        return int(np.argmax(q))

    if policy == "epsilon_greedy":
        if np.random.rand() < eps:
            return int(np.random.randint(n_actions))
        return int(np.argmax(q))

    if policy == "softmax":
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        z = q / temperature
        z = z - np.max(z)
        probs = np.exp(z) / np.exp(z).sum()
        return int(np.random.choice(n_actions, p=probs))

    raise ValueError(f"Unknown policy: {policy}")


def q_learning(
    env: Any,
    n_states: int,
    n_actions: int,
    episodes: int = 1000,
    steps_per_episode: int = 100,
    alpha: float = 0.05,
    discount: float = 0.95,
    eps: float = 0.1,
    policy: str = "epsilon_greedy",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tabular Q-learning for a single agent.

    Update rule:
    Q(s,a) <- Q(s,a) + alpha * [r + discount * max_a' Q(s',a') - Q(s,a)]
    """
    q_table = np.zeros((n_states, n_actions), dtype=float)
    episode_rewards: List[float] = []

    for _ in range(episodes):
        state = int(env.reset())
        total_reward = 0.0

        for _ in range(steps_per_episode):
            action = select_action(q_table[state], eps=eps, policy=policy)
            next_state, reward, done, _ = unpack_step(env.step(action))
            next_state = int(next_state)
            reward = float(reward)

            target = reward + discount * np.max(q_table[next_state])
            q_table[state, action] += alpha * (target - q_table[state, action])

            total_reward += reward
            state = next_state

            if done:
                break

        episode_rewards.append(total_reward)

    return q_table, np.asarray(episode_rewards)


def sarsa(
    env: Any,
    n_states: int,
    n_actions: int,
    episodes: int = 1000,
    steps_per_episode: int = 100,
    alpha: float = 0.05,
    discount: float = 0.95,
    eps: float = 0.1,
    policy: str = "epsilon_greedy",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tabular SARSA for a single agent.

    SARSA is on-policy: it updates using the next action actually selected by
    the behavior policy.
    """
    q_table = np.zeros((n_states, n_actions), dtype=float)
    episode_rewards: List[float] = []

    for _ in range(episodes):
        state = int(env.reset())
        action = select_action(q_table[state], eps=eps, policy=policy)
        total_reward = 0.0

        for _ in range(steps_per_episode):
            next_state, reward, done, _ = unpack_step(env.step(action))
            next_state = int(next_state)
            reward = float(reward)
            next_action = select_action(q_table[next_state], eps=eps, policy=policy)

            target = reward + discount * q_table[next_state, next_action]
            q_table[state, action] += alpha * (target - q_table[state, action])

            total_reward += reward
            state, action = next_state, next_action

            if done:
                break

        episode_rewards.append(total_reward)

    return q_table, np.asarray(episode_rewards)


def double_q_learning(
    env: Any,
    n_states: int,
    n_actions: int,
    episodes: int = 1000,
    steps_per_episode: int = 100,
    alpha: float = 0.05,
    discount: float = 0.95,
    eps: float = 0.1,
    policy: str = "epsilon_greedy",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Double Q-learning for a single agent.

    This reduces overestimation bias by maintaining two independent Q-tables.
    """
    q1 = np.zeros((n_states, n_actions), dtype=float)
    q2 = np.zeros((n_states, n_actions), dtype=float)
    episode_rewards: List[float] = []

    for _ in range(episodes):
        state = int(env.reset())
        total_reward = 0.0

        for _ in range(steps_per_episode):
            action = select_action(q1[state] + q2[state], eps=eps, policy=policy)
            next_state, reward, done, _ = unpack_step(env.step(action))
            next_state = int(next_state)
            reward = float(reward)

            if np.random.rand() < 0.5:
                best_next = int(np.argmax(q1[next_state]))
                target = reward + discount * q2[next_state, best_next]
                q1[state, action] += alpha * (target - q1[state, action])
            else:
                best_next = int(np.argmax(q2[next_state]))
                target = reward + discount * q1[next_state, best_next]
                q2[state, action] += alpha * (target - q2[state, action])

            total_reward += reward
            state = next_state

            if done:
                break

        episode_rewards.append(total_reward)

    return q1, q2, np.asarray(episode_rewards)


def independent_q_learning(
    env: Any,
    n_agents: int,
    n_states: int,
    n_actions: int,
    episodes: int = 1000,
    steps_per_episode: int = 100,
    alpha: float = 0.05,
    discount: float = 0.95,
    eps: float = 0.1,
    policy: str = "epsilon_greedy",
    reward_transformer: Optional[Callable[[Any, float, int], float]] = None,
    callback: Optional[Callable[[int, np.ndarray, float, np.ndarray], None]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Independent Q-learning for multi-agent reinforcement learning.

    Each agent has its own Q-table and treats the other agents as part of the
    environment. This is a simple baseline for oligopoly experiments.
    """
    q_tables = np.zeros((n_agents, n_states, n_actions), dtype=float)
    episode_rewards: List[float] = []

    for ep in range(episodes):
        states = env.reset()
        if np.isscalar(states) or (isinstance(states, np.ndarray) and states.ndim == 0):
            states = np.full(n_agents, int(states), dtype=int)
        else:
            states = np.asarray(states, dtype=int)

        total_reward = 0.0
        actions_in_episode = []

        for step in range(steps_per_episode):
            actions = np.asarray([
                select_action(q_tables[i, states[i]], eps=eps, policy=policy)
                for i in range(n_agents)
            ], dtype=int)

            actions_in_episode.append(actions.copy())

            next_states, rewards, done, _ = unpack_step(env.step(actions))

            if np.isscalar(next_states) or (isinstance(next_states, np.ndarray) and next_states.ndim == 0):
                next_states = np.full(n_agents, int(next_states), dtype=int)
            else:
                next_states = np.asarray(next_states, dtype=int)

            rewards = np.asarray(rewards, dtype=float)

            if reward_transformer is not None:
                scaled_rewards = np.asarray([
                    reward_transformer(env, reward, arm) for arm, reward in enumerate(rewards)
                ])
            elif hasattr(env, "taxis"):
                available = np.asarray(env.taxis)
                average_fares = np.divide(
                    rewards, available, out=np.zeros_like(rewards), where=available > 0,
                )
                scaled_rewards = np.clip(average_fares / 100.0, 0.0, 1.0)
            else:
                scaled_rewards = rewards

            arms = np.arange(n_agents)
            targets = scaled_rewards + discount * q_tables[arms, next_states].max(axis=1)
            selected = (arms, states, actions)
            q_tables[selected] += alpha * (targets - q_tables[selected])

            total_reward += float(np.sum(rewards))
            states = next_states

            if done:
                break

        episode_rewards.append(total_reward)

        if callback is not None:
            callback(ep, q_tables, total_reward, np.asarray(actions_in_episode))

    return q_tables, np.asarray(episode_rewards)


class Exp3Agent:
    """
    Independent EXP3 Bandit Agent running on each pickup zone to choose surge prices.
    """
    def __init__(self, n_arms: int, n_actions: int = 4, gamma: float = 0.1, eta: float = 0.1):
        self.n_arms = n_arms
        self.n_actions = n_actions
        self.gamma = gamma
        self.eta = eta

        # Log weights initialization
        self.log_weights = np.zeros((n_arms, n_actions), dtype=float)
        self.probs = np.ones((n_arms, n_actions), dtype=float) / n_actions
        self._update_probs()

    def _update_probs(self):
        weights = np.exp(self.log_weights - self.log_weights.max(axis=1, keepdims=True))
        totals = weights.sum(axis=1, keepdims=True)
        softmax = np.divide(
            weights, totals, out=np.full_like(weights, 1 / self.n_actions), where=totals > 0,
        )
        self.probs = (1.0 - self.gamma) * softmax + self.gamma / self.n_actions

    def select_actions(self) -> np.ndarray:
        return _sample_actions(self.probs, np.random)

    def update(self, actions: np.ndarray, rewards: np.ndarray):
        arms = np.arange(self.n_arms)
        self.log_weights[arms, actions] += self.eta * (rewards / self.probs[arms, actions])
        self._update_probs()


def _sample_actions(probabilities, rng):
    # Same inverse-CDF draw as calling choice once per zone, in the same RNG order.
    cumulative = probabilities.cumsum(axis=1)
    cumulative /= cumulative[:, -1:]
    return (rng.random(len(probabilities))[:, None] >= cumulative).sum(axis=1)


class ZoneExp3Adapter:
    """Stable zone-level EXP3 agent using log weights."""

    def __init__(self, n_arms: int, multipliers: np.ndarray, gamma: float, eta: float, reward_normalizer: float, rng: np.random.Generator):
        self.n_arms = int(n_arms)
        self.multipliers = np.asarray(multipliers)
        self.n_actions = len(self.multipliers)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.reward_normalizer = float(reward_normalizer)
        self.rng = rng
        self.log_weights = np.zeros((self.n_arms, self.n_actions), dtype=float)
        self.max_abs_log_weight = 50.0
        self.max_importance_weighted_reward = 50.0

    def probabilities(self) -> np.ndarray:
        z = self.log_weights - self.log_weights.max(axis=1, keepdims=True)
        exp_z = np.exp(np.clip(z, -self.max_abs_log_weight, 0.0))
        base = exp_z / np.maximum(exp_z.sum(axis=1, keepdims=True), 1e-12)
        probs = (1.0 - self.gamma) * base + self.gamma / self.n_actions
        probs = np.nan_to_num(probs, nan=1.0 / self.n_actions, posinf=1.0 / self.n_actions, neginf=1.0 / self.n_actions)
        probs = np.maximum(probs, 1e-12)
        return probs / probs.sum(axis=1, keepdims=True)

    def select_actions(self) -> np.ndarray:
        probs = self.probabilities()
        return _sample_actions(probs / probs.sum(axis=1, keepdims=True), self.rng)

    def update(self, actions: np.ndarray, rewards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        actions = np.asarray(actions, dtype=int)
        rewards = np.asarray(rewards, dtype=float)
        rewards = np.nan_to_num(rewards, nan=0.0, posinf=self.reward_normalizer, neginf=0.0)
        probs = self.probabilities()
        scaled = np.clip(rewards / max(self.reward_normalizer, 1e-9), 0.0, 1.0)
        arms = np.arange(self.n_arms)
        selected = np.maximum(probs[arms, actions], 1e-12)
        estimates = np.clip(scaled / selected, 0.0, self.max_importance_weighted_reward)
        increments = self.eta * estimates
        self.log_weights[arms, actions] += increments
        self.log_weights -= self.log_weights.max(axis=1, keepdims=True)
        self.log_weights = np.clip(self.log_weights, -self.max_abs_log_weight, 0.0)
        return scaled, increments

    def expected_multipliers(self) -> np.ndarray:
        return self.probabilities() @ self.multipliers
