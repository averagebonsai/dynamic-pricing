"""Hourly market transitions and fleet state."""

from collections.abc import Sequence
from operator import index

import numpy as np
import polars as pl
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .algorithms import SURGE_MULTIPLIERS
from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA, ride_choice_probabilities
from .destination import DestinationNNPredictor

DEFAULT_NUM_PLATFORMS = 2
DEFAULT_MARGINAL_COST_RATIO = 0.5
_PREDICTION_CACHE = {}


def resolve_fleets(fleet_size: int | Sequence[int] | np.ndarray, num_platforms: int | None = None) -> list[int]:
    """Split a total across platforms, or use explicit positive per-platform counts."""
    if num_platforms is not None:
        num_platforms = index(num_platforms)
        if num_platforms < 2:
            raise ValueError("Competition requires at least two platforms.")
    if isinstance(fleet_size, (Sequence, np.ndarray)) and not isinstance(fleet_size, (str, bytes)):
        fleets = [int(size) for size in fleet_size]
        if len(fleets) != 1:
            if len(fleets) < 2 or min(fleets) <= 0:
                raise ValueError("Supply positive fleet sizes for at least two platforms.")
            if num_platforms is not None and len(fleets) != num_platforms:
                raise ValueError("Supply one fleet size per platform.")
            return fleets
        fleet_size = fleets[0]

    count = num_platforms if num_platforms is not None else DEFAULT_NUM_PLATFORMS
    per_platform, remainder = divmod(int(fleet_size), count)
    if per_platform < 1:
        raise ValueError("The total fleet must provide at least one taxi per platform.")
    return [per_platform + (firm < remainder) for firm in range(count)]


def _destination_cdf(market, day, hour):
    # Get batch predictions for destinations (cached across steps/episodes/environments)
    cache_key = (id(market.predictor), day, hour)
    if cache_key not in market.prediction_cache:
        pus = list(market.idx_to_pu.values())
        input_data = np.empty((len(pus), 3))
        input_data[:, 0] = pus
        input_data[:, 1] = day
        input_data[:, 2] = hour
        encoded_inputs = market.predictor.encoder.transform(input_data)
        batch_probs = market.predictor.model.predict_proba(encoded_inputs)

        sim_probs_batch = np.zeros((len(pus), market.n_arms))
        for do_idx in range(len(market.predictor.unique_do)):
            target_pu_idx = market.do_idx_to_pu_idx[do_idx]
            sim_probs_batch[:, target_pu_idx] += batch_probs[:, do_idx]

        row_sums = sim_probs_batch.sum(axis=1, keepdims=True)
        sim_probs_batch = np.where(row_sums > 0, sim_probs_batch / row_sums, 1.0 / market.n_arms)
        market.prediction_cache[cache_key] = sim_probs_batch
    else:
        sim_probs_batch = market.prediction_cache[cache_key]

    return np.cumsum(sim_probs_batch, axis=1)



def _trip_destinations(matched, zones, cumulative, rng):
    # Search each origin's CDF using the same uniform draws in trip order.
    counts = matched[zones]
    origins = np.repeat(zones, counts)
    draws = rng.random(len(origins))
    destinations = np.empty(len(origins), dtype=int)
    end = 0
    for zone, count in zip(zones, counts):
        start, end = end, end + count
        destinations[start:end] = np.searchsorted(cumulative[zone], draws[start:end], side="left")
    return origins, np.minimum(destinations, cumulative.shape[1] - 1)


def _route_fares(market):
    fares = np.empty((market.n_arms, market.n_arms))
    fallback = market.default_distance * market.price_per_mile + market.intercept
    for i, origin in market.idx_to_pu.items():
        for j, destination in market.idx_to_pu.items():
            route = market.graph_dict.get(origin, {}).get(destination, {})
            fares[i, j] = route.get("fare", fallback)
    return fares


class PricingParallelEnv(ParallelEnv):
    """PettingZoo interface for simultaneous firm-level pricing."""

    metadata = {"name": "ride_hailing_pricing_v0", "render_modes": []}
    render_mode = None

    def __init__(self, market):
        self.market = market
        self.possible_agents = [f"firm_{i}" for i in range(market.num_platforms)]
        self.agents = []
        self.action_spaces = {
            agent: spaces.Box(SURGE_MULTIPLIERS[0], SURGE_MULTIPLIERS[-1], (market.n_arms,), dtype=np.float64)
            for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: spaces.MultiDiscrete(np.full(market.n_arms, market.n_states))
            for agent in self.possible_agents
        }

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def reset(self, seed=None, options=None):
        states = np.atleast_2d(self.market.reset(seed=seed))
        self.agents = self.possible_agents.copy()
        return dict(zip(self.agents, states)), {agent: {} for agent in self.agents}

    def step(self, actions):
        if actions.keys() != set(self.agents):
            raise ValueError("Supply one action for every active firm.")
        if not self.agents:
            return {}, {}, {}, {}, {}

        prices = np.stack([actions[agent] for agent in self.agents])
        if prices.shape != (len(self.agents), self.market.n_arms) or not np.all(
            (prices >= SURGE_MULTIPLIERS[0]) & (prices <= SURGE_MULTIPLIERS[-1])
        ):
            raise ValueError("Each firm must supply one price multiplier per zone within the action space.")

        states, zone_profit, horizon_reached, market_info = self.market.step_prices(prices)
        agents = self.agents
        observations = dict(zip(agents, states))
        rewards = dict(zip(agents, zone_profit.sum(axis=1).tolist()))
        terminations = dict.fromkeys(agents, False)
        truncations = dict.fromkeys(agents, horizon_reached)
        infos = {
            agent: {**{key: values[i] for key, values in market_info.items()}, "zone_profit": zone_profit[i]}
            for i, agent in enumerate(agents)
        }
        if horizon_reached:
            self.agents = []
        return observations, rewards, terminations, truncations, infos


class MonopolyTaxiEnv:
    """Ride-hailing market with one platform and one pooled fleet."""

    num_platforms = 1

    def __init__(
        self,
        latent_df: pl.DataFrame, #latent taxi demand
        graph_dict: dict, #graph with baseline distances, times
        predictor: DestinationNNPredictor, #probabilities from origin --> destination
        do_to_pu: dict, #drop-off to pick-up mapping
        fleet_size: int | Sequence[int] | np.ndarray = 5000,
        n_states: int = 10, #number of bins --> how many "states of taxis" are there.
        bin_size: int = 10, #how many in each bin --> the idea is that the status of each zone is not an integer num of taxis, but a range (e.g [0, 9])
        theta: float = DEFAULT_TAXI_THETA,
        steps_per_episode: int = 120,
        start_day: int = 0,
        start_hour: int = 0,
        default_distance: float = 5.0,
        price_per_mile: float = 3.0,
        intercept: float = 8.0,
        active_multiplier: float = 1.5,
        *,
        marginal_cost_ratio: float = DEFAULT_MARGINAL_COST_RATIO,
        theta_mode: float = DEFAULT_MODE_THETA,
    ):
        self.latent_df = latent_df
        self.graph_dict = graph_dict
        self.predictor = predictor
        self.do_to_pu = do_to_pu

        if isinstance(fleet_size, (Sequence, np.ndarray)) and not isinstance(fleet_size, (str, bytes)):
            fleets = [int(size) for size in fleet_size]
            if not fleets or min(fleets) <= 0:
                raise ValueError("Supply positive fleet sizes.")
            self.fleet_size = sum(fleets)
        else:
            self.fleet_size = int(fleet_size)
            if self.fleet_size <= 0:
                raise ValueError("The total fleet size must be positive.")
        self.n_states = n_states
        self.bin_size = bin_size
        self.theta = theta
        self.theta_mode = theta_mode
        self.rng = np.random.RandomState()
        self.steps_per_episode = steps_per_episode
        self.start_day = start_day
        self.start_hour = start_hour
        self.default_distance = default_distance
        self.price_per_mile = price_per_mile
        self.intercept = intercept
        if not np.isfinite(marginal_cost_ratio) or marginal_cost_ratio < 0:
            raise ValueError("Marginal cost as a share of baseline fare must be finite and nonnegative.")
        self.marginal_cost_ratio = marginal_cost_ratio
        self.active_multiplier = active_multiplier

        self.n_arms = len(self.predictor.unique_pu) #number of zones = 262
        self.pu_to_idx = {pu: idx for idx, pu in enumerate(self.predictor.unique_pu)}
        self.idx_to_pu = {idx: pu for idx, pu in enumerate(self.predictor.unique_pu)}

        # Build demand lookup dictionary: (pu_id, day, hour) -> latent_poisson
        self.demand_lookup = {}
        for row in latent_df.iter_rows(named=True):
            pu = row["PULocationID"]
            day = row["day_of_week"]
            hour = row["request_hour"]
            val = row["latent_poisson"]
            if val is None or np.isnan(val):
                val = row["historical_poisson"]
                if val is None or np.isnan(val):
                    val = 0.0
            self.demand_lookup[(pu, day, hour)] = val

        self.taxis = np.zeros(self.n_arms, dtype=int) #initialise: array of 262 zeros.
        self.current_step = 0
        self.prediction_cache = _PREDICTION_CACHE

        # --- Precomputations for Vectorization ---
        # Precompute the demand matrix of shape (n_arms, 7, 24)
        self.demand_matrix = np.zeros((self.n_arms, 7, 24), dtype=float)
        for i in range(self.n_arms):
            pu_id = self.idx_to_pu[i]
            for day_idx in range(7):
                for hr_idx in range(24):
                    self.demand_matrix[i, day_idx, hr_idx] = self.demand_lookup.get((pu_id, day_idx, hr_idx), 0.0)

        # Precompute the static mapping from destination index (do_idx) to pickup index (pu_idx)
        self.do_idx_to_pu_idx = np.empty(len(self.predictor.unique_do), dtype=int)
        for do_idx, do_val in self.predictor.idx_to_do.items():
            target_pu = self.do_to_pu.get(do_val)
            if target_pu in self.pu_to_idx:
                self.do_idx_to_pu_idx[do_idx] = self.pu_to_idx[target_pu]
            else:
                self.do_idx_to_pu_idx[do_idx] = 0

        self.fare_matrix = _route_fares(self)

    def reset(self, *, seed=None) -> np.ndarray:
        if seed is not None:
            self.rng.seed(seed)
        self.current_step = 0

        # Distribute taxis uniformly across all zones
        probs = np.ones(self.n_arms) / self.n_arms

        # Draw initial taxi counts
        self.taxis = self.rng.multinomial(self.fleet_size, probs) #distributes
        return self._get_states()

    def _get_states(self) -> np.ndarray:
        # Discretize taxi counts -- reduce number of states / strategies / arms, makes problem simpler to solve (small state space)
        states = np.minimum(self.taxis // self.bin_size, self.n_states - 1) #self.n_states - 1 --> duplicate the integer across len(self.taxis).
        return states.astype(int) #an array of len(self.taxis), representing their discretised states.

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        """Advance one hour using one discrete price index per zone."""
        return self._step_multipliers(np.asarray(SURGE_MULTIPLIERS)[actions])

    def step_prices(self, prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        """Advance one hour using the same firm-by-zone interface as competition."""
        prices = np.asarray(prices)
        expected = (self.num_platforms, self.n_arms)
        if prices.shape != expected:
            raise ValueError(f"Expected price multipliers with shape {expected}.")
        states, rewards, done, info = self._step_multipliers(prices[0])
        return states[None, :], rewards[None, :], done, {key: value[None, :] for key, value in info.items()}

    def _step_multipliers(self, multipliers: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        # Compute current time
        total_hours = self.start_hour + self.current_step
        hour = total_hours % 24
        day = (self.start_day + total_hours // 24) % 7

        # Compute next time for reallocation demand lookup
        next_total_hours = total_hours + 1
        next_hour = next_total_hours % 24
        next_day = (self.start_day + next_total_hours // 24) % 7

        # Vectorized next-step demand
        next_demands = self.demand_matrix[:, next_day, next_hour]
        sum_next_demands = next_demands.sum()
        if sum_next_demands > 0:
            relo_probs = next_demands / sum_next_demands
        else:
            relo_probs = np.ones(self.n_arms) / self.n_arms

        sim_probs_cdf = _destination_cdf(self, day, hour)

        baseline_fare_total = np.zeros(self.n_arms)
        next_taxis = np.zeros(self.n_arms, dtype=int)

        # Sample Poisson demands for all zones in one vectorized call
        lambda_latents = self.demand_matrix[:, day, hour]
        taxi_probability = ride_choice_probabilities(multipliers[None, :], self.theta, theta_mode=self.theta_mode)[0]
        # Poisson thinning directly samples arrivals who choose the taxi.
        demands = self.rng.poisson(lambda_latents * taxi_probability)

        matched = np.minimum(demands, self.taxis)
        unmatched = self.taxis - matched
        unmatched_count = unmatched.sum()

        zones_with_trips = np.where(matched > 0)[0]
        if len(zones_with_trips) > 0:
            origins, destinations = _trip_destinations(matched, zones_with_trips, sim_probs_cdf, self.rng)

            next_taxis += np.bincount(destinations, minlength=self.n_arms)
            baseline_fare_total = np.bincount(
                origins, weights=self.fare_matrix[origins, destinations], minlength=self.n_arms,
            )

        revenue = baseline_fare_total * multipliers

        # Reallocate unmatched (idle) taxis based on next period's normalized latent demand
        if unmatched_count > 0:
            relo_destinations = self.rng.choice(self.n_arms, size=unmatched_count, p=relo_probs)
            next_taxis += np.bincount(relo_destinations, minlength=self.n_arms)

        self.taxis = next_taxis
        self.current_step += 1
        done = self.current_step >= self.steps_per_episode
        operating_cost = baseline_fare_total * self.marginal_cost_ratio
        info = {"gross_revenue": revenue, "operating_cost": operating_cost, "baseline_fare_total": baseline_fare_total,
                "taxi_requests": demands, "rides_served": matched}
        return self._get_states(), revenue - operating_cost, done, info


class OligopolyTaxiEnv:
    """
    Ride-hailing competition among two or more platforms.
    """
    def __init__(
        self,
        latent_df: pl.DataFrame,
        graph_dict: dict,
        predictor: DestinationNNPredictor,
        do_to_pu: dict,
        fleet_size: int | Sequence[int] | np.ndarray = 5000,
        n_states: int = 10,
        bin_size: int = 10,
        theta: float = DEFAULT_TAXI_THETA,
        steps_per_episode: int = 120,
        start_day: int = 0,
        start_hour: int = 0,
        default_distance: float = 5.0,
        price_per_mile: float = 3.0,
        intercept: float = 8.0,
        *,
        num_platforms: int | None = None,
        marginal_cost_ratio: float = DEFAULT_MARGINAL_COST_RATIO,
        theta_mode: float = DEFAULT_MODE_THETA,
    ):
        self.latent_df = latent_df
        self.graph_dict = graph_dict
        self.predictor = predictor
        self.do_to_pu = do_to_pu

        self.fleet_size = resolve_fleets(fleet_size, num_platforms)
        self.num_platforms = len(self.fleet_size)
        self.n_states = n_states
        self.bin_size = bin_size
        self.theta = theta
        self.theta_mode = theta_mode
        self.rng = np.random.RandomState()
        self.steps_per_episode = steps_per_episode
        self.start_day = start_day
        self.start_hour = start_hour
        self.default_distance = default_distance
        self.price_per_mile = price_per_mile
        self.intercept = intercept
        if not np.isfinite(marginal_cost_ratio) or marginal_cost_ratio < 0:
            raise ValueError("Marginal cost as a share of baseline fare must be finite and nonnegative.")
        self.marginal_cost_ratio = marginal_cost_ratio

        self.n_arms = len(self.predictor.unique_pu)
        self.pu_to_idx = {pu: idx for idx, pu in enumerate(self.predictor.unique_pu)}
        self.idx_to_pu = {idx: pu for idx, pu in enumerate(self.predictor.unique_pu)}

        # Build demand lookup dictionary: (pu_id, day, hour) -> latent_poisson
        self.demand_lookup = {}
        for row in latent_df.iter_rows(named=True):
            pu = row["PULocationID"]
            day = row["day_of_week"]
            hour = row["request_hour"]
            val = row["latent_poisson"]
            if val is None or np.isnan(val):
                val = row["historical_poisson"]
                if val is None or np.isnan(val):
                    val = 0.0
            self.demand_lookup[(pu, day, hour)] = val

        self.taxis = np.zeros((self.num_platforms, self.n_arms), dtype=int)
        self.current_step = 0
        self.prediction_cache = _PREDICTION_CACHE

        # --- Precomputations for Vectorization ---
        # Precompute the demand matrix of shape (n_arms, 7, 24)
        self.demand_matrix = np.zeros((self.n_arms, 7, 24), dtype=float)
        for i in range(self.n_arms):
            pu_id = self.idx_to_pu[i]
            for day_idx in range(7):
                for hr_idx in range(24):
                    self.demand_matrix[i, day_idx, hr_idx] = self.demand_lookup.get((pu_id, day_idx, hr_idx), 0.0)

        # Precompute the static mapping from destination index (do_idx) to pickup index (pu_idx)
        self.do_idx_to_pu_idx = np.empty(len(self.predictor.unique_do), dtype=int)
        for do_idx, do_val in self.predictor.idx_to_do.items():
            target_pu = self.do_to_pu.get(do_val)
            if target_pu in self.pu_to_idx:
                self.do_idx_to_pu_idx[do_idx] = self.pu_to_idx[target_pu]
            else:
                self.do_idx_to_pu_idx[do_idx] = 0

        self.fare_matrix = _route_fares(self)

    def reset(self, *, seed=None) -> np.ndarray:
        if seed is not None:
            self.rng.seed(seed)
        self.current_step = 0

        # Distribute taxis uniformly across all zones
        probs = np.ones(self.n_arms) / self.n_arms

        for k in range(self.num_platforms):
            self.taxis[k] = self.rng.multinomial(self.fleet_size[k], probs)

        return self._get_states()

    def _get_states(self) -> np.ndarray:
        # Discretize taxi counts for each platform in each zone
        states = np.minimum(self.taxis // self.bin_size, self.n_states - 1)
        return states.astype(int) #number of taxis for each company in each zone

    def step_prices(self, agent_multipliers: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        agent_multipliers = np.asarray(agent_multipliers)
        if agent_multipliers.shape != self.taxis.shape:
            raise ValueError(f"Expected price multipliers with shape {self.taxis.shape}.")
        total_hours = self.start_hour + self.current_step
        hour = total_hours % 24
        day = (self.start_day + total_hours // 24) % 7

        # Compute next time for reallocation demand lookup
        next_total_hours = total_hours + 1
        next_hour = next_total_hours % 24
        next_day = (self.start_day + next_total_hours // 24) % 7

        # Compute normalized next-step latent demand distribution for reallocation
        next_demands = self.demand_matrix[:, next_day, next_hour]
        sum_next_demands = next_demands.sum()
        if sum_next_demands > 0:
            relo_probs = next_demands / sum_next_demands
        else:
            relo_probs = np.ones(self.n_arms) / self.n_arms

        sim_probs_cdf = _destination_cdf(self, day, hour)

        baseline_fare_total = np.zeros((self.num_platforms, self.n_arms))
        next_taxis = np.zeros((self.num_platforms, self.n_arms), dtype=int)

        # Sample Poisson demands for all zones in one vectorized call
        lambda_latents = self.demand_matrix[:, day, hour]
        D_latents = self.rng.poisson(lambda_latents)

        # The final row represents subway trips and does not consume taxi supply.
        probs = ride_choice_probabilities(agent_multipliers, self.theta, theta_mode=self.theta_mode)
        active_zones = np.flatnonzero(D_latents > 0)
        demands = np.zeros_like(probs, dtype=int)
        for idx in active_zones:
            demands[:, idx] = self.rng.multinomial(D_latents[idx], probs[:, idx])

        # Vectorized matching
        matched = np.minimum(demands[:-1], self.taxis)
        unmatched = self.taxis - matched
        unmatched_counts = unmatched.sum(axis=1)

        # Vectorized destination choice and fare calculations per platform
        for k in range(self.num_platforms):
            matched_k = matched[k]
            zones_with_trips = np.where(matched_k > 0)[0]
            if len(zones_with_trips) > 0:
                origins, destinations = _trip_destinations(matched_k, zones_with_trips, sim_probs_cdf, self.rng)

                next_taxis[k] += np.bincount(destinations, minlength=self.n_arms)
                baseline_fare_total[k] = np.bincount(
                    origins, weights=self.fare_matrix[origins, destinations], minlength=self.n_arms,
                )

        revenue = baseline_fare_total * agent_multipliers

        # Reallocate unmatched (idle) taxis based on next period's normalized latent demand
        for k in range(self.num_platforms):
            if unmatched_counts[k] > 0:
                relo_destinations = self.rng.choice(self.n_arms, size=unmatched_counts[k], p=relo_probs)
                next_taxis[k] += np.bincount(relo_destinations, minlength=self.n_arms)

        self.taxis = next_taxis
        self.current_step += 1
        done = self.current_step >= self.steps_per_episode
        operating_cost = baseline_fare_total * self.marginal_cost_ratio
        info = {"gross_revenue": revenue, "operating_cost": operating_cost, "baseline_fare_total": baseline_fare_total,
                "taxi_requests": demands[:-1], "rides_served": matched}
        return self._get_states(), revenue - operating_cost, done, info

    step = step_prices
