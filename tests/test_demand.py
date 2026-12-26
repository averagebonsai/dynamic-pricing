import numpy as np
import polars as pl
import pytest

from dynamic_pricing.demand import DEFAULT_MODE_THETA, DEMAND_MODEL, latent_demand, ride_choice_probabilities


def test_normalized_log_sum_governs_mode_choice_and_individual_fares_govern_firm_choice():
    prices = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 1.5]])
    probabilities = ride_choice_probabilities(prices, theta=0.4)
    np.testing.assert_allclose(probabilities[:, 0], [1 / 18, 1 / 18, 1 / 18, 5 / 6])
    np.testing.assert_allclose(probabilities.sum(axis=0), [1.0, 1.0])
    effective_multiplier = -np.log(np.exp(-0.4 * prices[:, 1]).mean()) / 0.4
    np.testing.assert_allclose(probabilities[:-1, 1].sum(), ride_choice_probabilities(effective_multiplier)[0])
    assert probabilities[:-1, 1].sum() > ride_choice_probabilities(1.5)[0]
    np.testing.assert_allclose(
        probabilities[1, 1] / probabilities[0, 1], np.exp(-0.4),
    )
    assert probabilities[0, 1] > probabilities[2, 1] > probabilities[1, 1]
    assert probabilities[-1, 1] > probabilities[-1, 0]


def test_monopoly_shares_demand_with_subway():
    np.testing.assert_allclose(ride_choice_probabilities(1.0), [1 / 6, 5 / 6])
    np.testing.assert_allclose(ride_choice_probabilities([1.5], theta_mode=0), [1 / 6, 5 / 6])


def test_mode_sensitivity_leaves_conditional_firm_shares_unchanged():
    prices = [1.0, 2.0]
    base = ride_choice_probabilities(prices)
    stronger_mode = ride_choice_probabilities(prices, theta_mode=1.0)
    stronger_firm = ride_choice_probabilities(prices, theta=6.0)
    assert stronger_mode[-1] > base[-1]
    np.testing.assert_allclose(stronger_mode[0] / stronger_mode[1], base[0] / base[1])
    assert stronger_firm[0] / stronger_firm[1] > base[0] / base[1]
    assert stronger_firm[-1] < base[-1]


def test_zero_firm_sensitivity_uses_mean_fare_and_equal_firm_shares():
    taxi, subway = ride_choice_probabilities(1.5, theta=0)
    np.testing.assert_allclose(ride_choice_probabilities([1.0, 2.0], theta=0), [taxi / 2, taxi / 2, subway])


@pytest.mark.parametrize("firms", [2, 4])
def test_duplicate_price_leaves_outside_share_unchanged(firms):
    taxi, subway = ride_choice_probabilities(1.8)
    probabilities = ride_choice_probabilities(np.full(firms, 1.8))
    np.testing.assert_allclose(probabilities, [taxi / firms] * firms + [subway])


def test_uniform_price_increase_raises_subway_share():
    prices = np.array([1.2, 1.5])
    before = ride_choice_probabilities(prices)
    after = ride_choice_probabilities(prices + 0.3)
    assert after[-1] > before[-1]
    np.testing.assert_allclose(after[:-1] / after[:-1].sum(), before[:-1] / before[:-1].sum())


def test_historical_uses_two_equal_taxi_options_and_inverts_observed_demand(tmp_path):
    trips = tmp_path / "trips.parquet"
    graph = tmp_path / "graph.csv"
    historical = tmp_path / "historical.csv"
    pl.DataFrame({
        "PULocationID": [1, 1], "DOLocationID": [2, 2],
        "day_of_week": [0, 0], "request_hour": [1, 1],
        "trip_miles": [2.0, 2.0], "base_fare": [12.0, 18.0],
    }).write_parquet(trips)
    pl.DataFrame({
        "PULocationID": [1], "DOLocationID": [2],
        "baseline_distance": [2.0], "baseline_fare": [12.0],
    }).write_csv(graph)
    pl.DataFrame({
        "PULocationID": [1, 1], "day_of_week": [0, 0],
        "request_hour": [1, 2], "historical_poisson": [100.0, 0.0],
    }).write_csv(historical)

    latent_demand(trips, graph, historical, 0.0, tmp_path)

    estimated = pl.read_csv(tmp_path / "latent_mle_params.csv")
    probability = (1 / 6 + 1 / (1 + 5 * np.exp(DEFAULT_MODE_THETA * 0.5))) / 2
    assert estimated["avg_historical_acceptance"].to_list() == pytest.approx([probability, None])
    assert estimated["latent_poisson"].to_list() == pytest.approx([100 / probability, 0.0])
    assert estimated["theta_taxi"].to_list() == [4.0, 4.0]
    assert estimated["theta_mode"].to_list() == [DEFAULT_MODE_THETA] * 2
    assert estimated["demand_model"].to_list() == [DEMAND_MODEL, DEMAND_MODEL]
