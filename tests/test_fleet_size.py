from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from dynamic_pricing.market import MonopolyTaxiEnv, OligopolyTaxiEnv


@pytest.mark.parametrize(
    ("fleet", "count", "oligopoly_fleets"),
    [
        (80_000, None, [40_000, 40_000]),
        ([5000], None, [2500, 2500]),
        (5000, 4, [1250, 1250, 1250, 1250]),
        (5000, 3, [1667, 1667, 1666]),
        ((40_000, 40_000), None, [40_000, 40_000]),
        ([2900, 700, 700, 700], None, [2900, 700, 700, 700]),
        ((100, 200, 300, 400, 500), None, [100, 200, 300, 400, 500]),
    ],
)
def test_fleet_size(fleet, count, oligopoly_fleets):
    args = _one_zone_inputs()
    assert MonopolyTaxiEnv(**args, fleet_size=fleet).fleet_size == sum(oligopoly_fleets)
    env = OligopolyTaxiEnv(**args, fleet_size=fleet, num_platforms=count)
    assert env.fleet_size == oligopoly_fleets
    assert env.num_platforms == len(oligopoly_fleets)
    assert env.reset().shape == (env.num_platforms, 1)

    states, rewards, _, _ = env.step(np.ones_like(env.taxis, dtype=float))
    assert states.shape == rewards.shape == (env.num_platforms, 1)
    np.testing.assert_array_equal(env.taxis.sum(axis=1), oligopoly_fleets)


@pytest.mark.parametrize(
    ("fleet", "count", "message"),
    [
        ((2500, 2500), 4, "one fleet size per platform"),
        (5000, 1, "at least two platforms"),
        ((0, 2500), None, "positive fleet sizes"),
        (1, 2, "at least one taxi per platform"),
    ],
)
def test_invalid_competitive_fleets(fleet, count, message):
    with pytest.raises(ValueError, match=message):
        OligopolyTaxiEnv(**_one_zone_inputs(), fleet_size=fleet, num_platforms=count)


def _one_zone_inputs():
    return {
        "latent_df": pl.DataFrame({
            "PULocationID": [1], "day_of_week": [0], "request_hour": [0],
            "latent_poisson": [10.0], "historical_poisson": [10.0],
        }),
        "graph_dict": {},
        "predictor": SimpleNamespace(
            unique_pu=[1], unique_do=[1], idx_to_do={0: 1},
            encoder=SimpleNamespace(transform=lambda zones: zones),
            model=SimpleNamespace(predict_proba=lambda zones: np.ones((len(zones), 1))),
        ),
        "do_to_pu": {1: 1},
    }
