"""Historical and latent demand estimation."""

import numpy as np
import polars as pl

DEFAULT_TAXI_THETA = 4.0
DEFAULT_MODE_THETA = 0.6
BASELINE_SUBWAY_TO_TAXI_RATIO = 5.0
DEMAND_MODEL = "logsum_fare_logit"
HISTORICAL_TAXI_OPTIONS = 2


def validate_theta(theta, *, label="Taxi price sensitivity"):
    if not np.isfinite(theta) or theta < 0:
        raise ValueError(f"{label} must be finite and nonnegative.")


def ride_choice_probabilities(taxi_multipliers, theta=DEFAULT_TAXI_THETA, *, theta_mode=DEFAULT_MODE_THETA):
    """Use normalized log-sum attractiveness for mode choice."""
    validate_theta(theta)
    validate_theta(theta_mode, label="Mode price sensitivity")
    multipliers = np.atleast_1d(np.asarray(taxi_multipliers, dtype=float))
    if multipliers.shape[0] == 0:
        raise ValueError("At least one taxi option is required.")

    lowest_multiplier = multipliers.min(axis=0)
    relative_utilities = -theta * (multipliers - lowest_multiplier)
    if theta == 0:
        effective_multiplier = multipliers.mean(axis=0)
    else:
        # Shift by the cheapest fare, and retain precision when the utilities are close.
        log_mean_weight = np.log1p(np.expm1(relative_utilities).mean(axis=0))
        effective_multiplier = lowest_multiplier - log_mean_weight / theta

    # Normalize utility at the fixed subway fare to zero.
    taxi_utility = -np.log(BASELINE_SUBWAY_TO_TAXI_RATIO) - theta_mode * (effective_multiplier - 1.0)
    taxi_probability = np.exp(-np.logaddexp(0.0, -taxi_utility))
    subway_probability = np.exp(-np.logaddexp(0.0, taxi_utility))

    # Conditional on taking a taxi, a firm's relative price determines its share.
    weights = np.exp(relative_utilities)
    firm_probabilities = taxi_probability * (weights / weights.sum(axis=0))
    return np.concatenate((firm_probabilities, subway_probability[None, ...]), axis=0)


def taxi_demand_historical(input, data_path):
    lf = pl.scan_parquet(input)

    unique_dates = lf.select(["request_date", "day_of_week"]).unique()
    unique_zones = lf.select(pl.col("PULocationID").unique())

    grid_without_hours = unique_dates.join(unique_zones, how = 'cross')
    grid = grid_without_hours.with_columns(
        [pl.lit(list(range(24))).alias("request_hour")] #to account for rows with 0 rides.
        ).explode("request_hour") #note: request_hour is here. if it were above, it won't have rows for quiet zones with no rides

    historical_counts = (
        lf.group_by(["request_date", "day_of_week", "request_hour", "PULocationID"])
        .len(name = "num_trips") #number of rides in each date, request_hour, start location. day_of_week shouldn't have any impact
    )

    full_grid = (
        grid.join(
            historical_counts,
            on = ["request_date", "day_of_week", "request_hour", "PULocationID"],
            how = 'left'
            )
            .with_columns(pl.col("num_trips").fill_null(0))
        ) #grid of counts for each unique time-place, including those with 0 rides

    mle_params = (
        full_grid.group_by(["PULocationID", "day_of_week", "request_hour"])
        .agg(pl.col("num_trips").mean().alias("historical_poisson")) #note: E(X) = lambda for Poisson Distribution.
        .sort(["PULocationID", "day_of_week", "request_hour"])
        )

    df = mle_params.collect()
    df.write_csv(data_path / "historical_mle_params.csv")
    print("Successfully written MLE parameters.") #note: this is historical demand, not latent demand (accounting for those who choose not to ride)


def latent_demand(
    input_parquet, graph_csv, historical_csv, intercept, output_path, theta=DEFAULT_TAXI_THETA, *,
    theta_mode=DEFAULT_MODE_THETA,
):
    """Estimate latent arrivals with two equal-price historical taxi options."""
    validate_theta(theta)
    validate_theta(theta_mode, label="Mode price sensitivity")
    od_keys = ["PULocationID", "DOLocationID"]
    time_keys = ["PULocationID", "day_of_week", "request_hour"]
    graph = pl.scan_csv(graph_csv).select(*od_keys, "baseline_distance", "baseline_fare")
    historical = pl.read_csv(historical_csv)

    adjusted_fare = (
        (pl.col("base_fare") - intercept) / pl.col("trip_miles") * pl.col("baseline_distance") + intercept
    )
    implied_surge = adjusted_fare / pl.col("baseline_fare")
    valid_surge = (pl.col("baseline_fare") > 0) & (pl.col("trip_miles") > 0) & implied_surge.is_finite()
    recorded_price = pl.when(valid_surge).then(implied_surge.clip(lower_bound=1.0)).otherwise(1.0)

    def any_taxi(prices):
        alternatives = np.broadcast_to(prices.to_numpy(), (HISTORICAL_TAXI_OPTIONS, len(prices)))
        probabilities = ride_choice_probabilities(alternatives, theta=theta, theta_mode=theta_mode)
        return pl.Series(probabilities[:-1].sum(axis=0))

    acceptance = (
        pl.scan_parquet(input_parquet)
        .join(graph, on=od_keys, how="left")
        .with_columns(recorded_price.map_batches(any_taxi, return_dtype=pl.Float64, is_elementwise=True).alias("p_accept"))
        .group_by(time_keys)
        .agg(pl.col("p_accept").mean().alias("avg_historical_acceptance"))
        .collect(engine="streaming")
    )
    arrivals = historical.join(acceptance, on=time_keys, how="left")
    observed = pl.col("historical_poisson")
    probability = pl.col("avg_historical_acceptance")
    invalid = arrivals.filter((observed > 0) & (probability.is_null() | (probability <= 0)))
    if not invalid.is_empty():
        raise ValueError("Positive observed demand needs a positive taxi-choice probability. Check prices and theta.")

    arrivals.with_columns(
        pl.when(observed == 0).then(0.0).otherwise(observed / probability).alias("latent_poisson"),
        pl.lit(DEMAND_MODEL).alias("demand_model"),
        pl.lit(theta, dtype=pl.Float64).alias("theta_taxi"),
        pl.lit(theta_mode, dtype=pl.Float64).alias("theta_mode"),
    ).sort(time_keys).write_csv(output_path / "latent_mle_params.csv")
    print("Estimated latent demand with the normalized log-sum fare model.")
