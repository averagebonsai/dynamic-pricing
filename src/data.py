"""Raw trip preparation, baseline fares, and simulation inputs."""

from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import polars as pl
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

from .demand import DEFAULT_MODE_THETA, DEFAULT_TAXI_THETA, DEMAND_MODEL, latent_demand, taxi_demand_historical, validate_theta
from .destination import load_predictor, train_and_evaluate_workflow

RAW_TRIP_FILENAME = "fhvhv_tripdata_2026-01.parquet"
PREPARED_FILES = ("graph.csv", "latent_mle_params.csv", "destination_predictor.pkl")


def format_df(input, output):
    """
    Basic preprocessing for FHVHV Dataset.
    """
    lf = pl.scan_parquet(input)
    processed_lf = (
        lf.with_columns([
            ((pl.col("pickup_datetime") - pl.col("request_datetime")).dt.total_seconds()).alias("waiting_time"),
            (pl.col("request_datetime").dt.day()).alias("request_date"),
            ((pl.col("request_datetime").dt.day() + 3) % 7).alias("day_of_week"),
            (pl.col("request_datetime").dt.hour()).alias("request_hour"),
            (pl.col("base_passenger_fare") + pl.col("bcf") + pl.col("sales_tax")).round(2).alias("base_fare"),
            (pl.col("congestion_surcharge") + pl.col("cbd_congestion_fee")).alias("congestion_tax"),
            (pl.col("driver_pay") + pl.col("tips")).round(2).alias("driver_income")
        ]).drop([
            "request_datetime", "on_scene_datetime", "pickup_datetime", "dropoff_datetime", "originating_base_num",
            "base_passenger_fare", "bcf", "sales_tax", "congestion_surcharge", "cbd_congestion_fee", "driver_pay", "tips",
            "shared_request_flag", "shared_match_flag", "access_a_ride_flag", "wav_request_flag", "wav_match_flag"
        ])
    )
    processed_lf.sink_parquet(output)
    print(f"Successfully exported LazyFrame to {output}")


def establish_baseline(input, data_path):
    """
    Calculates base prices ("edge weights") for each (start, destination) pair / each edge.
    Uses Tuesday 2am - 4am as a baseline.
    Here, base price for each (start, destination) pair is just the average price across all rides in this region.
    """
    lf = pl.scan_parquet(input)
    dist_time_matrix = ( # across all time periods
        lf
        .group_by(['PULocationID', 'DOLocationID'])
        .agg(
            pl.col("trip_miles").mean().round(2).alias("baseline_distance"), #all edges will have this.
            pl.col("trip_time").mean().round(2).alias("baseline_time"),
        )
        .collect()
        .sort(['PULocationID', 'DOLocationID'])
    )
    relevant_lf = lf.filter((pl.col("day_of_week").is_in([2, 3])) & (pl.col("request_hour").is_in([2, 3]))) #only for tues/wed 2-3am
    baseline_matrix = (
        relevant_lf
        .group_by(['PULocationID', 'DOLocationID'])
        .agg(
            pl.col("trip_miles").mean().round(2).alias("baseline_distance"), #still needed to calculate regression.
            pl.col("base_fare").mean().round(2).alias("baseline_fare")
        )
        .collect()
        .sort(['PULocationID', 'DOLocationID'])
    )
    intercept, price_per_mile = regression(baseline_matrix) #needs both fare & distance

    final_graph = dist_time_matrix.join(baseline_matrix, on = ['PULocationID', 'DOLocationID'], how = 'full', coalesce = True).drop(['baseline_distance_right'])
    final_graph = final_graph.with_columns(
        pl.when(pl.col("baseline_fare").is_null())
        .then((pl.col("baseline_distance") * price_per_mile + intercept).round(2))
        .otherwise(pl.col("baseline_fare"))
        .alias("baseline_fare")
    )

    # cannot sort df columns in with_columns operator -- isolates columns and performs operations on them.
    # row orders must be kept constant.
    final_graph = final_graph.sort(['PULocationID', 'DOLocationID'])
    final_graph.write_csv(data_path / "graph.csv")
    print(f"Successfully retrieved baseline prices for every edge, graph created.")
    return intercept, price_per_mile


def regression(df, xcol = "baseline_distance", ycol = "baseline_fare"):
    """
    Simple linear regression to get a baseline price per mile.
    Time not included to avoid collinearity.
    Only for edges where there's no ride from region A to region B.
    """
    x = df[xcol].to_numpy().reshape(-1, 1)
    y = df[ycol].to_numpy()

    model = LinearRegression()
    model.fit(x, y)
    y_pred = model.predict(x)

    # 2. Calculate the Root Mean Squared Error
    rmse = root_mean_squared_error(y, y_pred)
    price_per_mile = model.coef_[0]
    intercept = model.intercept_

    print(f"Baseline price per mile: {model.coef_[0]:.2f}")
    print(f"Model Intercept: {model.intercept_:.2f}")
    print(f"Model RMSE: {rmse:.2f}")
    return intercept, price_per_mile


def prepare_demand(raw_trips, output_dir, *, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed = output_dir / "new.parquet"
    format_df(raw_trips, processed)
    intercept, _ = establish_baseline(processed, output_dir)
    taxi_demand_historical(processed, output_dir)
    latent_demand(
        processed, output_dir / "graph.csv", output_dir / "historical_mle_params.csv",
        intercept, output_dir, theta=theta, theta_mode=theta_mode,
    )
    return processed


def rebuild_inputs(
    raw_trips, output_dir, *, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA, destination_sample_size=300_000, predictor_dir=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="prepare-", dir=output_dir.parent) as folder:
        staging = Path(folder)
        processed = prepare_demand(raw_trips, staging, theta=theta, theta_mode=theta_mode)
        if predictor_dir is None:
            train_and_evaluate_workflow(
                processed, staging / "destination_model_weights",
                staging / "destination_predictor.pkl", sample_size=destination_sample_size,
            )
        else:
            for name in ("destination_predictor.pkl", "destination_model_weights.npz", "destination_model_weights.json"):
                artifact = predictor_dir / name
                if artifact.is_file():
                    copy2(artifact, staging / name)
        for artifact in staging.iterdir():
            artifact.replace(output_dir / artifact.name)


def _matches_demand_model(latent, theta, theta_mode):
    if latent.is_empty() or not {"demand_model", "theta_taxi", "theta_mode"}.issubset(latent.columns):
        return False
    return latent.select(
        (
            (pl.col("demand_model") == DEMAND_MODEL)
            & (pl.col("theta_taxi") == theta)
            & (pl.col("theta_mode") == theta_mode)
        ).fill_null(False).all()
    ).item()


def prepare_inputs(data_dir, cache_dir, *, raw_trips=None, rebuild=False, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA):
    """Return the directory with prepared inputs for the requested logit."""
    validate_theta(theta)
    validate_theta(theta_mode, label="Mode price sensitivity")
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    default_raw = data_dir / RAW_TRIP_FILENAME
    raw_trips = Path(raw_trips) if raw_trips is not None else default_raw
    from_default_source = raw_trips.resolve() == default_raw.resolve()
    candidates = (cache_dir, data_dir)
    if not rebuild and from_default_source:
        for candidate in candidates:
            if all((candidate / name).is_file() for name in PREPARED_FILES):
                latent = pl.read_csv(candidate / "latent_mle_params.csv", n_rows=1)
                if _matches_demand_model(latent, theta, theta_mode):
                    return candidate

    if not raw_trips.is_file():
        raise FileNotFoundError(f"Place the January 2026 FHVHV parquet at {raw_trips} to build logit demand inputs.")
    predictor_dir = None
    if not rebuild and from_default_source:
        predictor_dir = next((path for path in candidates if (path / "destination_predictor.pkl").is_file()), None)
    rebuild_inputs(raw_trips, cache_dir, theta=theta, theta_mode=theta_mode, predictor_dir=predictor_dir)
    return cache_dir


def resolve_inputs(data_dir, cache_dir, *, raw_trips=None, rebuild=False, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA):
    """Load logit inputs, rebuilding stale demand while reusing the destination model when possible."""
    path = prepare_inputs(data_dir, cache_dir, raw_trips=raw_trips, rebuild=rebuild, theta=theta, theta_mode=theta_mode)
    return load_inputs(path, theta=theta, theta_mode=theta_mode)


def load_inputs(data_dir: Path, *, theta=DEFAULT_TAXI_THETA, theta_mode=DEFAULT_MODE_THETA):
    data_dir = Path(data_dir)
    latent_df = pl.read_csv(data_dir / "latent_mle_params.csv")
    if not _matches_demand_model(latent_df, theta, theta_mode):
        raise ValueError(f"Latent demand in {data_dir} doesn't match the logit with theta={theta} and theta_mode={theta_mode}. Rebuild the inputs.")
    graph_df = pl.read_csv(data_dir / "graph.csv")
    predictor = load_predictor(data_dir / "destination_predictor.pkl")

    do_to_pu = {}
    for do_val in predictor.unique_do:
        do_to_pu[do_val] = do_val if do_val in predictor.unique_pu else predictor.unique_pu[0]

    graph_dict = {}
    for row in graph_df.iter_rows(named=True):
        pu = int(row["PULocationID"])
        do = int(row["DOLocationID"])
        graph_dict.setdefault(pu, {})[do] = {
            "distance": float(row["baseline_distance"]),
            "fare": float(row["baseline_fare"]),
        }

    x = graph_df["baseline_distance"].to_numpy().reshape(-1, 1)
    y = graph_df["baseline_fare"].to_numpy()
    reg = LinearRegression().fit(x, y)
    fare_params = {"price_per_mile": float(reg.coef_[0]), "intercept": float(reg.intercept_)}
    return latent_df, graph_dict, predictor, do_to_pu, fare_params
