import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def plot_forecast_scenarios(
    df_base,
    gen,
    target_date=None,
    t0=None,
    H=24,
    history_len=24,
    n_scenarios=10,
    episode_id=0,
    date_col="date",
    price_col="price",
    save_path=None
):
    """
    Plot forecast scenarios from one forecast origin t0.

    Each scenario is one complete line.
    Each point inside one scenario represents one forecast horizon h = 1, ..., H.
    """

    # =========================
    # 1) Prepare dataframe
    # =========================
    df_base = df_base.copy()

    # Convert date column to datetime in UTC
    df_base[date_col] = pd.to_datetime(
        df_base[date_col],
        utc=True,
        errors="coerce"
    )

    # Convert price column to numeric values
    df_base[price_col] = pd.to_numeric(
        df_base[price_col],
        errors="coerce"
    )

    # Remove invalid rows and sort by time
    df_base = (
        df_base
        .dropna(subset=[date_col, price_col])
        .sort_values(date_col)
        .reset_index(drop=True)
    )

    # =========================
    # 2) Choose forecast origin
    # =========================

    # If a target date is given, choose the closest available timestamp
    if target_date is not None:
        target_date = pd.Timestamp(target_date)

        # Make target_date timezone-aware
        if target_date.tzinfo is None:
            target_date = target_date.tz_localize("UTC")
        else:
            target_date = target_date.tz_convert("UTC")

        # Find the row closest to target_date
        t0 = (df_base[date_col] - target_date).abs().idxmin()

    # If no target date and no t0 are given, use the middle of the dataframe
    elif t0 is None:
        t0 = len(df_base) // 2

    # Forecast origin timestamp and price
    t0_date = df_base.loc[t0, date_col]
    p0 = df_base.loc[t0, price_col]

    # =========================
    # 3) Select observed history and future period
    # =========================

    # Observed history before and including t0
    history = df_base.iloc[
        max(0, t0 - history_len): t0 + 1
    ].copy()

    # Actual future values after t0
    future = df_base.iloc[
        t0 + 1: t0 + 1 + H
    ].copy()

    # Adjust horizon if the dataframe does not contain enough future values
    H_plot = len(future)

    if H_plot == 0:
        raise ValueError("There are no future observations after t0.")

    future_dates = future[date_col].values
    actual_future_prices = future[price_col].values

    # =========================
    # 4) Create baseline forecast
    # =========================

    # Persistence forecast: every future value is equal to the price at t0
    baseline_forecast = np.repeat(p0, H_plot)

    # =========================
    # 5) Generate forecast scenarios
    # =========================

    # Generate standard normal noise
    # Shape: n_scenarios x H
    z = gen.generate_episode_noise(
        episode_len=n_scenarios,
        episode_id=episode_id
    )

    # Keep only the required forecast horizon
    z = z[:, :H_plot]

    # Get horizon-dependent sigma values
    sigma = np.asarray(gen.sigma)[:H_plot]

    # Scale the standard normal noise with sigma
    # epsilon[t,h] = z[t,h] * sigma[h]
    epsilon = z * sigma

    # Add the scaled noise to the baseline forecast
    forecast_scenarios = baseline_forecast + epsilon

    # =========================
    # 6) Create long dataframe with all scenarios
    # =========================

    rows = []

    for scenario_id in range(n_scenarios):
        for h in range(H_plot):
            rows.append({
                "scenario_id": scenario_id,
                "horizon": h + 1,
                "forecast_origin_index": t0,
                "forecast_origin_date": t0_date,
                "future_date": future_dates[h],
                "price_at_origin": p0,
                "actual_price": actual_future_prices[h],
                "baseline_forecast": baseline_forecast[h],
                "noise": z[scenario_id, h],
                "sigma": sigma[h],
                "noise_scaled": epsilon[scenario_id, h],
                "forecast": forecast_scenarios[scenario_id, h]
            })

    df_forecast_scenarios = pd.DataFrame(rows)

    # =========================
    # 7) Plot forecast scenarios
    # =========================

    fig, ax = plt.subplots(figsize=(14, 6))

    # Plot observed history
    ax.plot(
        history[date_col],
        history[price_col],
        marker="o",
        linewidth=2,
        label="Observed history"
    )

    # Plot vertical line at forecast origin
    ax.axvline(
        x=t0_date,
        linestyle="--",
        linewidth=2,
        label="Forecast origin $t_0$"
    )

    # Highlight price at forecast origin
    ax.scatter(
        [t0_date],
        [p0],
        s=80,
        zorder=5,
        label="Price at forecast origin"
    )

    # Plot actual future prices
    ax.plot(
        future_dates,
        actual_future_prices,
        marker="o",
        linewidth=2,
        label="Actual future price"
    )

    # Plot baseline forecast
    ax.plot(
        future_dates,
        baseline_forecast,
        linewidth=2,
        label="Baseline forecast"
    )

    # Plot all forecast scenarios
    for scenario_id in range(n_scenarios):
        scenario_data = df_forecast_scenarios[
            df_forecast_scenarios["scenario_id"] == scenario_id
        ]

        ax.plot(
            scenario_data["future_date"],
            scenario_data["forecast"],
            alpha=0.35,
            label="Forecast scenario" if scenario_id == 0 else None
        )

    # Add labels and formatting
    ax.set_title(
        f"Forecast scenarios from hour {t0} with horizon-dependent uncertainty"
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Electricity price [EUR/MWh]")
    ax.legend()
    ax.grid(True)

    plt.xticks(rotation=45)
    plt.tight_layout()

    # Save figure if a path is provided
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    # Print summary information
    print("Forecast origin index:", t0)
    print("Forecast origin date:", t0_date)
    print("Price at origin:", round(p0, 2))
    print("Number of scenarios:", n_scenarios)
    print("Forecast horizon plotted:", H_plot)

    return df_forecast_scenarios, fig, ax