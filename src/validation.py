
import numpy as np
import pandas as pd


def expanding_window_splits(
    dates: pd.Series,
    validation_starts: list[str],
    validation_months: int,
    horizon_days: int = 90,
) -> list[tuple[np.ndarray, np.ndarray]]:
    
    """Return positional train/validation indices with mature training labels."""

    dates = pd.to_datetime(dates, errors="coerce").reset_index(drop=True)
    splits = []

    for start in validation_starts:
        val_start = pd.Timestamp(start)
        val_end = val_start + pd.DateOffset(months=validation_months)
        latest_train_date = val_start - pd.Timedelta(days=horizon_days)

        train_idx = np.flatnonzero((dates <= latest_train_date).to_numpy())
        val_idx = np.flatnonzero(
            ((dates >= val_start) & (dates < val_end)).to_numpy()
        )

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                f"Empty train or validation period starting {val_start.date()}"
            )

        splits.append((train_idx, val_idx))

    return splits


def inner_validation_starts(
    outer_val_start: str,
    n_splits: int,
    validation_months: int,
    horizon_days: int = 90,
) -> list[str]:
    """Generate inner validation dates within the outer training period."""

    outer_train_cutoff = (
        pd.Timestamp(outer_val_start)
        - pd.Timedelta(days=horizon_days)
    )

    last_inner_end = outer_train_cutoff.to_period("M").to_timestamp()

    return [
        (
            last_inner_end
            - pd.DateOffset(months=i * validation_months)
        ).strftime("%Y-%m-%d")
        for i in range(n_splits, 0, -1)
    ]
