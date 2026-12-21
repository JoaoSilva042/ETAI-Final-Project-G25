import numpy as np
import pandas as pd


def ratio_eng(df, config_engineering):
    out = df.copy()
    for ratio in config_engineering["ratios"]:
        if ratio["denominator"] not in out or ratio["numerator"] not in out:
            print(f"Ratio {ratio['name']} skipped: column not found")
            continue
        out[ratio["name"]] = out[ratio["numerator"]] / out[ratio["denominator"]]
        out[ratio["name"]] = out[ratio["name"]].replace([-np.inf, np.inf], np.nan)

    return out


def fill_from_ratio(df, fills) -> pd.DataFrame:
    out = df.copy()
    for fill in fills:
        if fill["column"] not in out or fill["numerator"] not in out or fill["denominator"] not in out:
            print(f"Fill of {fill['column']} skipped: column not found")
            continue
        ratio = out[fill["numerator"]] / out[fill["denominator"]]
        ratio = ratio.replace([-np.inf, np.inf], np.nan)
        out[fill["column"]] = out[fill["column"]].fillna(ratio)
    return out


def add_missing_indicators(df, columns) -> pd.DataFrame:

    out = df.copy()
    for col in columns:
        if col not in out:
            print(f"Missing indicator: column {col} not found")
            continue
        out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


_PERIODS = {"month": 12, "dayofweek": 7}


def date_eng(df, config_date) -> pd.DataFrame:
    out = df.copy()

    if config_date["column"] is None or config_date["column"] not in df.columns:
        print("Date features skipped: date column not found")
        return out

    date_c = pd.to_datetime(out[config_date["column"]])
    for value in config_date["cyclical"]:
        values = getattr(date_c.dt, value)
        cycle = _PERIODS[value]
        out[f"{value}_sin"] = np.sin(2 * np.pi * values / cycle)
        out[f"{value}_cos"] = np.cos(2 * np.pi * values / cycle)
    for value in config_date["plain"]:
        values = getattr(date_c.dt, value)
        out[value] = values
    return out


def feature_engineering(df, feature_eng_config) -> pd.DataFrame:
    # Row-wise features only
    out = df.copy()
    out = fill_from_ratio(out, feature_eng_config.get("fill_from_ratio", []))
    out = ratio_eng(out, feature_eng_config)
    out = date_eng(out, feature_eng_config["date"])
    out = add_missing_indicators(out, feature_eng_config.get("missing_indicators", []))
    return out
