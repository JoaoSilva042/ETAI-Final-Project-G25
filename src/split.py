import pandas as pd


def split_XY(df, config_columns):
    out = df.copy()
    extras = out[[c for c in config_columns["extras"].values() if c in out]].copy()
    Y_reg = out[config_columns["regression_target"]] if config_columns["regression_target"] in out else None
    Y_class = out[config_columns["classification_target"]] if config_columns["classification_target"] in out else None
    remove = [config_columns["regression_target"], config_columns["classification_target"]] + list(extras.columns)
    X = out.drop([c for c in remove if c in out], axis=1)
    return X, Y_reg, Y_class, extras


def split_dev_holdout(df, validation_config):
    #Temporal splits.
    out = df.copy()
    date_c = pd.to_datetime(out[validation_config["purchase_date"]])
    holdout_start = pd.to_datetime(validation_config["holdout_start"])
    dev_end = holdout_start - pd.Timedelta(days=validation_config["horizon_days"])
    holdout_mask = date_c >= holdout_start
    dev_mask = date_c <= dev_end
    df_dev = out[dev_mask]
    df_holdout = out[holdout_mask]
    print(f"dev: {len(df_dev)} rows | holdout: {len(df_holdout)} | gap: {len(out) - len(df_dev) - len(df_holdout)}")
    return df_dev, df_holdout
