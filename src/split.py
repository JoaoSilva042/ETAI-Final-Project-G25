import numpy as np 
import pandas as pd


def split_XY(df, config_columns):
    out = df.copy()
    extras = out[[c for c in config_columns["extras"] if c in out]].copy()
    Y_reg = out[config_columns["regression_target"]] if config_columns["regression_target"] in out else None
    Y_class = out[config_columns["classification_target"]] if config_columns["classification_target"] in out else None
    remove = [config_columns["regression_target"],config_columns["classification_target"]]+ list(extras.columns)
    X = out.drop([c for c in remove if c in out], axis = 1)
    return X, Y_reg, Y_class, extras