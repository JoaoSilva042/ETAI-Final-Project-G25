import numpy as np
import pandas as pd


def replace_placeholders(df, placeholder_tokens, numeric_placeholders=()) -> pd.DataFrame:
    out = df.copy()
    normalized_tokens = [token.strip().lower() for token in placeholder_tokens]
    for col in out:
        normalized_col = out[col].astype("string").str.strip().str.lower()

        mask = normalized_col.isin(normalized_tokens)

        out.loc[mask, col] = np.nan

        numeric_col = pd.to_numeric(out[col], errors="coerce")
        out.loc[numeric_col.isin(numeric_placeholders), col] = np.nan

    return out


def validate_rules(df, validity_rules) -> pd.DataFrame:
    out = df.copy()

    for col, rule in validity_rules.items():
        if col not in out:
            continue

        else:
            # A column that arrived as text becomes numeric again
            normalized_col = pd.to_numeric(out[col], errors="coerce")
            out[col] = normalized_col

            if "min" in rule:
                out.loc[normalized_col < rule["min"], col] = np.nan

            if "max" in rule:
                out.loc[normalized_col > rule["max"], col] = np.nan

            if rule.get("integer", False):
                out.loc[normalized_col.notna() & (normalized_col % 1 != 0), col] = np.nan

    return out


def validate_cross_rules(df, cross_rules, tolerance=0) -> pd.DataFrame:
    out = df.copy()

    for rule in cross_rules:
        col = rule["column"]

        if col not in out:
            continue

        normalized_col = pd.to_numeric(out[col], errors="coerce")

        if "min" in rule and rule["min"] in out:
            other = pd.to_numeric(out[rule["min"]], errors="coerce")
            out.loc[normalized_col < other - tolerance, col] = np.nan

        if "max" in rule and rule["max"] in out:
            other = pd.to_numeric(out[rule["max"]], errors="coerce")
            out.loc[normalized_col > other + tolerance, col] = np.nan

    return out


def apply_category_mappings(df, mappings) -> pd.DataFrame:

    out = df.copy()
    for col in mappings:
        if col not in out:
            continue
        else:
            norm_col = out[col].astype("string").str.strip().str.lower()
            mapped = norm_col.map(mappings[col]).fillna(out[col])
            out[col] = mapped
    return out


def drop_columns(df, cols_to_drop) -> pd.DataFrame:
    out = df.copy()

    for col in cols_to_drop:
        if col not in out:
            continue
        else:
            out = out.drop(col, axis=1)
    return out


def drop_bad_rows(df, cleaning_cfg):
    """Drops rows that are mostly empty, rows equal in everything except the ID, and repeated IDs."""
    out = df.copy()
    only_features = [c for c in out.columns if c not in cleaning_cfg["non_feature_columns"]]
    out_missing = out[only_features].isna().mean(axis=1) > cleaning_cfg["max_missing_fraction"]
    print(f"Dropped {out_missing.sum()} rows with too many missing values")
    out = out[~out_missing]

    before_step_two = len(out)
    out = out.drop_duplicates(
        subset=[c for c in out.columns if c != cleaning_cfg["id_column"]], keep=cleaning_cfg["duplicate_id_keep"]
    )
    before_step_three = len(out)
    print(f"Dropped {before_step_two - before_step_three} rows equal in everything except the ID")

    out = out.drop_duplicates(subset=cleaning_cfg["id_column"], keep=cleaning_cfg["duplicate_id_keep"])
    print(f"Dropped {before_step_three - len(out)} rows with a repeated ID")

    return out


def clean_dataset(df, cleaning_config, is_train) -> pd.DataFrame:
    """Applies the rules in config.cleaning"""
    out = df.copy()
    out = replace_placeholders(
        out, cleaning_config["placeholder_tokens"], cleaning_config.get("numeric_placeholders", [])
    )
    out = validate_rules(out, cleaning_config["validity_rules"])
    out = validate_cross_rules(
        out, cleaning_config.get("cross_rules", []), cleaning_config.get("cross_rules_tolerance", 0)
    )
    out = apply_category_mappings(out, cleaning_config["canonical_categories"])
    out = drop_columns(out, cleaning_config["columns_to_drop"])
    if is_train:
        out = drop_bad_rows(out, cleaning_config)

    return out
