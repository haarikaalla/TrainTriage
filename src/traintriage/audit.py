from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class Finding:
    code: str
    severity: str
    title: str
    evidence: str
    action: str
    columns: list[str]
    confirmed: bool = False


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _model_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df[columns].copy()
    for col in columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype("int64").replace(np.iinfo("int64").min, np.nan)
        elif not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("string").fillna("<missing>").astype(str)
    return out


def _pipeline(x: pd.DataFrame) -> Pipeline:
    numeric = x.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in x if c not in numeric]
    transforms = []
    if numeric:
        transforms.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), numeric))
    if categorical:
        transforms.append(("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    return Pipeline([("prepare", ColumnTransformer(transforms)), ("model", LogisticRegression(max_iter=1000))])


def _score(df: pd.DataFrame, target: str, columns: list[str], train_idx: np.ndarray, test_idx: np.ndarray) -> dict[str, Any]:
    x = _model_frame(df, columns)
    y = df[target]
    if y.iloc[train_idx].nunique() < 2 or y.iloc[test_idx].nunique() < 2:
        raise ValueError("Both train and test partitions must contain both target classes")
    model = _pipeline(x)
    model.fit(x.iloc[train_idx], y.iloc[train_idx])
    predictions = model.predict(x.iloc[test_idx])
    probabilities = model.predict_proba(x.iloc[test_idx])[:, 1]
    positive = model.classes_[1]
    truth = (y.iloc[test_idx] == positive).astype(int)
    return {"roc_auc": round(float(roc_auc_score(truth, probabilities)), 4), "accuracy": round(float(accuracy_score(y.iloc[test_idx], predictions)), 4), "train_rows": len(train_idx), "test_rows": len(test_idx)}


def audit(df: pd.DataFrame, target: str, *, group: str | None = None, time: str | None = None, available_at: dict[str, str] | None = None, seed: int = 42, evaluate: bool = True) -> dict[str, Any]:
    """Audit a binary classification table. Findings are signals unless marked confirmed."""
    if target not in df or (group and group not in df) or (time and time not in df):
        raise ValueError("Target, group, and time columns must exist in the dataset")
    if len(df) < 20:
        raise ValueError("At least 20 rows are required")
    if df[target].isna().any() or df[target].nunique() != 2:
        raise ValueError("Target must be non-null and binary")
    excluded = {target, group, time, *(available_at or {}).values()} - {None}
    features = [c for c in df if c not in excluded]
    findings: list[Finding] = []
    suspicious: set[str] = set()

    target_counts = df[target].value_counts(dropna=False)
    minority_share = float(target_counts.min() / len(df))
    if minority_share < 0.1:
        findings.append(Finding("CLASS_IMBALANCE", "review", "Strong class imbalance", f"Minority class is {minority_share:.1%} of rows.", "Use stratified splits and inspect precision, recall, and PR AUC alongside accuracy.", [target]))
    for col in features:
        missing = int(df[col].isna().sum())
        if missing / len(df) >= 0.2:
            findings.append(Finding("MISSING_VALUES", "review", f"{col} has many missing values", f"{missing} of {len(df)} rows ({missing / len(df):.1%}) are missing.", "Fit imputation on training data only; investigate whether missingness differs by target or time.", [col]))
        if df[col].nunique(dropna=True) <= 1:
            findings.append(Finding("CONSTANT_FEATURE", "review", f"{col} has no useful variation", "The feature has at most one non-missing value.", "Remove this feature from model inputs.", [col]))

    if group:
        counts = df[group].value_counts(dropna=False)
        repeated = int(df[group].isin(counts[counts > 1].index).sum())
        if repeated:
            findings.append(Finding("REPEATED_ENTITY", "medium", "Entities appear in multiple rows", f"{repeated} of {len(df)} rows belong to an entity seen more than once. A random split can put one entity on both sides.", "Evaluate with an entity-disjoint split.", [group]))

    duplicate_cols = [c for c in df if c != target and c not in (available_at or {}).values()]
    duplicates = int(df.duplicated(subset=duplicate_cols, keep=False).sum()) if duplicate_cols else 0
    if duplicates:
        findings.append(Finding("DUPLICATE_ROWS", "medium", "Duplicate feature rows", f"{duplicates} rows have identical non-target values.", "Deduplicate or assign matching rows to the same split.", duplicate_cols))

    if time:
        event_time = pd.to_datetime(df[time], errors="coerce", utc=True)
        if event_time.isna().any():
            raise ValueError("Time column contains missing or invalid timestamps")
        for col, stamp in (available_at or {}).items():
            if col not in df or stamp not in df:
                raise ValueError(f"Availability mapping {col}:{stamp} references a missing column")
            available = pd.to_datetime(df[stamp], errors="coerce", utc=True)
            if available.isna().any():
                raise ValueError(f"Availability column {stamp} contains missing or invalid timestamps")
            future = int((available > event_time).sum())
            if future:
                findings.append(Finding("FUTURE_FEATURE", "high", f"{col} was available after prediction time", f"{future} of {len(df)} rows have {stamp} later than {time}.", f"Exclude {col} or rebuild it using only information available by {time}.", [col], True))
                suspicious.add(col)

    for col in features:
        if col in suspicious:
            continue
        series = df[col]
        if series.nunique(dropna=True) <= 1:
            continue
        if series.equals(df[target]) or series.astype("string").equals(df[target].astype("string")):
            findings.append(Finding("TARGET_COPY", "high", f"{col} copies the target", "Every value matches the target exactly.", f"Remove {col} and trace how it was created.", [col], True))
            suspicious.add(col)
            continue
        # A near-perfect single-column predictor needs human review; strong genuine predictors exist.
        if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 2:
            valid = series.notna()
            if valid.sum() >= 20 and df.loc[valid, target].nunique() == 2:
                try:
                    auc = roc_auc_score(df.loc[valid, target].astype("category").cat.codes, series[valid])
                    strength = max(auc, 1 - auc)
                    if strength >= 0.98:
                        findings.append(Finding("NEAR_PERFECT_FEATURE", "review", f"{col} predicts the target unusually well", f"Single-feature ROC AUC is {strength:.3f} on non-missing rows.", "Verify this feature exists at prediction time; a strong predictor is not proof of leakage.", [col]))
                except ValueError:
                    pass

    evaluation: dict[str, Any] = {"status": "skipped"}
    if evaluate:
        usable = [c for c in features if df[c].nunique(dropna=True) > 1 and df[c].nunique(dropna=True) < max(50, len(df) // 2)]
        safe = [c for c in usable if c not in suspicious]
        if not usable or not safe:
            evaluation = {"status": "skipped", "reason": "No suitable feature set remains for comparison"}
        else:
            try:
                indices = np.arange(len(df))
                random_train, random_test = train_test_split(indices, test_size=0.25, random_state=seed, stratify=df[target])
                evaluation = {"status": "ok", "metric": "roc_auc", "random_split_all_features": _score(df, target, usable, random_train, random_test), "random_split_confirmed_leaks_removed": _score(df, target, safe, random_train, random_test), "removed_features": sorted(set(usable) - set(safe)), "note": "Diagnostic logistic-regression baseline; these are not scores from your own model. Compare on the same holdout; score changes do not prove causality."}
                if group:
                    groups = df[group].astype("string").fillna("<missing>")
                    unique_groups = groups.drop_duplicates().to_numpy()
                    rng = np.random.default_rng(seed)
                    rng.shuffle(unique_groups)
                    n_test = max(1, round(len(unique_groups) * 0.25))
                    mask = groups.isin(unique_groups[:n_test]).to_numpy()
                    evaluation["entity_disjoint_safe_features"] = _score(df, target, safe, indices[~mask], indices[mask])
                if time:
                    order = np.argsort(pd.to_datetime(df[time], utc=True).to_numpy(), kind="stable")
                    cut = max(1, int(len(df) * 0.75))
                    evaluation["chronological_safe_features"] = _score(df, target, safe, order[:cut], order[cut:])
            except (ValueError, TypeError) as exc:
                evaluation = {"status": "skipped", "reason": str(exc)}

    return _json_value({"schema_version": 1, "rows": len(df), "target": target, "features_checked": len(features), "findings": [asdict(f) for f in findings], "evaluation": evaluation, "limitations": ["A clean report does not prove absence of leakage.", "Availability metadata is required to confirm future feature leakage.", "The score comparison uses a diagnostic baseline, not the user's trained model."]})
