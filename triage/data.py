"""Load Microsoft's GUIDE dataset and turn alert-level evidence rows into one feature row per incident.

GUIDE (Microsoft Defender XDR, 2024) has one row per piece of evidence. Several rows make an alert,
several alerts make an incident, and each incident carries a SOC grade:
TruePositive, BenignPositive or FalsePositive. We predict that grade per incident.

Design choices:
  * The unit is the incident (OrgId + IncidentId), so no incident is split across train and test.
  * Remediation columns (ActionGrouped, ActionGranular) are excluded: they record what the SOC did
    *after* grading, which would leak the answer.
  * Vocabularies for one-hot counts (categories, entity types, detectors) are learned on training data only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LABELS = ["TruePositive", "BenignPositive", "FalsePositive"]
KEY = ["OrgId", "IncidentId"]
USECOLS = ["OrgId", "IncidentId", "AlertId", "Timestamp", "DetectorId", "AlertTitle", "Category", "MitreTechniques",
           "IncidentGrade", "EntityType", "EvidenceRole", "DeviceId", "IpAddress", "AccountObjectId",
           "SuspicionLevel", "LastVerdict", "OSFamily", "CountryCode"]
LEAKY = ["ActionGrouped", "ActionGranular"]


def _keep(org: pd.Series, inc: pd.Series, fraction: float) -> pd.Series:
    """Deterministic per-incident sampling, so every row of a kept incident is kept."""
    if fraction >= 1:
        return pd.Series(True, index=org.index)
    h = pd.util.hash_pandas_object(pd.DataFrame({"o": org, "i": inc}), index=False).to_numpy()
    return pd.Series((h % 10_000) < fraction * 10_000, index=org.index)


def read_guide(path: str, fraction: float = 1.0, chunksize: int = 1_000_000, nrows: int | None = None) -> pd.DataFrame:
    """Read a GUIDE CSV in chunks, keeping only the columns we use, and optionally a fraction of incidents."""
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in USECOLS if c in header]
    missing = sorted(set(["OrgId", "IncidentId", "IncidentGrade"]) - set(cols))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, nrows=nrows, low_memory=False):
        chunk = chunk[_keep(chunk["OrgId"], chunk["IncidentId"], fraction)]
        for c in ("Category", "EntityType", "EvidenceRole", "SuspicionLevel", "LastVerdict", "IncidentGrade", "OSFamily"):
            if c in chunk:
                chunk[c] = chunk[c].astype("category")
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    for c in ("Category", "EntityType", "EvidenceRole", "SuspicionLevel", "LastVerdict", "IncidentGrade", "OSFamily"):
        if c in df:
            df[c] = df[c].astype("category")  # concat of differing categories falls back to object; shrink it again
    df = df[df["IncidentGrade"].isin(LABELS)].copy()
    return df


@dataclass
class Vocab:
    categories: list[str] = field(default_factory=list)
    entity_types: list[str] = field(default_factory=list)
    detectors: list[int] = field(default_factory=list)

    @classmethod
    def fit(cls, df: pd.DataFrame, top_detectors: int = 25) -> "Vocab":
        cats = sorted(df["Category"].dropna().astype(str).unique().tolist()) if "Category" in df else []
        ents = df["EntityType"].dropna().astype(str).value_counts().head(20).index.tolist() if "EntityType" in df else []
        dets = df["DetectorId"].value_counts().head(top_detectors).index.tolist() if "DetectorId" in df else []
        return cls(cats, sorted(ents), [int(d) for d in dets])


def _counts(df: pd.DataFrame, col: str, values: list, prefix: str) -> pd.DataFrame:
    sub = df[df[col].astype("object").isin(values)]
    t = pd.crosstab([sub["OrgId"], sub["IncidentId"]], sub[col].astype("object"))
    t = t.reindex(columns=values, fill_value=0)
    t.columns = [f"{prefix}{v}" for v in values]
    return t


def incident_features(df: pd.DataFrame, vocab: Vocab) -> tuple[pd.DataFrame, pd.Series]:
    """One row per incident. Returns (X, y)."""
    g = df.groupby(KEY, sort=False, observed=True)
    feats = pd.DataFrame({
        "n_evidence": g.size(),
        "n_alerts": g["AlertId"].nunique() if "AlertId" in df else g.size(),
        "n_detectors": g["DetectorId"].nunique() if "DetectorId" in df else 0,
        "n_alert_titles": g["AlertTitle"].nunique() if "AlertTitle" in df else 0,
        "n_categories": g["Category"].nunique() if "Category" in df else 0,
        "n_devices": g["DeviceId"].nunique() if "DeviceId" in df else 0,
        "n_ips": g["IpAddress"].nunique() if "IpAddress" in df else 0,
        "n_accounts": g["AccountObjectId"].nunique() if "AccountObjectId" in df else 0,
        "n_countries": g["CountryCode"].nunique() if "CountryCode" in df else 0,
    })
    if "MitreTechniques" in df:
        mt = df.dropna(subset=["MitreTechniques"]).assign(t=lambda d: d["MitreTechniques"].astype(str).str.split(";")).explode("t")
        feats["n_mitre"] = mt.groupby(KEY)["t"].nunique().reindex(feats.index, fill_value=0)
    if "Timestamp" in df:
        ts = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
        tg = ts.groupby([df["OrgId"], df["IncidentId"]])
        span = (tg.max() - tg.min()).dt.total_seconds() / 3600
        first = tg.min()
        feats["duration_h"] = span.reindex(feats.index).fillna(0)
        feats["first_hour"] = first.dt.hour.reindex(feats.index).fillna(-1)
        feats["first_weekday"] = first.dt.weekday.reindex(feats.index).fillna(-1)
    blocks = [feats]
    if "EvidenceRole" in df:
        blocks.append(_counts(df, "EvidenceRole", ["Impacted", "Related"], "role_"))
    if "SuspicionLevel" in df:
        blocks.append(_counts(df, "SuspicionLevel", ["Suspicious", "Incriminated"], "susp_"))
    if "LastVerdict" in df:
        blocks.append(_counts(df, "LastVerdict", ["Malicious", "Suspicious", "NoThreatsFound"], "verdict_"))
    if vocab.categories:
        blocks.append(_counts(df, "Category", vocab.categories, "cat_"))
    if vocab.entity_types:
        blocks.append(_counts(df, "EntityType", vocab.entity_types, "ent_"))
    if vocab.detectors:
        blocks.append(_counts(df, "DetectorId", vocab.detectors, "det_"))
    X = pd.concat(blocks, axis=1).reindex(feats.index).fillna(0)
    # GUIDE grades are per incident, so every row of an incident carries the same grade
    y = g["IncidentGrade"].first().astype(str)
    X = X.astype(np.float32)
    return X, y.reindex(X.index)


def incident_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 7):
    """Split by incident (never by row), stratified by grade, for when no separate test file is given."""
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
