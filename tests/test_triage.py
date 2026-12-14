import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from triage import sample, train  # noqa: E402
from triage.data import LEAKY, Vocab, incident_features, read_guide  # noqa: E402


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("guide")
    sample.make(str(d / "train.csv"), 600, seed=1)
    sample.make(str(d / "test.csv"), 200, seed=2)
    return d


def test_one_row_per_incident_and_no_leaky_columns(files):
    df = read_guide(str(files / "train.csv"))
    assert not set(LEAKY) & set(df.columns)
    X, y = incident_features(df, Vocab.fit(df))
    assert len(X) == df.groupby(["OrgId", "IncidentId"]).ngroups == len(y)
    assert "IncidentGrade" not in X.columns and not any("Grade" in c for c in X.columns)
    assert set(y.unique()) <= set(train.LABELS)


def test_counts_are_correct_for_a_hand_built_incident(tmp_path):
    rows = [
        {"OrgId": 1, "IncidentId": 9, "AlertId": 1, "Timestamp": "2024-06-01T10:00:00Z", "DetectorId": 3, "AlertTitle": 1, "Category": "Exfiltration", "MitreTechniques": "T1078;T1566", "IncidentGrade": "TruePositive", "EntityType": "Ip", "EvidenceRole": "Impacted", "SuspicionLevel": "Incriminated", "LastVerdict": "Malicious"},
        {"OrgId": 1, "IncidentId": 9, "AlertId": 1, "Timestamp": "2024-06-01T12:00:00Z", "DetectorId": 3, "AlertTitle": 1, "Category": "Exfiltration", "MitreTechniques": "T1078", "IncidentGrade": "TruePositive", "EntityType": "User", "EvidenceRole": "Related", "SuspicionLevel": None, "LastVerdict": None},
        {"OrgId": 1, "IncidentId": 9, "AlertId": 2, "Timestamp": "2024-06-01T13:30:00Z", "DetectorId": 5, "AlertTitle": 2, "Category": "Impact", "MitreTechniques": None, "IncidentGrade": "TruePositive", "EntityType": "Ip", "EvidenceRole": "Impacted", "SuspicionLevel": "Suspicious", "LastVerdict": "Malicious"},
    ]
    p = tmp_path / "x.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    df = read_guide(str(p))
    X, y = incident_features(df, Vocab.fit(df))
    r = X.iloc[0]
    assert (r.n_evidence, r.n_alerts, r.n_detectors, r.n_mitre) == (3, 2, 2, 2)
    assert r.duration_h == pytest.approx(3.5)
    assert (r.role_Impacted, r.role_Related, r.verdict_Malicious, r.susp_Incriminated) == (2, 1, 2, 1)
    assert (r.cat_Exfiltration, r.cat_Impact) == (2, 1)
    assert y.iloc[0] == "TruePositive"


def test_fraction_samples_whole_incidents(files):
    full = read_guide(str(files / "train.csv"))
    part = read_guide(str(files / "train.csv"), fraction=0.3)
    kept = part.groupby(["OrgId", "IncidentId"]).size()
    whole = full.groupby(["OrgId", "IncidentId"]).size().reindex(kept.index)
    assert (kept == whole).all() and 0.15 < len(kept) / full.groupby(["OrgId", "IncidentId"]).ngroups < 0.45


def test_end_to_end_and_browser_tree_matches(files, tmp_path):
    r = train.run(str(files / "train.csv"), str(files / "test.csv"), str(tmp_path))
    names = [m["model"] for m in r["models"]]
    assert names == ["majority_baseline", "logistic_regression", "decision_tree_d6", "gradient_boosting"]
    base = r["models"][0]["macro_f1"]
    assert all(m["macro_f1"] >= base for m in r["models"])
    assert r["tree_browser_agreement"] == 1.0
    tree = json.load(open(tmp_path / "model_tree.json"))
    assert tree["classes"] and tree["nodes"][0]["f"] is not None
    for f in ("metrics.json", "model_tree.json"):
        assert (tmp_path / f).exists()


def test_missing_required_columns_is_a_clear_error(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"OrgId": [1], "IncidentId": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="IncidentGrade"):
        read_guide(str(p))
