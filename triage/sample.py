"""Write a small SYNTHETIC dataset with the same columns as GUIDE.

Only for tests and CI, so the pipeline can be exercised without the 2.5 GB download.
Its numbers mean nothing about real incidents and are never reported as results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATS = ["InitialAccess", "Exfiltration", "SuspiciousActivity", "CommandAndControl", "Impact", "CredentialAccess", "Execution", "Malware", "Discovery", "Persistence"]
ENTS = ["Ip", "User", "MailMessage", "Machine", "File", "Url", "Process", "CloudApplication"]


def make(path: str, incidents: int = 1500, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2024-06-01T00:00:00Z")
    for inc in range(incidents):
        grade = rng.choice(["TruePositive", "BenignPositive", "FalsePositive"], p=[0.35, 0.43, 0.22])
        org = int(rng.integers(0, 40))
        n_alerts = int(rng.integers(2, 9) if grade == "TruePositive" else rng.integers(1, 4))
        start = t0 + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 30)))
        for a in range(n_alerts):
            cat = rng.choice(CATS[:6] if grade == "TruePositive" else CATS[2:])
            for _ in range(int(rng.integers(1, 5))):
                rows.append({
                    "Id": len(rows), "OrgId": org, "IncidentId": inc, "AlertId": inc * 10 + a,
                    "Timestamp": (start + pd.Timedelta(minutes=int(rng.integers(0, 600 if grade == "TruePositive" else 60)))).isoformat(),
                    "DetectorId": int(rng.integers(0, 15) if grade != "FalsePositive" else rng.integers(10, 40)),
                    "AlertTitle": int(rng.integers(0, 60)), "Category": cat,
                    "MitreTechniques": rng.choice(["T1078;T1078.004", "T1566", "T1059", None]) if grade != "FalsePositive" else rng.choice([None, "T1566"]),
                    "IncidentGrade": grade, "ActionGrouped": None, "ActionGranular": None,
                    "EntityType": rng.choice(ENTS), "EvidenceRole": rng.choice(["Impacted", "Related"], p=[0.6, 0.4] if grade == "TruePositive" else [0.3, 0.7]),
                    "DeviceId": int(rng.integers(0, 200)), "IpAddress": int(rng.integers(0, 500)), "AccountObjectId": int(rng.integers(0, 300)),
                    "SuspicionLevel": rng.choice(["Incriminated", "Suspicious", None], p=[0.5, 0.3, 0.2] if grade == "TruePositive" else [0.1, 0.4, 0.5]),
                    "LastVerdict": rng.choice(["Malicious", "Suspicious", "NoThreatsFound", None], p=[0.5, 0.2, 0.1, 0.2] if grade == "TruePositive" else [0.05, 0.25, 0.4, 0.3]),
                    "OSFamily": int(rng.integers(0, 6)), "CountryCode": int(rng.integers(0, 30)),
                })
    pd.DataFrame(rows).to_csv(path, index=False)
