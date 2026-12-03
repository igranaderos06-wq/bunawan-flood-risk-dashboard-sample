"""Sample data and feature engineering for the Bunawan Brook flood dashboard.

All sample values are SIMULATED for proposal purposes. Replace them with
verified MDRRMO / PDRRMO records by uploading a CSV with REQUIRED_COLUMNS.
"""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "event_id", "event_date", "cause", "purok", "depth_m", "duration_days",
    "rainfall_mm", "families_affected", "persons_displaced", "houses_damaged",
    "damage_php_m", "dead", "injured", "missing", "onset",
]

# The 12 events shown in the proposal document.
SEED_EVENTS = [
    ("BB-2018-01", "2018-01-19", "Northeast monsoon", "Purok 3", 0.6, 2, 142, 210, 780, 18, 0.9, 0, 1, 0, "Day"),
    ("BB-2019-02", "2019-12-26", "Low-pressure area", "Purok 5", 0.9, 3, 188, 340, 1260, 29, 1.6, 0, 1, 0, "Night"),
    ("BB-2020-01", "2020-01-23", "Shear line", "Purok 1", 1.2, 4, 236, 520, 1940, 61, 3.4, 1, 3, 0, "Night"),
    ("BB-2020-04", "2020-12-20", "Tropical cyclone", "Purok 2", 1.8, 6, 312, 780, 2900, 118, 7.9, 2, 5, 1, "Night"),
    ("BB-2021-02", "2021-02-11", "Northeast monsoon", "Purok 4", 0.8, 3, 165, 290, 1070, 24, 1.3, 0, 1, 0, "Day"),
    ("BB-2021-04", "2021-12-16", "Tropical cyclone", "Purok 2", 1.5, 5, 284, 610, 2260, 96, 6.2, 1, 3, 0, "Night"),
    ("BB-2022-02", "2022-02-08", "Shear line", "Purok 2", 1.1, 4, 221, 470, 1740, 55, 3.0, 1, 2, 0, "Night"),
    ("BB-2022-05", "2022-04-13", "Low-pressure area", "Purok 6", 1.4, 5, 267, 640, 2380, 88, 5.1, 1, 4, 1, "Day"),
    ("BB-2022-06", "2022-12-09", "Tropical cyclone", "Purok 1", 2.1, 7, 355, 920, 3410, 164, 11.8, 3, 8, 1, "Night"),
    ("BB-2023-02", "2023-01-27", "Northeast monsoon", "Purok 5", 0.7, 2, 151, 240, 880, 21, 1.1, 0, 1, 0, "Day"),
    ("BB-2024-03", "2024-03-05", "Shear line", "Purok 3", 1.6, 5, 298, 700, 2590, 102, 6.9, 2, 5, 0, "Night"),
    ("BB-2025-02", "2025-01-17", "Low-pressure area", "Purok 4", 1.0, 3, 205, 380, 1410, 44, 2.4, 0, 2, 0, "Day"),
]

CAUSES = ["Northeast monsoon", "Shear line", "Tropical cyclone", "Low-pressure area"]


def generate_sample_data(n_total=60, seed=42):
    """Return a raw (un-engineered) DataFrame of simulated flood events."""
    rng = np.random.default_rng(seed)
    rows = [dict(zip(REQUIRED_COLUMNS, r)) for r in SEED_EVENTS]

    month_w = np.array([1.6, 1.2, 1.0, 0.7, 0.4, 0.3, 0.3, 0.4, 0.4, 0.6, 1.0, 1.8])
    month_w = month_w / month_w.sum()
    puroks = [f"Purok {i}" for i in range(1, 7)]
    purok_w = np.array([1.5, 1.5, 1.2, 1.0, 0.8, 0.8])
    purok_w = purok_w / purok_w.sum()
    base_depth = {"Northeast monsoon": 0.8, "Shear line": 1.2,
                  "Tropical cyclone": 1.7, "Low-pressure area": 1.1}

    seq = 20
    while len(rows) < n_total:
        year = int(rng.integers(2015, 2026))
        month = int(rng.choice(np.arange(1, 13), p=month_w))
        day = int(rng.integers(1, 28))
        cold = month in (12, 1, 2, 3)
        cause_p = [0.38, 0.24, 0.14, 0.24] if cold else [0.05, 0.10, 0.20, 0.65]
        cause = str(rng.choice(CAUSES, p=cause_p))
        depth = round(float(np.clip(rng.normal(base_depth[cause], 0.35), 0.3, 2.4)), 1)
        onset = "Night" if rng.random() < (0.65 if depth >= 1.2 else 0.35) else "Day"
        purok = str(rng.choice(puroks, p=purok_w))
        duration = int(np.clip(round(depth * 3 + rng.normal(0, 1)), 1, 8))
        rain = int(np.clip(depth * 150 + rng.normal(0, 25), 90, 400))
        families = int(np.clip(depth * 330 + rng.normal(0, 70), 80, 1000))
        displaced = int(families * rng.uniform(3.3, 3.9))
        houses = int(np.clip(families * rng.uniform(0.09, 0.19), 5, 200))
        damage = round(float(max(0.3, houses * rng.uniform(0.055, 0.08) + rng.normal(0, 0.3))), 1)
        lam = max(0.05, (depth - 0.7) * 1.6 * (1.4 if onset == "Night" else 0.8))
        rows.append({
            "event_id": f"BB-{year}-{seq:02d}",
            "event_date": f"{year}-{month:02d}-{day:02d}",
            "cause": cause, "purok": purok, "depth_m": depth,
            "duration_days": duration, "rainfall_mm": rain,
            "families_affected": families, "persons_displaced": displaced,
            "houses_damaged": houses, "damage_php_m": damage,
            "dead": int(rng.poisson(lam * 0.6)),
            "injured": int(rng.poisson(lam * 1.8)),
            "missing": int(rng.poisson(lam * 0.2)),
            "onset": onset,
        })
        seq += 1
    return pd.DataFrame(rows)


def _season(month):
    if month in (12, 1, 2, 3):
        return "Monsoon (Dec-Mar)"
    if month in (4, 5, 6):
        return "Pre-wet (Apr-Jun)"
    return "Wet (Jul-Nov)"


def _severity(row):
    """Rule used for the sample data. Real studies should use the official
    classification or index terciles instead."""
    if (row["depth_m"] >= 1.4 and row["onset"] == "Night") or row["damage_php_m"] >= 6:
        return "High"
    if row["damage_php_m"] < 1.5:
        return "Low"
    return "Moderate"


def finalize(raw):
    """Validate a raw event table and add engineered attributes."""
    df = raw.copy()
    df["event_date"] = pd.to_datetime(df["event_date"])
    df = df.sort_values("event_date").reset_index(drop=True)
    df["year"] = df["event_date"].dt.year
    df["month"] = df["event_date"].dt.month
    df["month_name"] = df["event_date"].dt.strftime("%b")
    df["season"] = df["month"].map(_season)
    if "persons_affected" not in df.columns:
        df["persons_affected"] = (df["families_affected"] * 4.5).round().astype(int)
    df["casualties"] = df[["dead", "injured", "missing"]].sum(axis=1)
    df["casualty_rate"] = (df["casualties"] / df["persons_affected"].replace(0, np.nan) * 1000).fillna(0).round(2)

    def z(s):
        sd = s.std(ddof=0)
        return (s - s.mean()) / (sd if sd else 1)

    idx = (z(df["houses_damaged"]) + z(df["damage_php_m"]) + z(df["persons_displaced"])) / 3
    span = idx.max() - idx.min()
    df["damage_index"] = ((idx - idx.min()) / (span if span else 1) * 100).round(1)
    df["severity"] = df.apply(_severity, axis=1)
    return df


# ------------------------------------------------------------------ map support
# Bunawan Brook centre point supplied by the researcher (8.1594 N, 126.0106 E).
BB_CENTER = (8.1594, 126.0106)

# PLACEHOLDER purok positions: small offsets around the centre point, used only
# so the map has something to draw. Replace them by editing puroks.csv with the
# real purok coordinates (columns: purok, lat, lon).
_DEFAULT_OFFSETS = {
    "Purok 1": (0.0030, -0.0030), "Purok 2": (0.0030, 0.0030), "Purok 3": (0.0000, -0.0045),
    "Purok 4": (0.0000, 0.0045), "Purok 5": (-0.0030, -0.0030), "Purok 6": (-0.0030, 0.0030),
}


def load_purok_coords(path="puroks.csv"):
    """Return a DataFrame with columns purok, lat, lon (file if present, else placeholders)."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    full = os.path.join(here, path)
    if os.path.exists(full):
        df = pd.read_csv(full)
        if {"purok", "lat", "lon"} <= set(df.columns):
            return df[["purok", "lat", "lon"]]
    return pd.DataFrame([{"purok": p, "lat": BB_CENTER[0] + dy, "lon": BB_CENTER[1] + dx}
                         for p, (dy, dx) in _DEFAULT_OFFSETS.items()])
