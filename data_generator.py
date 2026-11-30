"""Realistic Indian residential real estate dataset generator and schema registry."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

CITY_PROFILES: Dict[str, Dict] = {
    "Mumbai": {
        "base_rate": 21500,  # INR per sq ft
        "localities": ["Bandra West", "Powai", "Andheri West", "Lower Parel", "Thane West"],
        "loc_mult": [1.55, 1.05, 1.15, 1.48, 0.72],
        "weight": 0.18,
    },
    "Bengaluru": {
        "base_rate": 9800,
        "localities": ["Indiranagar", "Whitefield", "Koramangala", "HSR Layout", "Electronic City"],
        "loc_mult": [1.38, 0.95, 1.32, 1.15, 0.72],
        "weight": 0.18,
    },
    "Delhi NCR": {
        "base_rate": 10600,
        "localities": ["South Extension", "Gurugram DLF", "Noida Sec 62", "Dwarka", "Greater Noida"],
        "loc_mult": [1.52, 1.28, 0.88, 0.96, 0.68],
        "weight": 0.16,
    },
    "Hyderabad": {
        "base_rate": 7900,
        "localities": ["Jubilee Hills", "Gachibowli", "HITEC City", "Kondapur", "Kompally"],
        "loc_mult": [1.45, 1.15, 1.12, 0.98, 0.72],
        "weight": 0.14,
    },
    "Pune": {
        "base_rate": 8100,
        "localities": ["Koregaon Park", "Baner", "Hinjewadi", "Kothrud", "Wakad"],
        "loc_mult": [1.42, 1.08, 0.88, 1.05, 0.85],
        "weight": 0.12,
    },
    "Chennai": {
        "base_rate": 7600,
        "localities": ["Adyar", "OMR", "Velachery", "Anna Nagar", "Tambaram"],
        "loc_mult": [1.38, 0.92, 0.98, 1.24, 0.70],
        "weight": 0.08,
    },
    "Kolkata": {
        "base_rate": 6400,
        "localities": ["Ballygunge", "Salt Lake", "New Town", "Alipore", "Rajarhat"],
        "loc_mult": [1.36, 1.12, 0.94, 1.48, 0.76],
        "weight": 0.07,
    },
    "Ahmedabad": {
        "base_rate": 5900,
        "localities": ["SG Highway", "Satellite", "Bopal", "Prahlad Nagar", "Gota"],
        "loc_mult": [1.18, 1.15, 0.86, 1.22, 0.74],
        "weight": 0.07,
    },
}

FURNISHING_MULT = {
    "Unfurnished": 0.93,
    "Semi-Furnished": 1.00,
    "Fully Furnished": 1.11,
}

PROPERTY_TYPE_MULT = {
    "Apartment": 1.00,
    "Independent House": 1.14,
    "Villa": 1.24,
    "Penthouse": 1.32,
}

DEFAULT_AMENITIES: List[str] = [
    "Swimming_Pool",
    "Gymnasium",
    "Gated_Security",
    "Power_Backup",
    "Clubhouse",
]

TARGET_COLUMN = "Price_Lakhs"


def generate_housing_dataset(
    n_rows: int = 1500,
    seed: int = 42,
    inject_anomalies: bool = True,
) -> pd.DataFrame:
    """Generate a realistic Indian residential real estate dataset.

    Includes controlled missing values, duplicates, and outliers when
    `inject_anomalies=True` so preprocessing pipelines demonstrate real impact.
    """
    rng = np.random.default_rng(seed)

    cities = list(CITY_PROFILES.keys())
    city_weights = np.array([CITY_PROFILES[c]["weight"] for c in cities])
    city_weights = city_weights / city_weights.sum()

    chosen_cities = rng.choice(cities, size=n_rows, p=city_weights)
    localities = []
    loc_multipliers = np.zeros(n_rows)
    base_rates = np.zeros(n_rows)

    for idx, city in enumerate(chosen_cities):
        prof = CITY_PROFILES[city]
        loc_idx = rng.integers(0, len(prof["localities"]))
        localities.append(prof["localities"][loc_idx])
        loc_multipliers[idx] = prof["loc_mult"][loc_idx]
        base_rates[idx] = prof["base_rate"]

    property_types = rng.choice(
        ["Apartment", "Independent House", "Villa", "Penthouse"],
        size=n_rows,
        p=[0.64, 0.16, 0.13, 0.07],
    )

    bhk = np.zeros(n_rows, dtype=int)
    area_sqft = np.zeros(n_rows, dtype=float)
    for idx, ptype in enumerate(property_types):
        if ptype == "Apartment":
            b = int(rng.choice([1, 2, 3, 4], p=[0.14, 0.44, 0.32, 0.10]))
            area = b * rng.uniform(430, 560) + rng.normal(120, 70)
        elif ptype == "Independent House":
            b = int(rng.choice([2, 3, 4, 5], p=[0.18, 0.42, 0.28, 0.12]))
            area = b * rng.uniform(520, 680) + rng.normal(180, 110)
        elif ptype == "Villa":
            b = int(rng.choice([3, 4, 5], p=[0.28, 0.48, 0.24]))
            area = b * rng.uniform(650, 860) + rng.normal(260, 140)
        else:  # Penthouse
            b = int(rng.choice([3, 4, 5], p=[0.30, 0.46, 0.24]))
            area = b * rng.uniform(680, 900) + rng.normal(300, 160)
        bhk[idx] = b
        area_sqft[idx] = float(np.clip(np.round(area, 0), 420, 6200))

    bathrooms = np.clip(bhk + rng.choice([0, 1], size=n_rows, p=[0.68, 0.32]), 1, 6)
    property_age = np.clip(np.round(rng.exponential(scale=6.2, size=n_rows), 1), 0.0, 35.0)
    distance_metro = np.clip(np.round(rng.gamma(shape=2.0, scale=1.45, size=n_rows), 2), 0.2, 16.0)
    floor_number = np.where(
        np.isin(property_types, ["Independent House", "Villa"]),
        rng.integers(0, 3, size=n_rows),
        rng.integers(1, 26, size=n_rows),
    )
    total_floors = np.where(
        np.isin(property_types, ["Independent House", "Villa"]),
        rng.integers(1, 4, size=n_rows),
        np.maximum(floor_number, rng.integers(4, 32, size=n_rows)),
    )
    parking_slots = np.clip(
        np.where(bhk >= 3, rng.choice([1, 2, 3], size=n_rows, p=[0.35, 0.52, 0.13]), rng.choice([0, 1, 2], size=n_rows, p=[0.18, 0.68, 0.14])),
        0,
        3,
    )
    furnishing = rng.choice(
        ["Unfurnished", "Semi-Furnished", "Fully Furnished"],
        size=n_rows,
        p=[0.28, 0.44, 0.28],
    )

    # Amenities correlated subtly with property tier
    tier_prob_boost = np.clip((area_sqft - 900) / 4500.0, -0.1, 0.35)
    amenities_data = {}
    base_probs = {
        "Swimming_Pool": 0.34,
        "Gymnasium": 0.56,
        "Gated_Security": 0.76,
        "Power_Backup": 0.80,
        "Clubhouse": 0.48,
    }
    for col, bp in base_probs.items():
        probs = np.clip(bp + tier_prob_boost, 0.08, 0.97)
        amenities_data[col] = rng.binomial(1, probs)

    # Price synthesis (INR Lakhs)
    furn_mult = np.array([FURNISHING_MULT[f] for f in furnishing])
    ptype_mult = np.array([PROPERTY_TYPE_MULT[p] for p in property_types])
    age_factor = np.exp(-0.014 * property_age)
    metro_factor = 1.0 - 0.017 * np.minimum(distance_metro, 10.0)
    floor_premium = 1.0 + 0.0025 * np.minimum(floor_number, 20)
    amenity_premium = (
        1.0
        + 0.045 * amenities_data["Swimming_Pool"]
        + 0.025 * amenities_data["Gymnasium"]
        + 0.030 * amenities_data["Gated_Security"]
        + 0.020 * amenities_data["Power_Backup"]
        + 0.032 * amenities_data["Clubhouse"]
        + 0.022 * parking_slots
    )

    raw_price_inr = (
        area_sqft
        * base_rates
        * loc_multipliers
        * furn_mult
        * ptype_mult
        * age_factor
        * metro_factor
        * floor_premium
        * amenity_premium
    )
    # Add realistic market noise (~5.5%)
    noise = rng.normal(1.0, 0.055, size=n_rows)
    price_lakhs = np.clip(np.round((raw_price_inr * noise) / 100000.0, 2), 18.0, 1450.0)

    df = pd.DataFrame(
        {
            "Property_ID": [f"PROP-{10001 + i}" for i in range(n_rows)],
            "City": chosen_cities,
            "Locality": localities,
            "Property_Type": property_types,
            "Area_SqFt": area_sqft,
            "BHK": bhk,
            "Bathrooms": bathrooms,
            "Property_Age_Years": property_age,
            "Distance_Metro_km": distance_metro,
            "Floor_Number": floor_number,
            "Total_Floors": total_floors,
            "Parking_Slots": parking_slots,
            "Furnishing_Status": furnishing,
            **amenities_data,
            TARGET_COLUMN: price_lakhs,
        }
    )

    if inject_anomalies:
        # Inject ~2.5% missing values across non-ID, non-target columns
        for col in ["Area_SqFt", "Property_Age_Years", "Distance_Metro_km", "Bathrooms", "Furnishing_Status"]:
            mask_idx = rng.choice(df.index, size=max(8, int(0.022 * n_rows)), replace=False)
            df.loc[mask_idx, col] = np.nan

        # Inject ~1.5% realistic outliers in Area_SqFt and Price_Lakhs
        outlier_idx = rng.choice(df.index, size=max(8, int(0.012 * n_rows)), replace=False)
        df.loc[outlier_idx[: len(outlier_idx) // 2], "Area_SqFt"] *= 1.95
        df.loc[outlier_idx[len(outlier_idx) // 2 :], TARGET_COLUMN] *= 2.10

        # Append exact duplicates (~1.2%)
        dup_count = max(10, int(0.012 * n_rows))
        dup_rows = df.sample(n=dup_count, random_state=seed)
        df = pd.concat([df, dup_rows], ignore_index=True)

    return df


def save_default_dataset(path: Path) -> pd.DataFrame:
    """Create and persist the default dataset if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_housing_dataset(n_rows=1500, seed=42, inject_anomalies=True)
    df.to_csv(path, index=False)
    return df


def load_or_create_dataset(path: Path) -> pd.DataFrame:
    """Load `housing.csv` from disk or generate it on first launch."""
    if path.exists():
        return pd.read_csv(path)
    return save_default_dataset(path)
