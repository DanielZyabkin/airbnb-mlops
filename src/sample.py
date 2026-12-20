"""Небольшой воспроизводимый набор для автономной проверки."""
import numpy as np
import pandas as pd

from src.data import SNAPSHOT_DATES


def sample_listings(n=120):
    rng = np.random.default_rng(42)
    rows = []
    for month, date in enumerate(SNAPSHOT_DATES):
        for i in range(n):
            guests = int(rng.integers(1, 7))
            entire = guests > 2 or rng.random() < 0.4
            district = rng.choice(["Camden", "Brent", "Westminster"])
            rows.append(dict(
                listing_id=str(i), snapshot_date=date, latitude=51.51,
                longitude=-0.12, accommodates=guests, beds=guests,
                bedrooms=(guests + 1) // 2, bathrooms=1, minimum_nights=2,
                neighbourhood_cleansed=district, property_type="Flat",
                room_type="Entire home/apt" if entire else "Private room",
                price=round(35 + 19 * guests + 45 * entire + 8 * month
                            + 30 * (district == "Westminster") + rng.normal(0, 10), 2),
            ))
    return pd.DataFrame(rows)
