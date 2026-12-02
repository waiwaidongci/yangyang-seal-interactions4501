"""Generate the deterministic synthetic observation batch."""
import numpy as np


def observation(i, rng):
    dwell = rng.uniform(2, 8)
    humidity = rng.uniform(31, 70)
    stock = rng.uniform(100, 280)
    peel = 15 + 0.6 * (dwell - 5) + 0.022 * (stock - 190)
    peel += 0.18 * (dwell - 5) * (humidity - 50) - 0.004 * (humidity - 50) * (stock - 190)
    return {"dwell_s": dwell, "humidity": humidity, "stock_gsm": stock, "peel_n": max(0, peel + rng.normal(0, 0.34))}


def sample_rows():
    rng = np.random.default_rng(554)
    rows = []
    for i in range(180):
        measurements = observation(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value for key, value in measurements.items()}
        rows.append({"id": f"seal-in-{i + 1:03d}", **values})
    return rows
