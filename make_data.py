"""Generate a synthetic P&C claims payment dataset (no real data)."""
import numpy as np
import pandas as pd

def make_claims(n_years=10, seed=7):
    rng = np.random.default_rng(seed)
    pattern = np.array([0.38, 0.24, 0.13, 0.09, 0.06, 0.04, 0.03, 0.015, 0.01, 0.005])
    rows = []
    first = 2016
    for i in range(n_years):
        ay = first + i
        exposure = 1000 * (1.04 ** i)
        ult = exposure * 0.65 * rng.lognormal(0, 0.08) * 1000
        for d in range(1, n_years - i + 1):
            paid = ult * pattern[d - 1] * rng.lognormal(0, 0.10)
            rows.append({"accident_year": ay, "dev_year": d, "paid": round(paid, 2),
                         "premium": round(exposure * 1000, 2)})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = make_claims()
    df.to_csv("claims.csv", index=False)
    print(df.head(), len(df))
