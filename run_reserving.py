"""Monthly/quarterly reserving run: validate -> fit -> monitor -> report."""
import pandas as pd
from make_data import make_claims
from reserving import (build_triangle, validate_triangle, chain_ladder, bornhuetter_ferguson,
                       mack_se, actual_vs_expected, backtest)

claims = make_claims()
tri = build_triangle(claims)
issues = validate_triangle(tri)
print("Data checks:", issues or "all passed")

cl = chain_ladder(tri)
cl["mack_se"] = mack_se(tri)
cl["cv"] = cl["mack_se"] / cl["ibnr"].where(cl["ibnr"] > 0)
premium = claims.groupby("accident_year")["premium"].first()
bf = bornhuetter_ferguson(tri, premium, elr=0.65)

summary = pd.DataFrame({"latest": cl["latest"], "CL_ibnr": cl["ibnr"], "BF_ibnr": bf["ibnr"],
                        "mack_se": cl["mack_se"]}).round(0)
print(summary)
print("Total CL reserve: {:,.0f}  (Mack SE {:,.0f})".format(cl["ibnr"].sum(), (cl["mack_se"]**2).sum()**0.5))

prev = build_triangle(claims[claims.accident_year + claims.dev_year - 1 <= claims.accident_year.max() - 1])
ave = actual_vs_expected(prev, tri)
print("\nActual vs expected on latest diagonal:\n", ave.round(3))
print("\nBacktest (1 diagonal held out):", backtest(tri, 1))
summary.to_csv("reserve_summary.csv")
