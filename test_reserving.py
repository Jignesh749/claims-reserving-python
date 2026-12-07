import numpy as np
import pandas as pd
from make_data import make_claims
from reserving import (build_triangle, validate_triangle, chain_ladder, ldf_volume_weighted,
                       mack_se, backtest, actual_vs_expected)

def tri():
    return build_triangle(make_claims())

def test_triangle_shape_and_checks():
    t = tri()
    assert t.shape == (10, 10)
    assert validate_triangle(t) == []
    assert t.iloc[-1].notna().sum() == 1

def test_ldfs_above_one():
    f = ldf_volume_weighted(tri())
    assert (f > 1).all()

def test_known_small_triangle():
    t = pd.DataFrame({1: [100.0, 110.0], 2: [150.0, np.nan]}, index=[2020, 2021])
    cl = chain_ladder(t)
    assert abs(cl.loc[2021, "ultimate"] - 165.0) < 1e-9
    assert abs(cl.loc[2020, "ibnr"]) < 1e-9

def test_mack_se_positive_for_open_years():
    t = tri()
    se = mack_se(t)
    assert se.iloc[0] == 0
    assert (se.iloc[1:] > 0).all()

def test_backtest_reasonable():
    r = backtest(tri(), 1)
    assert r["cells"] == 8
    assert r["mape"] < 0.25

def test_validation_flags_decrease():
    t = pd.DataFrame({1: [100.0, 90.0], 2: [80.0, np.nan]}, index=[2020, 2021])
    assert any("decreases" in m for m in validate_triangle(t))
