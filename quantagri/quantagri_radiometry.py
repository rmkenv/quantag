"""
Which stored rows still carry the 2022 Sentinel-2 reflectance offset.

Version 1 of this pipeline did not remove the +1000 offset ESA introduced on
25 January 2022. Rows it wrote for February 2022 onwards understate NDVI by
roughly 0.2. Earlier rows are fine and stay usable.

Never compare an affected row with an unaffected one.
"""
import pandas as pd


def is_offset_affected(df: pd.DataFrame) -> pd.Series:
    """Needs `year` and `month`. `pipeline_version` is optional."""
    version = df["pipeline_version"] if "pipeline_version" in df else pd.Series(1, index=df.index)
    fixed   = pd.to_numeric(version, errors="coerce").fillna(1) >= 2
    after   = (df["year"] * 12 + df["month"]) >= (2022 * 12 + 2)
    return after & ~fixed
