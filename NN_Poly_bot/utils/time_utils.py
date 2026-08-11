from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def to_utc_timestamp(dt: datetime) -> float:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def ensure_datetime_index(df: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    if column in df.columns:
        df = df.copy()
        df[column] = pd.to_datetime(df[column], utc=True, errors="coerce")
        df = df.set_index(column).sort_index()
    return df
