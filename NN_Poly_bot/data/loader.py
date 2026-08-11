from __future__ import annotations

import json
from json import JSONDecodeError
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from NN_Poly_bot.config.env import Config


def _iter_json_files(directory: Path, max_files: int | None = None) -> Iterable[Path]:
    files = sorted(directory.glob("*.json"))
    if max_files is not None:
        files = files[:max_files]
    return files


def _slug_from_path(path: Path) -> str:
    """e.g. btc-updown-5m-1771777800_FULL.json -> btc-updown-5m-1771777800"""
    return path.stem.replace("_FULL", "")


def load_full_ticks(config: Config, allowed_slugs: set[str] | None = None) -> pd.DataFrame:
    """
    Load historical full tick files into a single DataFrame.
    Each row is tagged with market_slug (from filename or file content) so resolution can be attached later.

    Memory-optimised: builds a DataFrame per JSON file and discards raw dicts
    immediately, then concatenates all per-file frames at the end.

    allowed_slugs: if provided, only load files whose slug is in this set.
                   Used with ob_only=True to skip the ~800 tick files that pre-date OB data.
    """
    ticks_dir = config.full_ticks_dir
    max_files = config.raw.get("data", {}).get("max_files")

    dfs: List[pd.DataFrame] = []
    files = _iter_json_files(ticks_dir, max_files=max_files)
    n_files = len(files)
    total_records = 0
    skipped_no_ob = 0
    for idx, path in enumerate(files, start=1):
        slug = _slug_from_path(path)

        # Skip this tick file if we only want OB-period markets
        if allowed_slugs is not None and slug not in allowed_slugs:
            skipped_no_ob += 1
            continue

        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (JSONDecodeError, OSError):
            print(f"[load_full_ticks] Skipping invalid JSON file: {path}")
            continue

        file_records: List[dict] = []
        if isinstance(data, list):
            for r in data:
                if isinstance(r, dict):
                    r = {**r, "market_slug": slug}
                file_records.append(r)
        elif isinstance(data, dict):
            file_slug = data.get("slug", slug)
            for value in data.values():
                if isinstance(value, list):
                    for r in value:
                        if isinstance(r, dict):
                            r = {**r, "market_slug": file_slug}
                        file_records.append(r)
                    break

        if file_records:
            dfs.append(pd.DataFrame.from_records(file_records))
            total_records += len(file_records)

        if idx % 10 == 0 or idx == n_files:
            suffix = f" (skipped {skipped_no_ob} non-OB)" if skipped_no_ob else ""
            print(
                f"[load_full_ticks] Processed {idx}/{n_files} files, "
                f"{total_records} records so far.{suffix}",
                flush=True,
            )

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    del dfs

    # Normalize timestamp column name and type (global time for merge_asof with books)
    if "timestamp" not in df.columns and "t" in df.columns and "market_slug" in df.columns:
        # Per-market t is often ms from market start; slug ends with Unix start time (e.g. btc-updown-5m-1771777800)
        def _market_start_sec(slug: str) -> int | None:
            try:
                return int(str(slug).split("-")[-1])
            except (ValueError, IndexError):
                return None

        start_sec = df["market_slug"].map(_market_start_sec)
        t = df["t"].astype(float)
        # t is milliseconds from market start (may be negative for pre-market ticks).
        # Slug timestamp is the market START in Unix seconds.
        # Fix: use t.max() < 1e7 only (don't require t.min() >= 0 — pre-market ticks are negative).
        if t.max() < 1e7:
            start_ms = start_sec.astype(float).fillna(0) * 1000
            global_ms = (start_ms + t).astype("int64")
            df["timestamp"] = pd.to_datetime(global_ms, unit="ms", errors="coerce")
        else:
            df["timestamp"] = pd.to_datetime(t, unit="s", errors="coerce")
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
    elif "t" in df.columns:
        t = df["t"]
        if t.max() < 1e10 and t.max() > 1e6:
            df["timestamp"] = pd.to_datetime(t, unit="ms", errors="coerce")
        else:
            df["timestamp"] = pd.to_datetime(t, unit="s", errors="coerce")

    # Normalize price column for yes side
    if "p_yes" in df.columns and "implied_prob" not in df.columns:
        df["implied_prob"] = df["p_yes"]
    if "implied_prob" in df.columns and "price" not in df.columns:
        df["price"] = df["implied_prob"]

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp")
    return df


def load_market_summaries(config: Config) -> List[dict]:
    """Load market_summaries.json from data_root. Returns list of {slug, winner, ...}."""
    path = config.data_root / "market_summaries.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def resolution_yes_from_last_tick(
    ticks_dir: Path,
    slug: str,
    price_col: str = "p_yes",
    threshold: float = 0.9,
) -> float | None:
    """
    Infer resolution from last tick in market's full_ticks file: above threshold => YES won (1.0).
    Returns None if file missing/invalid.
    """
    path = ticks_dir / f"{slug}_FULL.json"
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (JSONDecodeError, OSError):
        return None
    ticks_list = data.get("ticks", data) if isinstance(data, dict) else data
    if not isinstance(ticks_list, list) or not ticks_list:
        return None
    for x in reversed(ticks_list):
        if isinstance(x, dict) and price_col in x:
            try:
                p = float(x[price_col])
                return 1.0 if p >= threshold else 0.0
            except (TypeError, ValueError):
                return None
    return None


def attach_resolution_outcomes(
    ticks: pd.DataFrame,
    config: Config,
    threshold_last_tick: float = 0.9,
) -> pd.DataFrame:
    """
    Add resolution_yes (1.0 = YES won, 0.0 = NO won) to ticks using market_summaries.json.
    For markets not in summaries, infer from last tick in full_ticks file if price >= threshold_last_tick => YES.
    Drops rows whose market has no resolution (optional; here we keep and set NaN).
    """
    if "market_slug" not in ticks.columns:
        ticks = ticks.copy()
        ticks["resolution_yes"] = float("nan")
        return ticks

    # 1) Load explicit resolutions from market_summaries.json (fast, single file).
    summaries = load_market_summaries(config)
    slug_to_winner: dict[str, str] = {}
    for s in summaries:
        if isinstance(s, dict) and "slug" in s and "winner" in s:
            w = str(s["winner"]).strip().lower()
            slug_to_winner[str(s["slug"])] = "Yes" if w == "yes" else "No"

    # 2) For markets not in summaries, infer resolution from the last tick that we
    # already have in memory, instead of re-reading *_FULL.json from disk.
    price_col = None
    if "p_yes" in ticks.columns:
        price_col = "p_yes"
    elif "price" in ticks.columns:
        price_col = "price"

    last_price_by_slug: dict[str, float] = {}
    if price_col is not None:
        # Ensure ticks are ordered by time so groupby().last() gives the true final tick.
        sort_cols = ["market_slug"]
        if "timestamp" in ticks.columns:
            sort_cols.append("timestamp")
        ticks_sorted = ticks.sort_values(sort_cols)
        last_price_by_slug = (
            ticks_sorted.groupby("market_slug")[price_col].last().astype(float).to_dict()
        )

    def resolve(slug: str) -> float | None:
        winner = slug_to_winner.get(slug)
        if winner is not None:
            return 1.0 if winner.lower() == "yes" else 0.0
        p = last_price_by_slug.get(slug)
        if p is None:
            return None
        try:
            return 1.0 if float(p) >= threshold_last_tick else 0.0
        except (TypeError, ValueError):
            return None

    out = ticks.copy()
    out["resolution_yes"] = out["market_slug"].map(resolve)
    return out


def load_order_books(config: Config) -> pd.DataFrame:
    books_dir = config.order_books_dir
    max_files = config.raw.get("data", {}).get("max_files")
    dfs: List[pd.DataFrame] = []
    files = _iter_json_files(books_dir, max_files=max_files)
    n_files = len(files)
    total_records = 0

    for idx, path in enumerate(files, start=1):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (JSONDecodeError, OSError):
            print(f"[load_order_books] Skipping invalid JSON file: {path}")
            continue

        file_records: List[dict] = []
        # Extract slug + start timestamp from file content or filename
        if isinstance(data, dict):
            slug = data.get("slug", path.stem.replace("_OB", ""))
            try:
                start_ts_sec = int(slug.split("-")[-1])
            except (ValueError, IndexError):
                start_ts_sec = 0

            for rec in data.get("order_books", []):
                if isinstance(rec, dict):
                    rec = {**rec, "market_slug": slug, "_start_ts_sec": start_ts_sec}
                file_records.append(rec)
        elif isinstance(data, list):
            file_records.extend(data)

        if file_records:
            dfs.append(pd.DataFrame.from_records(file_records))
            total_records += len(file_records)

        if idx % 10 == 0 or idx == n_files:
            print(f"[load_order_books] Processed {idx}/{n_files} files, {total_records} records", flush=True)

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    del dfs

    # Convert t (milliseconds from market start) + start_ts to real Unix timestamp.
    # Both tick and OB t values are in ms; OB _start_ts_sec is in seconds.
    if "_start_ts_sec" in df.columns and "t" in df.columns:
        global_sec = df["_start_ts_sec"].astype(float) + df["t"].astype(float) / 1000.0
        df["timestamp"] = pd.to_datetime(global_sec, unit="s", errors="coerce")
        df = df.drop(columns=["_start_ts_sec"])
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

    # ... rest of OB feature extraction (yes_bids, yes_asks) unchanged ...

    # Derive order-book features from yes side — L1, depth, and multi-level.
    if "yes_bids" in df.columns:
        df["yes_bids"] = df["yes_bids"].apply(lambda x: x or [])
        df["best_bid_price"] = df["yes_bids"].apply(
            lambda levels: float(levels[0][0]) if levels else float("nan")
        )
        df["bid_size_1"] = df["yes_bids"].apply(
            lambda levels: float(levels[0][1]) if levels else 0.0
        )
        df["total_bid_depth"] = df["yes_bids"].apply(
            lambda levels: sum(float(l[1]) for l in levels) if levels else 0.0
        )
        df["bid_depth_3"] = df["yes_bids"].apply(
            lambda levels: sum(float(l[1]) for l in levels[:3]) if levels else 0.0
        )
    if "yes_asks" in df.columns:
        df["yes_asks"] = df["yes_asks"].apply(lambda x: x or [])
        df["best_ask_price"] = df["yes_asks"].apply(
            lambda levels: float(levels[0][0]) if levels else float("nan")
        )
        df["ask_size_1"] = df["yes_asks"].apply(
            lambda levels: float(levels[0][1]) if levels else 0.0
        )
        df["total_ask_depth"] = df["yes_asks"].apply(
            lambda levels: sum(float(l[1]) for l in levels) if levels else 0.0
        )
        df["ask_depth_3"] = df["yes_asks"].apply(
            lambda levels: sum(float(l[1]) for l in levels[:3]) if levels else 0.0
        )

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp")
    return df


def load_binance_ticks_for_slug(config: Config, slug: str) -> list[dict]:
    """Load a single Binance tick file for `slug`. Returns list of {t, price, volume, is_sell}."""
    binance_dir = config.binance_ticks_dir
    path = binance_dir / f"{slug}.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("ticks", []) if isinstance(data, dict) else []
    except (JSONDecodeError, OSError):
        return []


def get_complete_market_slugs(config: Config, require_binance_ob: bool = False) -> list[str]:
    """
    Returns sorted list of slugs that have all required data sources and pass completeness.
    Filters:
      - Must exist in: full_ticks/ (*_FULL.json), order_books/ (*_OB.json),
        Binance_5m_btcusd_ticks/ (*.json)
      - Last poly tick t > completeness_min_last_t_ms (default 270,000ms)
      - Last Binance tick t > completeness_min_last_t_ms
      - OB file existence alone is sufficient (no completeness check for OB)
      - Binance OB is intentionally excluded from completeness requirements.
      - require_binance_ob is deprecated and ignored.
    """
    min_t = int(config.raw.get("data", {}).get("completeness_min_last_t_ms", 270000))
    poly_dir = config.full_ticks_dir
    ob_dir = config.order_books_dir
    binance_dir = config.binance_ticks_dir

    poly_slugs = {p.stem.replace("_FULL", "") for p in poly_dir.glob("*_FULL.json")}
    ob_slugs = {p.stem.replace("_OB", "") for p in ob_dir.glob("*_OB.json")}
    binance_slugs = {p.stem for p in binance_dir.glob("*.json")}

    candidates = sorted(poly_slugs & ob_slugs & binance_slugs)

    complete = []
    for slug in candidates:
        # Check poly completeness (read last tick only)
        poly_path = poly_dir / f"{slug}_FULL.json"
        try:
            with poly_path.open("r", encoding="utf-8") as f:
                pd_data = json.load(f)
            ticks = pd_data.get("ticks", []) if isinstance(pd_data, dict) else pd_data
            if not ticks or not isinstance(ticks[-1], dict) or ticks[-1].get("t", 0) < min_t:
                continue
        except Exception:
            continue
        # Check Binance completeness
        bin_path = binance_dir / f"{slug}.json"
        try:
            with bin_path.open("r", encoding="utf-8") as f:
                bd = json.load(f)
            bticks = bd.get("ticks", []) if isinstance(bd, dict) else []
            if not bticks or not isinstance(bticks[-1], dict) or bticks[-1].get("t", 0) < min_t:
                continue
        except Exception:
            continue
        complete.append(slug)

    return complete


def load_chainlink_prices(config: Config) -> dict:
    """Load chainlink_prices.json. Returns {slug: {price_to_beat, chainlink_close, source}}."""
    path = config.chainlink_prices_path
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (JSONDecodeError, OSError):
        return {}


def align_ticks_and_books(
    ticks: pd.DataFrame,
    books: pd.DataFrame,
    on: str = "timestamp",
    how: str = "left",
) -> pd.DataFrame:
    """
    Align tick and order book dataframes on a common time axis.

    Uses ``merge_asof`` with ``by="market_slug"`` so order-book snapshots are
    only matched to ticks from the **same** market (prevents cross-market OB
    contamination).

    ``how="left"`` (default) keeps all ticks even when no order book data
    exists for a market.  OB feature columns will be NaN for those rows and
    should be filled with 0.0 downstream.
    """
    if ticks.empty:
        return ticks.copy()
    if books.empty:
        # No OB data at all — return ticks as-is (left join with empty right)
        return ticks.copy()

    # Determine whether we can use a per-market by-key
    has_slug_ticks = "market_slug" in ticks.columns
    has_slug_books = "market_slug" in books.columns
    by_key = "market_slug" if (has_slug_ticks and has_slug_books) else None

    # Normalize timestamp dtype to avoid merge_asof dtype mismatch
    # (ticks may be datetime64[ms], OB may be datetime64[ns] depending on how pd.to_datetime was called)
    if on in ticks.columns and on in books.columns:
        ticks = ticks.copy()
        books = books.copy()
        ticks[on] = ticks[on].astype("datetime64[us]")
        books[on] = books[on].astype("datetime64[us]")

    merged = pd.merge_asof(
        ticks.sort_values(on),
        books.sort_values(on),
        on=on,
        by=by_key,
        direction="backward",
    )

    # For backward compat with how="inner": drop rows that didn't match any book
    if how == "inner":
        # If books contributed columns, rows without a match will have NaN in
        # book-only columns.  Detect by checking a book-only column.
        book_only_cols = [c for c in books.columns if c not in ticks.columns and c != on]
        if book_only_cols:
            merged = merged.dropna(subset=[book_only_cols[0]]).reset_index(drop=True)

    # Ensure a canonical 'market_slug' column survives the merge. Depending on
    # whether both inputs contain 'market_slug', pandas may suffix them as
    # 'market_slug_x' / 'market_slug_y'. Downstream preprocessing and labeling
    # code expects a plain 'market_slug' column.
    if "market_slug" not in merged.columns:
        slug_cols = [c for c in merged.columns if c.startswith("market_slug")]
        if slug_cols:
            merged["market_slug"] = merged[slug_cols[0]]

    return merged
