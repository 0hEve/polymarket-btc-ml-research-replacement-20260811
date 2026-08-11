"""
analysis/validate_ptb_features.py — Feature validation script for PTB-related features.

Before adding ANY new features like binance_lead or btc_momentum_into_open,
this script checks their predictive value against market outcomes.

Usage:
    python -m NN_Poly_bot.analysis.validate_ptb_features

Reports:
    - Point-biserial correlation with market outcome
    - Predictive accuracy (binary, optimal threshold)
    - AUC
    - Only features with |corr| > 0.05 and AUC > 0.52 are worth adding
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from scipy import stats as scipy_stats
    from sklearn.metrics import roc_auc_score
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    print("[validate_ptb] WARNING: scipy/sklearn not available. Install for full analysis.")


def _get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_chainlink_prices(project_root: Path) -> dict:
    path = project_root / "logs" / "btc_5m_logs" / "chainlink_prices.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_market_summaries(project_root: Path) -> dict:
    path = project_root / "logs" / "btc_5m_logs" / "market_summaries.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {s["slug"]: s for s in data if "slug" in s}
    return {}


def _load_binance_ticks(ticks_dir: Path, slug: str) -> list[dict]:
    path = ticks_dir / f"{slug}.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("ticks", []) if isinstance(data, dict) else []
    except Exception:
        return []


def _compute_binance_vwap_at(ticks: list[dict], t_ms: int, window_ms: int = 5000) -> Optional[float]:
    """Compute VWAP from Binance ticks in [t_ms - window_ms, t_ms]."""
    in_range = [t for t in ticks if (t_ms - window_ms) <= t.get("t", 0) <= t_ms]
    if not in_range:
        return None
    prices = np.array([float(t.get("price", 0)) for t in in_range])
    vols = np.array([float(t.get("volume", 1)) for t in in_range])
    return float(np.average(prices, weights=vols)) if vols.sum() > 0 else float(prices.mean())


def _report_feature(name: str, values: np.ndarray, labels: np.ndarray) -> None:
    """Print correlation and AUC for a feature array vs binary labels."""
    if len(values) < 10:
        print(f"  {name}: insufficient data ({len(values)} samples)")
        return

    print(f"\n  Feature: {name}")
    print(f"    Samples: {len(values)}")
    print(f"    Mean: {values.mean():.4f}  Std: {values.std():.4f}")

    if _SKLEARN_AVAILABLE:
        corr, pval = scipy_stats.pointbiserialr(labels, values)
        print(f"    Point-biserial corr: {corr:.4f}  (p={pval:.4f})")

        try:
            auc = roc_auc_score(labels, values)
            print(f"    AUC: {auc:.4f}")
        except Exception:
            print(f"    AUC: N/A")

        # Accuracy at optimal threshold
        thresholds = np.percentile(values, np.arange(10, 91, 10))
        best_acc = 0.0
        best_thresh = 0.0
        for thresh in thresholds:
            preds = (values >= thresh).astype(float)
            acc = (preds == labels).mean()
            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh
        print(f"    Best accuracy: {best_acc:.4f} (at threshold {best_thresh:.4f})")

        # Recommendation
        if abs(corr) > 0.05 and auc > 0.52:
            print(f"    [PASS] Feature has predictive value -- consider adding to model")
        else:
            print(f"    [FAIL] Insufficient predictive value -- do NOT add to model")
    else:
        # Manual correlation
        corr = float(np.corrcoef(values, labels)[0, 1])
        print(f"    Pearson corr: {corr:.4f}")


def main() -> None:
    project_root = _get_project_root()
    chainlink_prices = _load_chainlink_prices(project_root)
    summaries = _load_market_summaries(project_root)
    ticks_dir = project_root / "logs" / "btc_5m_logs" / "Binance_5m_btcusd_ticks"
    full_ticks_dir = project_root / "logs" / "btc_5m_logs" / "full_ticks"

    if not chainlink_prices:
        print("[validate_ptb] No chainlink_prices.json found. Run scrape_historical_ptb.py first.")
        return
    if not summaries:
        print("[validate_ptb] No market_summaries.json found.")
        return

    print(f"[validate_ptb] Analyzing {len(chainlink_prices)} markets with PTB data...")

    # Collect features and labels
    binance_leads = []  # (binance_vwap_t0 - ptb) / ptb
    labels = []
    btc_delta_new = []  # new: (binance_vwap_step - ptb) / ptb at step 0

    slugs_sorted = sorted(chainlink_prices.keys(),
                          key=lambda s: int(s.split("-")[-1]) if s.split("-")[-1].isdigit() else 0)

    for slug in slugs_sorted:
        cl_data = chainlink_prices.get(slug, {})
        if not isinstance(cl_data, dict):
            continue
        ptb = cl_data.get("price_to_beat")
        if not ptb or ptb <= 0:
            continue

        # Get label from market summaries
        summary = summaries.get(slug)
        if not summary:
            continue
        winner = str(summary.get("winner", "")).lower()
        if winner == "yes":
            label = 1.0
        elif winner == "no":
            label = 0.0
        else:
            continue

        # Get Binance price at t=0
        btc_ticks = _load_binance_ticks(ticks_dir, slug)
        if not btc_ticks:
            continue

        binance_t0 = _compute_binance_vwap_at(btc_ticks, t_ms=5000, window_ms=5000)  # first 5 seconds
        if not binance_t0 or binance_t0 <= 0:
            continue

        # binance_lead = (Binance_at_t0 - PTB) / PTB
        lead = (binance_t0 - ptb) / ptb
        binance_leads.append(lead)
        labels.append(label)

        # corrected btc_delta at step 12 (1 min)
        binance_t60s = _compute_binance_vwap_at(btc_ticks, t_ms=60000, window_ms=5000)
        if binance_t60s and binance_t60s > 0:
            btc_delta_new.append((binance_t60s - ptb) / ptb)
        else:
            btc_delta_new.append(0.0)

    if not labels:
        print("[validate_ptb] No markets with both PTB and resolution data found.")
        return

    labels_arr = np.array(labels, dtype=np.float32)
    print(f"\n[validate_ptb] Analyzed {len(labels_arr)} markets")
    print(f"  YES rate: {labels_arr.mean():.3f}")

    print("\n=== FEATURE VALIDATION RESULTS ===")
    print("(|corr| > 0.05 AND AUC > 0.52 required to promote a feature)")

    _report_feature("binance_lead (Binance_t0 - PTB)/PTB",
                    np.array(binance_leads, dtype=np.float32), labels_arr)

    if btc_delta_new:
        _report_feature("btc_delta_corrected @ 60s (using PTB baseline)",
                        np.array(btc_delta_new, dtype=np.float32), labels_arr)

    # Distribution analysis
    print("\n=== DISTRIBUTION ANALYSIS ===")
    bl = np.array(binance_leads)
    print(f"  binance_lead: mean={bl.mean():.4f} std={bl.std():.4f} "
          f"p5={np.percentile(bl, 5):.4f} p95={np.percentile(bl, 95):.4f}")
    print(f"  (This represents the typical Binance-Chainlink divergence at market open)")
    print(f"  (Old btc_delta used THIS divergence as 'baseline error' -- now corrected)")


if __name__ == "__main__":
    main()
