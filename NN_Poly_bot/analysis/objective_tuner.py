from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import json
import random
import time

from NN_Poly_bot.backtesting.backtester import run_backtest
from NN_Poly_bot.config.env import Config, load_config
from NN_Poly_bot.core.symmetry import resolve_symmetric_trading_params
from NN_Poly_bot.data.loader import get_complete_market_slugs


@dataclass
class TrialResult:
    trial: int
    params: dict
    score: float
    passed_gate: bool
    n_trades: int
    trades_per_market: float
    profit_factor: float
    sharpe: float
    avg_market_investment_fraction: float
    total_return: float
    max_drawdown: float


def _clone_cfg(base: Config) -> Config:
    return Config(raw=deepcopy(base.raw))


def _sample_param(rng: random.Random, key: str, bounds):
    if not isinstance(bounds, list) or len(bounds) != 2:
        return bounds
    lo, hi = bounds
    if isinstance(lo, int) and isinstance(hi, int):
        return int(rng.randint(lo, hi))
    return float(rng.uniform(float(lo), float(hi)))


def _set_cfg_value(cfg: Config, key: str, value):
    cfg.raw.setdefault("backtest", {})[key] = value
    if key == "edge_threshold":
        # Maintain strict symmetric contract.
        cfg.raw["backtest"]["long_edge_threshold"] = value
        cfg.raw["backtest"]["short_edge_threshold"] = value
    if key == "entropy_threshold":
        # Maintain strict symmetric contract.
        cfg.raw["backtest"]["long_entropy_threshold"] = value
    if key in (
        "max_trades_per_market",
        "max_position_fraction",
        "per_trade_position_fraction",
        "min_trade_position_fraction",
        "edge_threshold",
        "max_divergence_threshold",
        "entropy_threshold",
        "consensus_margin",
        "symmetric_zone_min",
        "symmetric_zone_max",
        "max_eval_tick_fraction",
        "kelly_fraction",
    ):
        cfg.raw.setdefault("live", {})[key] = value


def _score_trial(summary, gates: dict) -> tuple[float, bool]:
    pf = float(summary.profit_factor)
    sh = float(summary.sharpe)
    tpm = float(summary.trades_per_market)
    n_trades = int(summary.n_trades)
    avg_inv = float(summary.avg_market_investment_fraction)
    ret = float(summary.total_return)
    dd = abs(float(summary.max_drawdown))

    min_pf = float(gates.get("min_profit_factor", 2.0))
    min_sh = float(gates.get("min_sharpe", 1.5))
    min_tpm = float(gates.get("min_trades_per_market", 1.0 / 6.0))
    min_nt = int(gates.get("min_total_trades", 40))
    min_avg_inv = float(gates.get("min_avg_market_investment_fraction", 0.07))
    max_avg_inv = float(gates.get("max_avg_market_investment_fraction", 0.10))

    pass_pf = pf >= min_pf
    pass_sh = sh >= min_sh
    pass_tpm = tpm >= min_tpm
    pass_nt = n_trades >= min_nt
    pass_inv = min_avg_inv <= avg_inv <= max_avg_inv
    passed = pass_pf and pass_sh and pass_tpm and pass_nt and pass_inv

    pf_term = min(pf / max(min_pf, 1e-6), 1.5)
    sh_term = min(sh / max(min_sh, 1e-6), 1.5)
    tpm_term = min(tpm / max(min_tpm, 1e-6), 1.5)
    nt_term = min(n_trades / max(min_nt, 1), 1.5)

    if avg_inv < min_avg_inv:
        inv_term = max(0.0, avg_inv / max(min_avg_inv, 1e-6))
    elif avg_inv > max_avg_inv:
        inv_term = max(0.0, max_avg_inv / max(avg_inv, 1e-6))
    else:
        inv_term = 1.0

    # Reward objective alignment, then realized return, penalize deep drawdown.
    score = (
        2.8 * pf_term
        + 2.2 * sh_term
        + 1.8 * tpm_term
        + 1.2 * nt_term
        + 1.6 * inv_term
        + 2.0 * max(ret, -0.25)
        - 1.5 * dd
    )
    if passed:
        score += 3.0
    return float(score), bool(passed)


def run_objective_tuner(
    n_trials: int = 100,
    tune_markets: int = 220,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    base_cfg = load_config()
    resolve_symmetric_trading_params(base_cfg, strict=True)
    bt_cfg = base_cfg.raw.get("backtest", {})
    bounds = bt_cfg.get("tuning_bounds", {})
    gates = bt_cfg.get("objective_gates", {})
    if not bounds:
        raise RuntimeError("backtest.tuning_bounds missing from config.")

    all_slugs = get_complete_market_slugs(base_cfg)
    if not all_slugs:
        raise RuntimeError("No complete markets found for tuning.")
    if tune_markets != 500:
        print(f"[tuner] tune_markets={tune_markets} ignored; using rotating consecutive windows from backtester config.")
    window_size = int(base_cfg.raw.get("backtest", {}).get("backtest_window_size", 500))

    print(
        f"[tuner] Trials={n_trials} | universe={len(all_slugs)} | window_size={window_size} "
        f"| gate PF>={gates.get('min_profit_factor', 0)} "
        f"Sharpe>={gates.get('min_sharpe', 0)} "
        f"TPM>={gates.get('min_trades_per_market', 0)}"
    )

    def _apply_constraints(cfg: Config) -> None:
        bt = cfg.raw.setdefault("backtest", {})
        zmin = float(bt.get("symmetric_zone_min", 0.30))
        zmax = float(bt.get("symmetric_zone_max", 0.70))
        if zmin >= zmax:
            zmin, zmax = min(zmin, zmax), max(zmin, zmax)
            if zmin == zmax:
                zmax = min(1.0, zmin + 0.05)
            bt["symmetric_zone_min"] = zmin
            bt["symmetric_zone_max"] = zmax
        per_trade = float(bt.get("per_trade_position_fraction", 0.03))
        min_trade = float(bt.get("min_trade_position_fraction", 0.0))
        if min_trade > per_trade:
            bt["min_trade_position_fraction"] = per_trade

    trials: list[TrialResult] = []
    best: TrialResult | None = None
    start = time.time()
    for i in range(1, n_trials + 1):
        cfg_i = _clone_cfg(base_cfg)
        sampled: dict = {}
        for k, v in bounds.items():
            sv = _sample_param(rng, k, v)
            sampled[k] = sv
            _set_cfg_value(cfg_i, k, sv)
        _apply_constraints(cfg_i)
        cfg_i.raw.setdefault("backtest", {})["backtest_window_size"] = window_size
        cfg_i.raw.setdefault("backtest", {})["rotate_backtest_windows"] = True

        try:
            res_i = run_backtest(cfg_i, quiet=True)
            s = res_i.summary
            score, passed = _score_trial(s, gates)
            tr = TrialResult(
                trial=i,
                params=sampled,
                score=score,
                passed_gate=passed,
                n_trades=int(s.n_trades),
                trades_per_market=float(s.trades_per_market),
                profit_factor=float(s.profit_factor),
                sharpe=float(s.sharpe),
                avg_market_investment_fraction=float(s.avg_market_investment_fraction),
                total_return=float(s.total_return),
                max_drawdown=float(s.max_drawdown),
            )
        except Exception as exc:
            tr = TrialResult(
                trial=i,
                params=sampled,
                score=-1e9,
                passed_gate=False,
                n_trades=0,
                trades_per_market=0.0,
                profit_factor=0.0,
                sharpe=0.0,
                avg_market_investment_fraction=0.0,
                total_return=0.0,
                max_drawdown=0.0,
            )
            print(f"[tuner] {i:02d}/{n_trials} ERROR: {exc}")
            trials.append(tr)
            continue
        trials.append(tr)
        if best is None or tr.score > best.score:
            best = tr

        print(
            f"[tuner] {i:02d}/{n_trials} score={tr.score:.3f} "
            f"PF={tr.profit_factor:.2f} Sh={tr.sharpe:.3f} "
            f"TPM={tr.trades_per_market:.3f} AvgInv={tr.avg_market_investment_fraction:.3f} "
            f"Trades={tr.n_trades} {'PASS' if tr.passed_gate else 'FAIL'}"
        )

    if best is None:
        raise RuntimeError("No successful tuning trials completed.")
    print(
        f"[tuner] Best on tune set: trial={best.trial} score={best.score:.3f} "
        f"PF={best.profit_factor:.2f} Sh={best.sharpe:.3f} "
        f"TPM={best.trades_per_market:.3f} AvgInv={best.avg_market_investment_fraction:.3f}"
    )

    # Evaluate best candidate on full market universe.
    cfg_best = _clone_cfg(base_cfg)
    for k, v in best.params.items():
        _set_cfg_value(cfg_best, k, v)
    _apply_constraints(cfg_best)
    cfg_best.raw.setdefault("backtest", {})["backtest_window_size"] = window_size
    cfg_best.raw.setdefault("backtest", {})["rotate_backtest_windows"] = True
    try:
        full_res = run_backtest(cfg_best, quiet=True)
        full_s = full_res.summary
        full_score, full_pass = _score_trial(full_s, gates)
    except Exception as exc:
        print(f"[tuner] Full-set eval failed: {exc}")
        class _EmptySummary:
            profit_factor = 0.0
            sharpe = 0.0
            trades_per_market = 0.0
            n_trades = 0
            avg_market_investment_fraction = 0.0
            total_return = 0.0
            max_drawdown = 0.0
        full_s = _EmptySummary()
        full_score = -1e9
        full_pass = False

    payload = {
        "seed": seed,
        "n_trials": n_trials,
        "tune_markets": int(window_size),
        "universe_markets": int(len(all_slugs)),
        "elapsed_seconds": time.time() - start,
        "best_trial": {
            "trial": best.trial,
            "score": best.score,
            "passed_gate": best.passed_gate,
            "params": best.params,
            "metrics": {
                "profit_factor": best.profit_factor,
                "sharpe": best.sharpe,
                "trades_per_market": best.trades_per_market,
                "n_trades": best.n_trades,
                "avg_market_investment_fraction": best.avg_market_investment_fraction,
                "total_return": best.total_return,
                "max_drawdown": best.max_drawdown,
            },
        },
        "full_eval": {
            "score": full_score,
            "passed_gate": full_pass,
            "metrics": {
                "profit_factor": float(full_s.profit_factor),
                "sharpe": float(full_s.sharpe),
                "trades_per_market": float(full_s.trades_per_market),
                "n_trades": int(full_s.n_trades),
                "avg_market_investment_fraction": float(full_s.avg_market_investment_fraction),
                "total_return": float(full_s.total_return),
                "max_drawdown": float(full_s.max_drawdown),
            },
            "params": best.params,
        },
        "trials": [t.__dict__ for t in trials],
    }

    out_path = base_cfg.artifacts_root / "objective_tuning_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[tuner] Saved results: {out_path}")
    return payload


if __name__ == "__main__":
    run_objective_tuner()
