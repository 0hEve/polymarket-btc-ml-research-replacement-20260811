export interface PositionRecord {
  ts: number;
  value: number;
  invested: number;
}

export interface BtcRecord {
  ts: number;
  price: number;
}

export interface OpenPosition {
  direction: "LONG" | "SHORT";
  yes_shares: number;
  no_shares: number;
  invested: number;
  current_value: number;
  entry_price: number;
  current_price: number;
  pnl: number;
  pnl_pct: number;
}

export interface CurrentMarket {
  slug: string;
  title: string;
  end_ts: number | null;
  yes_price: number;
  btc_price: number | null;
  btc_entry_price: number | null;
  position_history: PositionRecord[];
  btc_history: BtcRecord[];
  open_positions: OpenPosition[];
}

export interface SessionStats {
  n_trades: number;
  n_wins: number;
  n_losses: number;
  profit_factor: number;
  drawdown_pct: number;
  tick_count: number;
}

export interface BotState {
  bot_id: string;
  mode: "paper" | "live";
  label: string;
  started_at: number;
  last_updated: number;
  balance: number;
  peak_balance: number;
  starting_balance: number;
  current_drawdown_pct: number;
  current_market: CurrentMarket | null;
  session_stats: SessionStats;
  online?: boolean;
}

export interface HistoryPoint {
  ts: number;
  balance: number;
}

export interface TradeRecord {
  ts_close: number;
  market_slug: string;
  direction: "LONG" | "SHORT";
  entry_price: number;
  exit_price: number;
  yes_shares: number;
  invested: number;
  pnl: number;
  pnl_pct: number;
  kelly_fraction: number;
  hold_time_s: number;
}

export interface ModelInfo {
  ensemble_size: number;
  meta_learner_edge_estimate: number | null;
  abstention_threshold: number;
  current_temperature: number | null;
}
