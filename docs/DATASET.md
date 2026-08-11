# Public dataset

## Snapshot

The `dataset-v1` release contains the historical observation tree used by the
research pipelines.

| Metric | Value |
| --- | ---: |
| Total files | 28,427 |
| JSON files | 28,421 |
| Total uncompressed bytes | 12,757,453,537 |
| JSON bytes | 12,757,087,325 |
| Compressed release bytes | 701,428,833 |
| Earliest 5-minute timestamp | 2026-02-17T23:00:00Z |
| Latest 5-minute timestamp | 2026-03-22T16:10:00Z |

## Directory inventory

| Directory | Files | Bytes |
| --- | ---: | ---: |
| `logs/btc_1h_logs/full_ticks` | 372 | 77,134,037 |
| `logs/btc_1h_logs/order_books` | 500 | 486,254,045 |
| `logs/btc_5m_logs/Binance_5m_btcusd_ticks` | 8,985 | 3,025,478,500 |
| `logs/btc_5m_logs/full_ticks` | 8,898 | 2,226,046,090 |
| `logs/btc_5m_logs/full_ticks(backup)` | 1,554 | 332,456,850 |
| `logs/btc_5m_logs/order_books` | 8,110 | 6,608,023,280 |

The remaining files are market summaries, Chainlink observations, inspection
scripts, and one temporary capture file preserved for reproducibility.

The release currently fits in one `tar.zst` part. The downloader still treats
the archive as a numbered multipart stream so future dataset versions can grow
without changing the reconstruction workflow. Machine-readable provenance and
the part hash are recorded in [dataset-manifest.json](dataset-manifest.json).

## High-level schemas

- 5-minute full ticks: object with `market_id`, `slug`, `start_ts`, and `ticks`.
- Hourly full ticks: object with `slug` and `ticks`.
- Order books: object with `slug` and `order_books`.
- Market summaries: array of objects containing `slug`, `winner`,
  `lowest_price`, and `lowest_price_time_ms`.
- Binance-aligned files: object with `slug` and `ticks`.

Schemas evolved during collection. Consumers should validate each record and
handle missing fields rather than assuming every file is identical.

## Download and verification

Install the GitHub CLI and Zstandard, authenticate `gh`, then run:

```bash
./scripts/download_dataset.sh
```

The script downloads every split archive part and `SHA256SUMS`, verifies each
part, concatenates the ordered parts, decompresses the tar stream, and restores
`logs/` at the repository root. Pass a directory as the first argument to
restore elsewhere. To do this manually:

```bash
gh release download dataset-v1 \
  --repo 0hEve/polymarket-btc-ml-research \
  --pattern 'polymarket-btc-dataset-v1*' \
  --pattern 'SHA256SUMS'
shasum -a 256 -c SHA256SUMS
cat polymarket-btc-dataset-v1.tar.zst.part-* | zstd -d | tar -xf -
```

## Intended use and caveats

The dataset is offered for reproducible market-microstructure research,
feature/model development, backtesting experiments, and educational analysis.
It is not a promise of completeness, accuracy, profitability, or future market
availability. Collection gaps, duplicates, backup overlap, API behavior, and
schema drift should be treated as part of the data-quality problem.

The records were collected from public-facing market and reference-data
services. Users remain responsible for complying with applicable upstream
terms, laws, and platform rules.
