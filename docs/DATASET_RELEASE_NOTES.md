# Dataset v1

The first dataset release contains the complete historical observation tree
used by the research pipelines.

- 28,427 files
- 12,757,453,537 payload bytes
- 701,428,833 compressed bytes
- 5-minute and hourly Polymarket observations
- aligned Binance BTC/USD ticks, market summaries, and Chainlink observations

Download the numbered `tar.zst` part and `SHA256SUMS`, verify the checksum, then
run `./scripts/download_dataset.sh` or follow `docs/DATASET.md`.

The archive passed Gitleaks and targeted scans for email addresses, local paths,
credential terms, and webhook endpoints with zero findings. The data is
provided for research and educational use without performance or completeness
claims.
