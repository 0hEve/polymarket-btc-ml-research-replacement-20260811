#!/usr/bin/env bash
set -euo pipefail

repository="0hEve/polymarket-btc-ml-research"
release_tag="dataset-v1"
destination="${1:-.}"
download_dir="$(mktemp -d)"

cleanup() {
  rm -rf "$download_dir"
}
trap cleanup EXIT

for command_name in gh zstd tar shasum; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Required command not found: $command_name" >&2
    exit 1
  fi
done

mkdir -p "$destination"

gh release download "$release_tag" \
  --repo "$repository" \
  --dir "$download_dir" \
  --pattern 'polymarket-btc-dataset-v1.tar.zst.part-*' \
  --pattern 'SHA256SUMS'

(
  cd "$download_dir"
  shasum -a 256 -c SHA256SUMS
)

cat "$download_dir"/polymarket-btc-dataset-v1.tar.zst.part-* \
  | zstd -d \
  | tar -xf - -C "$destination"

echo "Dataset restored to $destination/logs"
