#!/usr/bin/env bash
# Standalone reproducibility verification entrypoint for AuxARG v1.0.0.
# Runs all 19 zero-dependency pure-Rust unit tests (including finite-state
# detailed balance <1e-14, symmetric missingness, stdin VCF streaming, and
# kastore/tskit 1.0 .trees export), builds the optimized release binary, and
# verifies CLI flags and bundled Source Data CSVs for Figures 1–4.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/2] Building & testing zero-dependency pure-Rust AuxARG binary..."
(cd "${REPO_DIR}" && cargo test --release && cargo build --release)

echo "[2/2] Verifying standalone binary and bundled Source Data CSVs..."
"${REPO_DIR}/target/release/auxarg" --version
"${REPO_DIR}/target/release/auxarg" --help >/dev/null
ls -1 "${REPO_DIR}/source_data"/Source_Data_Fig*.csv

echo "AuxARG v1.0.0 standalone build, 19 unit tests, and Source Data verified."
