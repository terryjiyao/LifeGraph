#!/bin/bash
# =============================================================================
# Download the PRS weights used by LifeGraph, check them and unpack them
#   597 weight files = 199 FinnGen R12 phenotypes x 3 methods, trained with PennPRS
#   Each file has the columns CHR SNP A1 A2 BETA: rsID, effect allele A1
#   reference/prs_manifest.tsv links every file to its ICD and its column in prs.parquet
# Usage : bash inference/download_prs.sh [target folder]      (default: prs_weights/ in this repository)
#         After an interruption, run the same command again: the download continues.
# Output: <target folder>/FinnGen_PRS_LifeGraph/<phenotype folder>/<file>.PRS.txt
# =============================================================================
set -euo pipefail

# ---- Location and checksum of the archive: change them only here ----
URL="https://www.dropbox.com/scl/fi/t4wp9543lk4i3si2hy7u5/LifeGraph_PRS_weights_v1.tar.gz?rlkey=wwrs0ie18gv85b8ehdm8bp5sw&dl=1"
SHA256="47ac26290716fe50c83c32927f7eb594327b23f97c56b833f290afda04726fec"
ARCHIVE="LifeGraph_PRS_weights_v1.tar.gz"
N_FILES=597

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO/reference/prs_manifest.tsv"
TARGET="${1:-$REPO/prs_weights}"
mkdir -p "$TARGET"
cd "$TARGET"

# ---- 1. Download (about 3.1 GB); skipped when the weights are already unpacked ----
if [ ! -f SHA256SUMS ]; then
  if [ ! -f "$ARCHIVE" ]; then
    echo "[INFO] downloading to $TARGET"
    curl --location --fail --retry 5 --continue-at - --output "$ARCHIVE.part" "$URL"
    mv "$ARCHIVE.part" "$ARCHIVE"
  fi

  # ---- 2. Check the archive before it is unpacked ----
  echo "[INFO] checking the archive"
  if ! echo "$SHA256  $ARCHIVE" | sha256sum --check --status; then
    rm -f "$ARCHIVE"
    echo "[ERROR] wrong checksum; the file was removed, run this script again" >&2
    exit 1
  fi

  # ---- 3. Unpack; SHA256SUMS is moved last, so it marks a complete extraction ----
  echo "[INFO] unpacking"
  rm -rf unpack_tmp
  mkdir unpack_tmp
  tar -xzf "$ARCHIVE" -C unpack_tmp
  rm -rf FinnGen_PRS_LifeGraph
  mv unpack_tmp/FinnGen_PRS_LifeGraph .
  mv unpack_tmp/SHA256SUMS .
  rmdir unpack_tmp
  rm -f "$ARCHIVE"
fi

# ---- 4. Check every weight file ----
echo "[INFO] checking the weight files"
if ! sha256sum --check --quiet SHA256SUMS; then
  echo "[ERROR] damaged or missing files; delete $TARGET/SHA256SUMS and run this script again" >&2
  exit 1
fi

# ---- 5. Compare the file names with the manifest ----
FOUND="$(find FinnGen_PRS_LifeGraph -name "*.PRS.txt" -printf '%f\n' | LC_ALL=C sort)"
EXPECTED="$(tail -n +2 "$MANIFEST" | tr -d '\r' | cut -f 5 | LC_ALL=C sort)"
if [ "$FOUND" != "$EXPECTED" ] || [ "$(echo "$FOUND" | wc -l)" -ne "$N_FILES" ]; then
  echo "[ERROR] the files do not match $MANIFEST:" >&2
  diff <(echo "$EXPECTED") <(echo "$FOUND") | head >&2 || true
  exit 1
fi
echo "[PASS] $N_FILES weight files in $TARGET/FinnGen_PRS_LifeGraph ($(du -sh FinnGen_PRS_LifeGraph | cut -f 1))"
