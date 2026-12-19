#!/usr/bin/env bash
# Install the pinned SFPI RISC-V toolchain into a PyPI-installed ttnn package.
set -euo pipefail

PYTHON="${1:-python3}"
TTNN_DIR="$("$PYTHON" -c 'import pathlib, ttnn; print(pathlib.Path(ttnn.__file__).resolve().parent)')"
SFPI_VER_FILE="$TTNN_DIR/tt_metal/sfpi-version"

if [[ ! -f "$SFPI_VER_FILE" ]]; then
  echo "ERROR: $SFPI_VER_FILE not found. Is ttnn installed in $PYTHON?" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$SFPI_VER_FILE"

ARCH="$(uname -m)"
if [[ "$ARCH" == "x86_64" ]]; then
  HASH="$sfpi_x86_64_debian_txz_hash"
  ASSET="sfpi_${sfpi_version}_x86_64_debian.txz"
elif [[ "$ARCH" == "aarch64" ]]; then
  HASH="$sfpi_aarch64_debian_txz_hash"
  ASSET="sfpi_${sfpi_version}_aarch64_debian.txz"
else
  echo "Unsupported architecture: $ARCH" >&2
  exit 1
fi

RUNTIME_DIR="$TTNN_DIR/runtime"
mkdir -p "$RUNTIME_DIR"
TMP_TXZ="$(mktemp /tmp/sfpi-XXXXXX.txz)"
trap 'rm -f "$TMP_TXZ"' EXIT

URL="${sfpi_repo}/releases/download/${sfpi_version}/${ASSET}"
echo "Downloading $URL ..."
curl -fL "$URL" -o "$TMP_TXZ"
echo "${HASH}  ${TMP_TXZ}" | sha256sum -c -
tar -xJf "$TMP_TXZ" -C "$RUNTIME_DIR"
echo "Installed SFPI ${sfpi_version} to ${RUNTIME_DIR}/sfpi"
