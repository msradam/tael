#!/usr/bin/env bash
# Download a Granite 350M GGUF model into the cache directory tael reads from.
# Override the quant with TAEL_QUANT (e.g. Q5_K_M, Q6_K, Q8_0) or the source
# repo with TAEL_REPO.
set -euo pipefail

REPO="${TAEL_REPO:-ibm-granite/granite-4.0-350m-GGUF}"
QUANT="${TAEL_QUANT:-Q4_K_M}"
FILE="granite-4.0-350m-${QUANT}.gguf"

case "$(uname -s)" in
  Darwin) CACHE="$HOME/Library/Caches/tael" ;;
  *)      CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/tael" ;;
esac

mkdir -p "$CACHE"
DEST="$CACHE/$FILE"

if [ -f "$DEST" ]; then
  echo "model already present: $DEST"
  exit 0
fi

echo "downloading $REPO/$FILE -> $DEST"

if command -v hf >/dev/null 2>&1; then
  hf download "$REPO" "$FILE" --local-dir "$CACHE"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO" "$FILE" --local-dir "$CACHE"
else
  URL="https://huggingface.co/${REPO}/resolve/main/${FILE}?download=true"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail -o "$DEST" "$URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$DEST" "$URL"
  else
    echo "need hf, curl, or wget to download" >&2
    exit 1
  fi
fi

echo "done: $DEST"
