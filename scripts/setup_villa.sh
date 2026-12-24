#!/usr/bin/env bash
# Fetch the upstream ScrollPrize villa source that src/model_ink9.py imports.
# villa is MIT licensed (see third_party/villa-LICENSE); it is not vendored in this repository.
#
# The pinned commit below is ScrollPrize/villa main as checked on Dec 24, 2026.
# All 929 source files of our local copy of vesuvius/src are byte-identical
# (git blob SHA-1) to this commit.
set -euo pipefail

VILLA_URL="https://github.com/ScrollPrize/villa"
VILLA_REV="61a1a0bdab1d43d57ea4982777254d52e16b697d"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/repos/villa"

if [ -e "$DEST" ]; then
  echo "repos/villa already exists; leaving it unchanged."
else
  mkdir -p "$ROOT/repos"
  git clone --filter=blob:none --no-checkout "$VILLA_URL" "$DEST"
  git -C "$DEST" checkout --quiet "$VILLA_REV"
fi

ACTUAL="$(git -C "$DEST" rev-parse HEAD)"
if [ "$ACTUAL" != "$VILLA_REV" ]; then
  echo "WARNING: repos/villa is at $ACTUAL, expected $VILLA_REV" >&2
fi
if [ ! -d "$DEST/vesuvius/src/vesuvius" ]; then
  echo "ERROR: $DEST/vesuvius/src/vesuvius not found" >&2
  exit 1
fi
echo "villa ready at repos/villa (commit $ACTUAL)"
