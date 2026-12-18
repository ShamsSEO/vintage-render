#!/usr/bin/env bash
#
# r2.sh — thin rclone wrapper for the 'datacollection' R2 bucket.
# Config is read from ./rclone.conf (which you create from rclone.conf.example).
#
# Usage:
#   ./r2.sh pull  footage/            ./footage/       # download a prefix
#   ./r2.sh push  ./output/ep1.mp4    output/          # upload a file
#   ./r2.sh ls    footage/                              # list
#
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF="$DIR/rclone.conf"
BUCKET="datacollection"
PREFIX="vintage"                 # keep this project separate from other data in the bucket
REMOTE="r2:$BUCKET/$PREFIX"

[[ -f "$CONF" ]] || { echo "ERROR: $CONF missing. Copy rclone.conf.example -> rclone.conf and add your keys."; exit 1; }
command -v rclone >/dev/null || { echo "ERROR: rclone not installed (run setup.sh)"; exit 1; }
RC=(rclone --config "$CONF" --s3-no-check-bucket)

cmd="${1:-}"; shift || true
case "$cmd" in
  pull)  "${RC[@]}" copy "$REMOTE/$1" "$2" --transfers 8 --progress ;;
  push)  "${RC[@]}" copy "$1" "$REMOTE/$2" --transfers 8 --progress ;;
  ls)    "${RC[@]}" ls   "$REMOTE/${1:-}" ;;
  *) echo "usage: r2.sh pull|push|ls ..."; exit 1 ;;
esac
