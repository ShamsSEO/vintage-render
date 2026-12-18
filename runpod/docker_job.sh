#!/usr/bin/env bash
# Entrypoint for the baked Docker image: everything is pre-installed, so this just
# pulls footage+assets from R2, renders, and pushes the result back. No setup.
set -uo pipefail
ROOT=/opt/vintage/pipeline
cd "$ROOT"
exec > >(tee -a /workspace/job.log) 2>&1

: "${R2_KEY_ID:?}"; : "${R2_SECRET:?}"
R2_ENDPOINT="${R2_ENDPOINT:-https://001d17862e5aa609a40b2f05b27b8e46.r2.cloudflarestorage.com}"
R="r2:datacollection/vintage"
mkdir -p "$ROOT/rc" /workspace
cat > "$ROOT/rc/rclone.conf" <<EOF
[r2]
type = s3
provider = Cloudflare
access_key_id = ${R2_KEY_ID}
secret_access_key = ${R2_SECRET}
endpoint = ${R2_ENDPOINT}
region = auto
no_check_bucket = true
EOF
cp "$ROOT/rc/rclone.conf" "$ROOT/runpod/rclone.conf"
RC=(rclone --config "$ROOT/rc/rclone.conf" --s3-no-check-bucket)
upload_log(){ "${RC[@]}" copy /workspace/job.log "$R/output/" 2>/dev/null || true; }
( while true; do upload_log; sleep 20; done ) & UP=$!
trap 'kill $UP 2>/dev/null || true; upload_log' EXIT

echo "===== DOCKER JOB $(date) ====="; nvidia-smi || true

# Scripts are baked into the (public) image. To change scripts: rebuild the image
# (free, ~7 min, auto-publishes to the public ghcr package the pod pulls). Simple, no tokens.
echo ">> using baked pipeline scripts"
MANIFEST="${MANIFEST:-scripts/clips-v3.txt}"
VOICE="${VOICE:-assets/america-1939-v3.mp3}"
SRT="${SRT:-assets/america-1939-v3.srt}"
MUSIC="${MUSIC:-assets/solo-piano_2m04.mp3}"
OUT_NAME="${OUT_NAME:-ep1.mp4}"

mkdir -p assets footage out enhanced
# INPUT_CLIPS mode: Mac already cut the clips with ffmpeg (free). Pod pulls those small
# pre-cut clips + their manifest from R2 and ONLY does 4x + colorize. No big films downloaded.
if [[ "${INPUT_CLIPS:-0}" == "1" ]]; then
  echo ">> INPUT_CLIPS mode: pulling pre-cut clips from R2 input-clips/"
  "${RC[@]}" copy "$R/input-clips/" footage/ || { echo "INPUT CLIPS PULL FAILED"; exit 1; }
  [[ -f footage/manifest.txt ]] && MANIFEST="footage/manifest.txt"
  echo "   pulled $(ls footage/*.mp4 2>/dev/null | wc -l) clips; manifest=$MANIFEST"
else
  echo ">> pull footage (+ assets if present)"
  "${RC[@]}" copy "$R/assets/"  assets/  || echo "   (no assets — fine for enhance-only)"
  "${RC[@]}" copy "$R/footage/" footage/ || { echo "FOOTAGE PULL FAILED"; exit 1; }
fi

echo ">> render (deps + models already baked)"
export FOOTAGE_DIR="$ROOT/footage"
if [[ "${ENHANCE_ONLY:-0}" == "1" ]]; then
  # RESUME: pull any already-enhanced clips from R2 so a restart never re-does finished work.
  echo ">> resume: pulling already-enhanced clips from R2 output/clips/ (if any)"
  "${RC[@]}" copy "$R/output/clips/" enhanced/ 2>/dev/null || true
  echo "   have $(ls enhanced/*.mp4 2>/dev/null | wc -l) enhanced clips already"
  # FAST path: enhance ALL clips in ONE process (models loaded once, GPU encode) + push each to R2.
  echo ">> FAST batch enhance (models once, NVENC, batched colorize)"
  python runpod/enhance_batch.py --manifest "$MANIFEST" --footage footage --outdir enhanced \
    --scale 4 --r2push runpod/r2.sh || { echo "RENDER FAILED"; exit 1; }
  echo "ENHANCE-ONLY DONE ✅"
else
  bash runpod/run_episode.sh "$MANIFEST" "$VOICE" "$SRT" "out/$OUT_NAME" "$MUSIC" || { echo "RENDER FAILED"; exit 1; }
fi
echo "===== DONE -> R2 vintage/output/$OUT_NAME $(date) ====="
touch /workspace/JOB_DONE
