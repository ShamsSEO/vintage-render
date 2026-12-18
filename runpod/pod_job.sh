#!/usr/bin/env bash
#
# pod_job.sh — runs ON the RunPod pod. The bootstrap (pod startup command) has
# already: installed rclone, written env creds, pulled+unzipped the pipeline into
# /workspace/restore-pipeline, and launched this script from there.
#
# Env (set at pod creation, never printed): R2_KEY_ID, R2_SECRET [, R2_ENDPOINT]
# Optional: MANIFEST, VOICE, SRT, MUSIC, OUT_NAME
#
set -uo pipefail
ROOT="/workspace/restore-pipeline"
cd "$ROOT"
exec > >(tee -a /workspace/job.log) 2>&1

R2_ENDPOINT="${R2_ENDPOINT:-https://001d17862e5aa609a40b2f05b27b8e46.r2.cloudflarestorage.com}"
R="r2:datacollection/vintage"
mkdir -p "$ROOT/rc"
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

# always push the log back to R2 on exit, so failures are debuggable
upload_log(){ "${RC[@]}" copy /workspace/job.log "$R/output/" 2>/dev/null || true; }
trap upload_log EXIT

echo "===== POD JOB START $(date) ====="
nvidia-smi || true

MANIFEST="${MANIFEST:-scripts/clips-v3.txt}"
VOICE="${VOICE:-assets/america-1939-v3.mp3}"
SRT="${SRT:-assets/america-1939-v3.srt}"
MUSIC="${MUSIC:-assets/solo-piano_2m04.mp3}"
OUT_NAME="${OUT_NAME:-ep1.mp4}"

echo "==> pull assets + footage"
mkdir -p assets footage out
"${RC[@]}" copy "$R/assets/"  assets/  || { echo "ASSETS PULL FAILED"; exit 1; }
"${RC[@]}" copy "$R/footage/" footage/ || { echo "FOOTAGE PULL FAILED"; exit 1; }
ls -la footage/

echo "==> setup (CUDA tools + models)"
bash runpod/setup.sh || { echo "SETUP FAILED"; exit 1; }

echo "==> render episode"
export FOOTAGE_DIR="$ROOT/footage"
bash runpod/run_episode.sh "$MANIFEST" "$VOICE" "$SRT" "out/$OUT_NAME" "$MUSIC" || { echo "RENDER FAILED"; exit 1; }

echo "===== POD JOB DONE $(date) -> R2 vintage/output/${OUT_NAME} ====="
touch /workspace/JOB_DONE
