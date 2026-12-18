#!/bin/bash
# bootstrap.sh — runs as the pod's container command (passed base64 to avoid quoting issues).
# Logs progress to R2 continuously so the run is observable without SSH.
exec > >(tee -a /workspace/boot.log) 2>&1
echo "===== BOOT $(date) ====="

: "${R2_KEY_ID:?}"; : "${R2_SECRET:?}"
R2_ENDPOINT="${R2_ENDPOINT:-https://001d17862e5aa609a40b2f05b27b8e46.r2.cloudflarestorage.com}"

apt-get update -qq && apt-get install -y -qq curl unzip ca-certificates >/dev/null 2>&1 || true
curl -fsSL https://rclone.org/install.sh | bash >/dev/null 2>&1

mkdir -p /workspace/rc
cat > /workspace/rc/rclone.conf <<EOF
[r2]
type = s3
provider = Cloudflare
access_key_id = ${R2_KEY_ID}
secret_access_key = ${R2_SECRET}
endpoint = ${R2_ENDPOINT}
region = auto
no_check_bucket = true
EOF
RC="rclone --config /workspace/rc/rclone.conf --s3-no-check-bucket"
R="r2:datacollection/vintage/output"

# live log uploader: push boot.log + job.log to R2 every 20s
( while true; do $RC copy /workspace/boot.log "$R/" 2>/dev/null; [ -f /workspace/job.log ] && $RC copy /workspace/job.log "$R/" 2>/dev/null; sleep 20; done ) &
UPLOADER=$!

echo ">> rclone ready; pulling pipeline"
cd /workspace
$RC copy r2:datacollection/vintage/pipeline/pipeline.zip /workspace/
rm -rf /workspace/restore-pipeline; mkdir -p /workspace/restore-pipeline
unzip -oq /workspace/pipeline.zip -d /workspace/restore-pipeline

echo ">> running pod_job.sh"
bash /workspace/restore-pipeline/runpod/pod_job.sh
RC_CODE=$?
echo "===== BOOT END rc=$RC_CODE $(date) ====="

# final log push, then stop uploader
$RC copy /workspace/boot.log "$R/" 2>/dev/null
[ -f /workspace/job.log ] && $RC copy /workspace/job.log "$R/" 2>/dev/null
kill $UPLOADER 2>/dev/null || true
# keep container from instantly restart-looping while we read results
sleep 120
