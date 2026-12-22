#!/bin/bash
# lean_bootstrap.sh — runs ON a RunPod *base* pytorch pod (cached => starts in ~1 min, no
# slow 5GB custom-image pull). Sets up the spandrel+DDColor enhance deps at runtime, pulls
# this repo's code from GitHub + the input clips from R2, runs enhance_batch
# (INPUT_CLIPS/ENHANCE_ONLY), pushes each enhanced clip to R2.
#
# Env (set at pod creation, never printed):
#   R2_ACCOUNT_ID  - your Cloudflare account id (the <id> in <id>.r2.cloudflarestorage.com)
#   R2_KEY_ID      - R2 access key id
#   R2_SECRET      - R2 secret access key
# Optional:
#   CODE_REPO      - git URL to pull the code from (default: ShamsSEO/vintage-render)
#   ENH_BATCH      - enhance batch size (default 4; small cards OOM higher)
set -uo pipefail
exec > >(tee /workspace/boot.log) 2>&1
echo "===== LEAN BOOT $(date) ====="
nvidia-smi || true
: "${R2_ACCOUNT_ID:?set R2_ACCOUNT_ID}"; : "${R2_KEY_ID:?}"; : "${R2_SECRET:?}"
R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
export DEBIAN_FRONTEND=noninteractive

echo ">> apt packages"
apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 libglib2.0-0 git curl unzip >/dev/null 2>&1 || true
curl -fsSL https://rclone.org/install.sh | bash >/dev/null 2>&1 || true   # always latest (knows Cloudflare R2 provider)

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
R="r2:datacollection/vintage"
# live log uploader (so we can watch without SSH)
( while true; do $RC copy /workspace/boot.log "$R/output/" 2>/dev/null; [ -f /workspace/job.log ] && $RC copy /workspace/job.log "$R/output/" 2>/dev/null; sleep 20; done ) & UP=$!

echo ">> pull code from public GitHub repo"
cd /workspace
rm -rf /workspace/code
GIT_REPO="${CODE_REPO:-https://github.com/ShamsSEO/vintage-render.git}"
git clone --depth 1 "$GIT_REPO" /workspace/code || { echo "CODE PULL FAILED (github: $GIT_REPO)"; kill $UP; exit 1; }
cd /workspace/code/runpod || { echo "no runpod/ in repo"; kill $UP; exit 1; }

echo ">> python deps (spandrel + DDColor)"
pip install --quiet --no-cache-dir pillow tqdm timm huggingface-hub einops safetensors spandrel || { echo "PIP1 FAILED"; kill $UP; exit 1; }
pip install --quiet --no-cache-dir -U filelock huggingface-hub || true   # fix old filelock vs new hub (_context AttributeError)
pip install --quiet --no-cache-dir --force-reinstall --no-deps "numpy==1.26.4" "opencv-python-headless==4.10.0.84" || true
python -c "import torch,cv2,numpy,spandrel;print('deps ok: torch',torch.__version__,'cuda',torch.cuda.is_available(),'cv2',cv2.__version__)" || { echo "DEPS IMPORT FAILED"; kill $UP; exit 1; }

echo ">> DDColor repo + Real-ESRGAN x4plus weights"
[ -d ddcolor ] || git clone --depth 1 https://github.com/piddnad/DDColor.git ddcolor
mkdir -p models
[ -f models/RealESRGAN_x4plus.pth ] || curl -fsSL -o models/RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
cp /workspace/rc/rclone.conf ./rclone.conf   # r2.sh reads its own dir's conf

echo ">> pull input clips (+ resume any already-enhanced)"
mkdir -p footage enhanced
$RC copy "$R/input-clips/" footage/ || { echo "INPUT CLIPS PULL FAILED"; kill $UP; exit 1; }
$RC copy "$R/output/clips/" enhanced/ 2>/dev/null || true
echo "   have $(ls footage/*.mp4 2>/dev/null | wc -l) clips, $(ls enhanced/*.mp4 2>/dev/null | wc -l) already enhanced"

echo ">> ENHANCE (models load once; each clip pushed to R2 output/clips/)"
# batch kept small + expandable segments: 16GB cards (A4000) OOM at the default batch 16
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python enhance_batch.py --manifest footage/manifest.txt --footage footage --outdir enhanced \
    --scale 4 --batch "${ENH_BATCH:-4}" --r2push ./r2.sh > >(tee -a /workspace/job.log) 2>&1
echo "ENHANCE EXIT=$?  enhanced now: $(ls enhanced/*.mp4 2>/dev/null | wc -l)"

touch /workspace/JOB_DONE
$RC copy /workspace/boot.log "$R/output/" 2>/dev/null
$RC copy /workspace/job.log  "$R/output/" 2>/dev/null
kill $UP 2>/dev/null || true
echo "===== LEAN BOOT END $(date) ====="
sleep 120
