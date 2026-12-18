#!/usr/bin/env bash
#
# setup.sh — pod setup for the FAST ncnn-vulkan pipeline.
# Installs: full ffmpeg, Vulkan runtime (for ncnn), rclone, DDColor (colorize),
# the realesrgan-ncnn-vulkan binary + video model.
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ffmpeg unzip curl git fonts-dejavu-core libgl1 libglib2.0-0 \
                   libvulkan1 vulkan-tools libgomp1
# full apt ffmpeg (remove conda's minimal shadow)
rm -f /opt/conda/bin/ffmpeg /opt/conda/bin/ffprobe /opt/conda/bin/ffplay 2>/dev/null || true
hash -r 2>/dev/null || true
ffmpeg -hide_banner -filters 2>/dev/null | grep -q hqdn3d && echo "ffmpeg hqdn3d OK" || echo "WARN: hqdn3d missing"

echo "==> NVIDIA Vulkan ICD (so ncnn-vulkan sees the GPU)"
mkdir -p /etc/vulkan/icd.d /usr/share/vulkan/icd.d
cat > /etc/vulkan/icd.d/nvidia_icd.json <<'JSON'
{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}
JSON
cp /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json 2>/dev/null || true
vulkaninfo --summary 2>/dev/null | grep -iE "deviceName|GPU" | head -3 || echo "(vulkaninfo check — ncnn will still try)"

echo "==> rclone"
command -v rclone >/dev/null || curl -fsSL https://rclone.org/install.sh | bash

echo "==> python deps for DDColor colorize (CUDA torch preinstalled)"
pip install --quiet --upgrade pip
pip install --quiet pillow tqdm timm huggingface-hub
pip install --quiet --force-reinstall --no-deps "numpy==1.26.4" "opencv-python-headless==4.10.0.84"
python -c "import numpy,torch,cv2;print('numpy',numpy.__version__,'torch',torch.__version__,'cv2',cv2.__version__,'CUDA',torch.cuda.is_available())"

echo "==> DDColor repo + model"
[ -d "$HERE/ddcolor" ] || git clone --depth 1 https://github.com/piddnad/DDColor.git "$HERE/ddcolor"
python - <<PY || true
import os,sys; sys.path.insert(0, os.path.join("$HERE","ddcolor"))
from ddcolor import DDColor
from huggingface_hub import PyTorchModelHubMixin
class H(DDColor, PyTorchModelHubMixin):
    def __init__(self, config=None, **k):
        if isinstance(config,dict): k={**config,**k}
        super().__init__(**k)
H.from_pretrained("piddnad/ddcolor_modelscope"); print("DDColor model cached")
PY

echo "==> realesrgan-ncnn-vulkan (Linux) + video model"
mkdir -p "$HERE/bin/models"
if [ ! -x "$HERE/bin/realesrgan-ncnn-vulkan" ]; then
  curl -fsSL -o /tmp/resr.zip "https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases/download/v0.2.0/realesrgan-ncnn-vulkan-v0.2.0-ubuntu.zip"
  unzip -oq /tmp/resr.zip -d /tmp/resr
  cp "$(find /tmp/resr -name realesrgan-ncnn-vulkan -type f | head -1)" "$HERE/bin/realesrgan-ncnn-vulkan"
  chmod +x "$HERE/bin/realesrgan-ncnn-vulkan"
fi
for m in realesr-animevideov3-x4.bin realesr-animevideov3-x4.param; do
  [ -f "$HERE/bin/models/$m" ] || curl -fsSL -o "$HERE/bin/models/$m" \
     "https://raw.githubusercontent.com/upscayl/upscayl/main/models/$m"
done
"$HERE/bin/realesrgan-ncnn-vulkan" 2>&1 | head -1 || true

echo ""
echo "SETUP DONE ✅ (ncnn-vulkan fast pipeline)"
