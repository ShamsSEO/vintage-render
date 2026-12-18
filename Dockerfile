# Vintage render image — FAST CUDA pipe pipeline (no Vulkan), everything baked.
# runtime base (not devel): ~half the size (no CUDA compiler/headers — we only use
# prebuilt torch/spandrel/opencv wheels, nothing compiles) => much faster pod image pull.
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg unzip curl git ca-certificates fonts-dejavu-core libgl1 libglib2.0-0 \
 && rm -f /opt/conda/bin/ffmpeg /opt/conda/bin/ffprobe /opt/conda/bin/ffplay \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://rclone.org/install.sh | bash

# spandrel upscaler (clean Real-ESRGAN loader) + DDColor deps; pin numpy/opencv for torch ABI
RUN pip install --no-cache-dir pillow tqdm timm huggingface-hub einops safetensors spandrel \
 && pip install --no-cache-dir --force-reinstall --no-deps "numpy==1.26.4" "opencv-python-headless==4.10.0.84" \
 && python -c "import numpy,torch,cv2,spandrel;print('deps baked:',numpy.__version__,torch.__version__,cv2.__version__)"

WORKDIR /opt/vintage/pipeline
COPY . /opt/vintage/pipeline

# DDColor code+model and Real-ESRGAN x4plus weights — baked
RUN git clone --depth 1 https://github.com/piddnad/DDColor.git runpod/ddcolor \
 && python runpod/precache_ddcolor.py || true
RUN mkdir -p runpod/models \
 && curl -fsSL -o runpod/models/RealESRGAN_x4plus.pth \
      https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

CMD ["bash", "/opt/vintage/pipeline/runpod/docker_job.sh"]
