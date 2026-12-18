#!/usr/bin/env python
"""
colorize_frames.py — DDColor colorization of a folder of frames, on Apple GPU (MPS).

Used by restore.sh (--colorize). Can also be run directly:
  python colorize_frames.py --input FRAMES_DIR --output OUT_DIR

Model auto-downloads from Hugging Face on first run (~250 MB, cached after).
"""
import os
# route any MPS-unsupported ops to CPU instead of crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import argparse

_here = os.path.dirname(os.path.abspath(__file__))
# make the cloned DDColor package importable
sys.path.insert(0, os.path.join(_here, "ddcolor"))

import cv2
import torch
from tqdm import tqdm
from ddcolor import DDColor, ColorizationPipeline
from huggingface_hub import PyTorchModelHubMixin


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DDColorHF(DDColor, PyTorchModelHubMixin):
    def __init__(self, config=None, **kwargs):
        if isinstance(config, dict):
            kwargs = {**config, **kwargs}
        super().__init__(**kwargs)


def main():
    ap = argparse.ArgumentParser(description="Colorize a folder of frames with DDColor")
    ap.add_argument("--input", required=True, help="folder of input frames (png/jpg)")
    ap.add_argument("--output", required=True, help="folder for colorized frames")
    ap.add_argument("--model_name", default="piddnad/ddcolor_modelscope",
                    help="HF model (ddcolor_modelscope | ddcolor_paper | ddcolor_artistic | ddcolor_paper_tiny)")
    ap.add_argument("--input_size", type=int, default=512, help="model input size")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    files = sorted(f for f in os.listdir(args.input)
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if not files:
        print("ERROR: no frames found in", args.input, file=sys.stderr)
        sys.exit(1)

    device = pick_device()
    print(f">> colorize device: {device}  ({len(files)} frames)")

    name = args.model_name
    if "/" not in name:
        name = f"piddnad/{name}"
    model = DDColorHF.from_pretrained(name)
    model = model.to(device)
    model.eval()

    pipe = ColorizationPipeline(model, input_size=args.input_size, device=device)

    with torch.no_grad():
        for fn in tqdm(files):
            img = cv2.imread(os.path.join(args.input, fn))
            if img is None:
                print("   skip unreadable:", fn, file=sys.stderr)
                continue
            out = pipe.process(img)
            cv2.imwrite(os.path.join(args.output, fn), out)

    print(">> colorize done")


if __name__ == "__main__":
    main()
