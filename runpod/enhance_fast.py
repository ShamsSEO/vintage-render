#!/usr/bin/env python3
"""
enhance_fast.py — FAST CUDA enhance with NO intermediate PNG files.
Frames stream  ffmpeg(decode) -> GPU(colorize+upscale, batched) -> ffmpeg(encode).
Upscaler: Real-ESRGAN x4plus via spandrel (CUDA). Colorizer: DDColor (CUDA, B&W only).

Usage: enhance_fast.py --input clip.mp4 --start S --dur D [--colorize] --out c00.mp4
"""
import os, sys, argparse, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ddcolor"))

def probe_wh(path):
    out = subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=width,height","-of","csv=p=0", path],
        capture_output=True, text=True).stdout
    for line in out.strip().splitlines():
        p = line.split(",")
        if len(p) >= 2 and p[0].strip().isdigit() and p[1].strip().isdigit():
            return int(p[0]), int(p[1])
    return 640, 480   # fallback (this footage is 640x480)

def read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        c = f.read(n - len(buf))
        if not c: break
        buf += c
    return bytes(buf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--dur", type=float, default=None)
    ap.add_argument("--colorize", action="store_true")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=os.path.join(HERE,"models","RealESRGAN_x4plus.pth"))
    ap.add_argument("--batch", type=int, default=int(os.environ.get("ENH_BATCH","8")))
    args = ap.parse_args()

    import cv2, torch
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")
    W, H = probe_wh(args.input)
    W, H = int(W), int(H)
    Wo, Ho = W*args.scale, H*args.scale
    fb = W*H*3

    # models
    from spandrel import ModelLoader, ImageModelDescriptor
    up = ModelLoader().load_from_file(args.weights); assert isinstance(up, ImageModelDescriptor)
    up.to(dev).eval()
    try: up.model.half(); half=True
    except Exception: half=False
    colorizer=None
    if args.colorize:
        from ddcolor import DDColor, ColorizationPipeline
        from huggingface_hub import PyTorchModelHubMixin
        class DDColorHF(DDColor, PyTorchModelHubMixin):   # NB: not 'H' — would shadow image height H!
            def __init__(self, config=None, **k):
                if isinstance(config,dict): k={**config,**k}
                super().__init__(**k)
        m = DDColorHF.from_pretrained("piddnad/ddcolor_modelscope").to(dev).eval()
        colorizer = ColorizationPipeline(m, input_size=512, device=dev)

    trim=["-ss",str(args.start)] + (["-t",str(args.dur)] if args.dur else [])
    dec = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error",*trim,"-i",args.input,
        "-vf",f"fps={args.fps},hqdn3d=1.5:1.0:3:3","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],
        stdout=subprocess.PIPE)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    enc = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-y",
        "-f","rawvideo","-pix_fmt","rgb24","-s",f"{Wo}x{Ho}","-r",str(args.fps),"-i","pipe:0",
        "-vf","unsharp=5:5:0.4,format=yuv420p","-c:v","libx264","-crf","18","-preset","medium",args.out],
        stdin=subprocess.PIPE)

    done=0
    with torch.no_grad():
        while True:
            imgs=[]
            for _ in range(args.batch):
                raw = read_exact(dec.stdout, fb)
                if len(raw) < fb: break
                imgs.append(np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3))  # RGB
            if not imgs: break
            if colorizer is not None:
                tmp=[]
                for im in imgs:
                    bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
                    cbgr = colorizer.process(bgr)
                    tmp.append(cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB))
                imgs=tmp
            batch = torch.from_numpy(np.stack(imgs).astype(np.float32)/255.0).permute(0,3,1,2).to(dev)
            if half: batch=batch.half()
            o = up(batch).float().clamp(0,1).permute(0,2,3,1).cpu().numpy()
            o = (o*255.0).round().astype(np.uint8)
            enc.stdin.write(o.tobytes())
            done += len(imgs)
            print(f"   {done} frames", flush=True)
            if len(imgs) < args.batch: break
    enc.stdin.close(); rc = enc.wait(); dec.wait()
    # Validate by DECODING the output: it must contain >0 real frames.
    nf = subprocess.run(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0", args.out],
        capture_output=True, text=True).stdout.strip()
    try: nf = int(nf)
    except Exception: nf = 0
    if rc != 0 or done == 0 or nf < max(1, int(done*0.9)):
        print(f">> WARNING: invalid output (enc rc={rc}, wrote {done}, decoded {nf}) for {args.out}", flush=True)
        try: os.remove(args.out)
        except OSError: pass
        sys.exit(2)
    print(f">> fast enhanced {done} frames ({nf} decoded) -> {args.out}", flush=True)

if __name__ == "__main__":
    main()
