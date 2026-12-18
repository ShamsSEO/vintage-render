#!/usr/bin/env python3
"""
enhance_batch.py — enhance ALL clips in ONE process (models loaded ONCE).
Reuses the proven enhance_fast per-clip pipe (ffmpeg decode -> GPU upscale[+colorize] -> ffmpeg encode),
but hoists model loading out of the per-clip loop => no ~15-20s reload per clip. 2-3x faster.

Manifest lines: cNN.mp4 <start> <dur> [bw]     (bw => DDColor colorize)
Usage: enhance_batch.py --manifest footage/manifest.txt --footage footage --outdir enhanced [--r2push runpod/r2.sh]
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
    return 640, 480

def read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        c = f.read(n - len(buf))
        if not c: break
        buf += c
    return bytes(buf)

def valid(path):
    if not os.path.exists(path) or os.path.getsize(path) < 5000: return 0
    nf = subprocess.run(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0", path],
        capture_output=True, text=True).stdout.strip()
    return int(nf) if nf.isdigit() else 0

def colorize_batch(imgs_bgr, model, device, input_size, torch, cv2, np):
    # Batched DDColor: pre/post per-frame (cheap CPU), but the model forward (the GPU cost)
    # runs on the WHOLE batch at once instead of one frame at a time. Replicates pipeline.process().
    import torch.nn.functional as F
    with torch.inference_mode():
        H, W = imgs_bgr[0].shape[:2]
        orig_ls, grey = [], []
        for img_bgr in imgs_bgr:
            img = (img_bgr / 255.0).astype(np.float32)
            orig_ls.append(cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, :1])
            r = cv2.resize(img, (input_size, input_size))
            l = cv2.cvtColor(r, cv2.COLOR_BGR2Lab)[:, :, :1]
            glab = np.concatenate((l, np.zeros_like(l), np.zeros_like(l)), axis=-1)
            grey.append(cv2.cvtColor(glab, cv2.COLOR_LAB2RGB).transpose(2, 0, 1))
        t = torch.from_numpy(np.stack(grey)).float().to(device)
        out_ab = model(t).cpu()                      # (N,2,input,input)
        res = []
        for i, orig_l in enumerate(orig_ls):
            ab = F.interpolate(out_ab[i:i+1], size=(H, W))[0].float().numpy().transpose(1, 2, 0)
            lab = np.concatenate((orig_l, ab), axis=-1)
            res.append((cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255.0).round().astype(np.uint8))
        return res

def enhance_one(src, start, dur, bw, out, up, half, colorizer, dev, cv2, torch, batch, fps, scale, venc):
    W, H = probe_wh(src); W, H = int(W), int(H)      # NB: H/W are the image dims — never shadow them
    Wo, Ho = W*scale, H*scale; fb = W*H*3
    trim = ["-ss", str(start)] + (["-t", str(dur)] if dur else [])
    dec = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error",*trim,"-i",src,
        "-vf",f"fps={fps},hqdn3d=1.5:1.0:3:3","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],
        stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-y",
        "-f","rawvideo","-pix_fmt","rgb24","-s",f"{Wo}x{Ho}","-r",str(fps),"-i","pipe:0",
        "-vf","unsharp=5:5:0.4,format=yuv420p", *venc, out],
        stdin=subprocess.PIPE)
    done = 0
    with torch.no_grad():
        while True:
            imgs = []
            for _ in range(batch):
                raw = read_exact(dec.stdout, fb)
                if len(raw) < fb: break
                imgs.append(np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3))
            if not imgs: break
            if bw and colorizer is not None:
                bgrs = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in imgs]
                cbgrs = colorize_batch(bgrs, colorizer.model, colorizer.device, colorizer.input_size, torch, cv2, np)
                imgs = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in cbgrs]
            t = torch.from_numpy(np.stack(imgs).astype(np.float32)/255.0).permute(0,3,1,2).to(dev)
            if half: t = t.half()
            o = up(t).float().clamp(0,1).permute(0,2,3,1).cpu().numpy()
            o = (o*255.0).round().astype(np.uint8)
            enc.stdin.write(o.tobytes())
            done += len(imgs)
            if len(imgs) < batch: break
    enc.stdin.close(); rc = enc.wait(); dec.wait()
    nf = valid(out)
    if rc != 0 or done == 0 or nf < max(1, int(done*0.9)):
        try: os.remove(out)
        except OSError: pass
        raise RuntimeError(f"invalid output (rc={rc}, wrote {done}, decoded {nf})")
    return done, nf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--footage", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--weights", default=os.path.join(HERE,"models","RealESRGAN_x4plus.pth"))
    ap.add_argument("--batch", type=int, default=int(os.environ.get("ENH_BATCH","16")))
    ap.add_argument("--r2push", default="")
    args = ap.parse_args()

    import cv2, torch
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")

    # GPU encode (NVENC) ONLY if it actually WORKS on this pod — many RunPod containers list
    # h264_nvenc but can't open a session ("unsupported device"). So we TEST-encode first.
    def nvenc_ok():
        try:
            r = subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-f","lavfi",
                "-i","color=c=black:s=64x64:d=0.1","-c:v","h264_nvenc","-f","null","-"],
                capture_output=True, text=True, timeout=30)
            return r.returncode == 0
        except Exception:
            return False
    if nvenc_ok():
        venc = ["-c:v","h264_nvenc","-preset","p4","-cq","20","-pix_fmt","yuv420p"]
        print(">> encoder: h264_nvenc (GPU) — tested OK", flush=True)
    else:
        venc = ["-c:v","libx264","-crf","18","-preset","ultrafast","-pix_fmt","yuv420p"]
        print(">> encoder: libx264 ultrafast (CPU — NVENC not usable on this pod)", flush=True)

    clips = []
    for L in open(args.manifest):
        s = L.strip()
        if not s or s.startswith("#"): continue
        p = s.split()
        if not p[0].endswith(".mp4"): continue
        clips.append((p[0], p[1] if len(p)>1 else "0", p[2] if len(p)>2 else None, len(p)>=4 and p[3]=="bw"))
    need_color = any(c[3] for c in clips)

    # --- load models ONCE ---
    from spandrel import ModelLoader, ImageModelDescriptor
    up = ModelLoader().load_from_file(args.weights); assert isinstance(up, ImageModelDescriptor)
    up.to(dev).eval()
    try: up.model.half(); half = True
    except Exception: half = False
    colorizer = None
    if need_color:
        from ddcolor import DDColor, ColorizationPipeline
        from huggingface_hub import PyTorchModelHubMixin
        class DDColorHF(DDColor, PyTorchModelHubMixin):   # NB: not 'H' — would shadow image height
            def __init__(self, config=None, **k):
                if isinstance(config, dict): k = {**config, **k}
                super().__init__(**k)
        m = DDColorHF.from_pretrained("piddnad/ddcolor_modelscope").to(dev).eval()
        colorizer = ColorizationPipeline(m, input_size=512, device=dev)
    print(f">> models loaded ONCE (half={half}, colorize={'yes' if colorizer else 'no'}) for {len(clips)} clips", flush=True)

    os.makedirs(args.outdir, exist_ok=True)
    ok = 0
    for idx, (f, start, dur, bw) in enumerate(clips):
        out = os.path.join(args.outdir, f"c{idx:02d}.mp4")
        src = os.path.join(args.footage, f)
        if valid(out) > 0:
            print(f">> c{idx:02d} already done, skip", flush=True)
            ok += 1
            if args.r2push: subprocess.run([args.r2push, "push", out, "output/clips/"])
            continue
        try:
            done, nf = enhance_one(src, start, dur, bw, out, up, half, colorizer, dev, cv2, torch, args.batch, args.fps, args.scale, venc)
            print(f">> c{idx:02d} done ({nf} frames){' [colorized]' if bw else ''} -> {out}", flush=True)
            ok += 1
            if args.r2push:
                subprocess.run([args.r2push, "push", out, "output/clips/"])
                print(f">> c{idx:02d} saved to R2", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            # retry once with smaller batch (GPU-memory safety)
            try:
                done, nf = enhance_one(src, start, dur, bw, out, up, half, colorizer, dev, cv2, torch, max(2, args.batch//4), args.fps, args.scale, venc)
                print(f">> c{idx:02d} done on retry ({nf} frames) -> {out}", flush=True); ok += 1
                if args.r2push: subprocess.run([args.r2push, "push", out, "output/clips/"])
            except Exception as e2:
                print(f">> c{idx:02d} FAILED after retry: {e2}", flush=True)
    print(f">> BATCH ENHANCE DONE: {ok}/{len(clips)} clips", flush=True)

if __name__ == "__main__":
    main()
