# RunPod + Cloudflare R2 — cloud render pipeline

Render episodes on a rented NVIDIA GPU (fast, keeps your Mac cool). Storage lives in
R2 (`datacollection` bucket); compute runs on RunPod.

```
Cloudflare R2 (datacollection)        RunPod pod (NVIDIA GPU)
  footage/   input reels      ──┐       setup.sh   (one-time)
  pipeline/  scripts.zip      ──┼──►     rclone.conf (your R2 keys)
  models/    (optional cache) ──┘       run_episode.sh:
  output/    final 4K videos  ◄──────     pull footage → colorize+4K → assemble → push
```

CUDA upscale is ~10–20× faster than the Mac. A 10-min episode: ~2–3 h on M4 → ~15–25 min here.

> Note: the Mac tools use Metal; on NVIDIA we use the **CUDA** equivalents — Real-ESRGAN
> x4plus (PyTorch) + DDColor (CUDA). Same pipeline logic (`assemble.py`, `build_bed.py`).

---

## One-time: make R2 API keys
Cloudflare dashboard → **R2 → Manage R2 API Tokens → Create API Token** → *Object Read & Write*.
You get an **Access Key ID** + **Secret Access Key**. Keep them secret (they go only on the pod).

## One-time: put your stuff in R2
From your Mac (needs rclone configured locally too, or use the dashboard uploader):
- Upload your footage reels → `datacollection/footage/`
- Zip the pipeline and upload it:
  ```bash
  cd "/Users/shamsarafat/Claude"
  zip -r pipeline.zip restore-pipeline -x "restore-pipeline/.venv/*" "restore-pipeline/enhanced/*" "restore-pipeline/output/*"
  # then upload pipeline.zip -> datacollection/pipeline/  (dashboard or rclone)
  ```

## On the RunPod pod (per pod)
1. Start a pod: **PyTorch + CUDA** template, an RTX 4090 / A5000 (cheap, plenty).
2. Get the pipeline onto the pod, e.g. with rclone after step 3, or scp. Minimal first:
   upload just `runpod/` or the whole `pipeline.zip`, unzip into `/workspace`.
3. Create the rclone config:
   ```bash
   cd /workspace/restore-pipeline/runpod
   cp rclone.conf.example rclone.conf
   nano rclone.conf        # paste your R2 Access Key ID + Secret
   ```
4. Install everything:
   ```bash
   bash setup.sh
   ```
5. Pull footage + render an episode:
   ```bash
   ./run_episode.sh ../scripts/clips-v3.txt ../output/america-1939-v3.mp3 \
                    ../output/america-1939-v3.srt out/ep1.mp4 \
                    ../music/options/solo-piano_2m04.mp3
   ```
   → final lands in `out/ep1.mp4` **and** `datacollection/output/ep1.mp4`.

## Download the result
From your Mac (or anywhere): `./r2.sh pull output/ep1.mp4 .`  — or the R2 dashboard.

---

## Cost (rough)
- RTX 4090 ~ $0.35–0.70/hr. A 10-min episode ≈ **cents to ~$1** of GPU time.
- R2 storage ~ $0.015/GB-month, **egress free**.

## Notes / gotchas
- `enhanced/` is a resumable cache — a failed run re-uses finished clips.
- B&W clips are colorized automatically (filename `CityTheP1939*`, or add `bw` as a 4th
  column in the clips manifest for other B&W reels).
- First pod run may surface a Python dep conflict (basicsr/torchvision) — setup.sh already
  patches the common one; send me any error and I'll fix it.
