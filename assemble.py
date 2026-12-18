#!/usr/bin/env python3
"""
assemble.py — build a finished episode from clips + narration + burned subtitles (+ music).

Video = clips (blurred-pad to 1080p) laid under the narration, trimmed to the
voice length. Subtitles are rendered with PIL and burned in via ffmpeg overlay
(works without libass). Audio = voice (+ optional ducked music).

Usage:
  python3 assemble.py --voice output/america-1939.mp3 --srt output/america-1939.srt \
                      --out output/america-1939_DRAFT.mp4
  (add --music path/to/track.mp3 to include background music)
  (add --clips scripts/clips.txt to override the auto clip list)

Clips file format (one per line):   FILENAME  START_SEC  DUR_SEC
Lines starting with # are ignored. FILENAME is relative to --footage-dir.
"""
import os, sys, json, subprocess, tempfile, shutil, argparse, re

HERE = os.path.dirname(os.path.abspath(__file__))

# --- auto clip selection (A): matched to the America-1939 narration beats ---
DEFAULT_CLIPS = [
    ("CityTheP1939.mp4", 690, 11),   # opening: town / river
    ("CityTheP1939.mp4", 300, 11),   # everyday town life
    ("middleton_family_at_the_worlds_fair_1939.mp4", 600, 11),   # home / family
    ("middleton_family_at_the_worlds_fair_1939.mp4", 2950, 11),  # kitchen
    ("Medicusc1939_2.mp4", 340, 12),  # World's Fair crowd (color)
    ("Medicusc1939_2.mp4", 800, 12),  # World's Fair (color)
    ("middleton_family_at_the_worlds_fair_1939.mp4", 1640, 12),  # Fair exhibit
    ("CityTheP1939.mp4", 500, 12),   # industry / work
    ("middleton_family_at_the_worlds_fair_1939.mp4", 2300, 12),  # closing
]

W, H = 1920, 1080


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-2000:])
        raise SystemExit(f"command failed: {' '.join(cmd[:6])} ...")
    return p.stdout


def dur_of(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", path])
    return float(out.strip())


def has_video(path):
    # Valid == has a video stream that actually DECODES to >0 frames.
    # (A 0-frame/corrupt mp4 still reports codec_type=video, so we count frames.)
    if not os.path.exists(path) or os.path.getsize(path) < 5000:
        return False
    p = subprocess.run(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0", path],
        capture_output=True, text=True)
    try:
        return int(p.stdout.strip()) > 0
    except Exception:
        return False


def find_font():
    for p in [
        # macOS
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        # Linux (RunPod)
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(p):
            return p
    return None


def parse_srt(path):
    cues = []
    blocks = re.split(r"\n\s*\n", open(path, encoding="utf-8").read().strip())
    for b in blocks:
        lines = [l for l in b.splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        ti = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if ti is None:
            continue
        a, bb = lines[ti].split("-->")
        def to_s(t):
            t = t.strip().replace(",", ".")
            h, m, s = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
        text = " ".join(lines[ti + 1:]).strip()
        cues.append((to_s(a), to_s(bb), text))
    return cues


def render_cue_png(text, font_path, out_png):
    from PIL import Image, ImageDraw, ImageFont
    f = W / 1920.0                      # scale with resolution (so 4K subs look right)
    band_h = int(220 * f)
    img = Image.new("RGBA", (W, band_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    size = int(52 * f)
    stroke = max(2, int(4 * f))
    font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
    # word-wrap to <= ~86% width
    words, lines, cur = text.split(), [], ""
    maxw = int(W * 0.86)
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= maxw:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lines = lines[:2]
    lh = size + int(14 * f)
    total_h = lh * len(lines)
    y = band_h - total_h - int(10 * f)
    for ln in lines:
        tw = d.textlength(ln, font=font)
        x = (W - tw) / 2
        d.text((x, y), ln, font=font, fill=(255, 255, 255, 255),
               stroke_width=stroke, stroke_fill=(0, 0, 0, 230))
        y += lh
    img.save(out_png)
    return band_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True)
    ap.add_argument("--srt")
    ap.add_argument("--music")
    ap.add_argument("--music-vol", type=float, default=0.12, help="background music volume 0-1")
    ap.add_argument("--clips")
    ap.add_argument("--clipsdir", help="use pre-rendered enhanced clips cNN.mp4 from this dir")
    ap.add_argument("--res", default="1080", help="output: 1080 (1920x1080) or 4k (3840x2160)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--footage-dir", default=os.path.expanduser("~/Downloads/1939-video"))
    ap.add_argument("--no-subs", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    global W, H
    if str(args.res).lower() in ("4k", "2160"):
        W, H = 3840, 2160
    print(f">> output resolution: {W}x{H}")

    voice_dur = dur_of(args.voice)
    print(f">> voice duration: {voice_dur:.1f}s")

    # clip list
    clips = []
    if args.clips:
        for line in open(args.clips):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            clips.append((parts[0], float(parts[1]), float(parts[2])))
    else:
        clips = DEFAULT_CLIPS
    print(f">> {len(clips)} clips (auto)" if not args.clips else f">> {len(clips)} clips")

    work = tempfile.mkdtemp(prefix="assemble.")
    try:
        # 1. normalize each clip -> blurred-pad to WxH, no audio
        norm_list = []
        for i, (fn, st, du) in enumerate(clips):
            outc = os.path.join(work, f"c{i:02d}.mp4")
            vf = (f"fps=30,split[a][b];"
                  f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},gblur=sigma=20[bg];"
                  f"[b]scale=-1:{H}:flags=lanczos[fg];"
                  f"[bg][fg]overlay=(W-w)/2:0,setsar=1,format=yuv420p[v]")
            if args.clipsdir:
                # pre-rendered, already-enhanced clip (full length, no trim)
                src = os.path.join(args.clipsdir, f"c{i:02d}.mp4")
                if has_video(src):
                    trim = ["-i", src]
                else:
                    # SAFETY NET: enhanced clip invalid -> fall back to raw footage so
                    # one bad clip never breaks the whole episode.
                    fsrc = os.path.join(args.footage_dir, fn)
                    print(f"   clip {i+1}: enhanced invalid, using RAW footage ({fn})")
                    trim = ["-ss", str(st), "-t", str(du), "-i", fsrc]
            else:
                src = os.path.join(args.footage_dir, fn)
                if not os.path.exists(src):
                    raise SystemExit(f"clip not found: {src}")
                trim = ["-ss", str(st), "-t", str(du), "-i", src]
            run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *trim,
                 "-filter_complex", vf, "-map", "[v]", "-an",
                 "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-r", "30", outc])
            norm_list.append(outc)
            print(f"   clip {i+1}/{len(clips)}: {os.path.basename(src)} [{st:.0f}s +{du:.0f}s]")

        # 2. concat
        listf = os.path.join(work, "list.txt")
        with open(listf, "w") as f:
            for c in norm_list:
                f.write(f"file '{c}'\n")
        base = os.path.join(work, "base.mp4")
        run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat",
             "-safe", "0", "-i", listf, "-t", str(voice_dur),
             "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", base])

        # 3. subtitle overlays
        img_inputs, filt, last = [], [], "[0:v]"
        if args.srt and not args.no_subs:
            font = find_font()
            cues = parse_srt(args.srt)
            print(f">> burning {len(cues)} subtitle cues (font: {os.path.basename(font) if font else 'default'})")
            idx = 1
            for (a, b, text) in cues:
                png = os.path.join(work, f"s{idx:03d}.png")
                band_h = render_cue_png(text, font, png)
                img_inputs += ["-i", png]
                y = H - band_h - 30
                nxt = f"[v{idx}]"
                filt.append(f"{last}[{idx}:v]overlay=0:{y}:enable='between(t,{a:.3f},{b:.3f})'{nxt}")
                last = nxt
                idx += 1

        # 4. audio: voice (+ music ducked) ; 5. mux
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", base]
        cmd += img_inputs
        cmd += ["-i", args.voice]
        voice_idx = 1 + (len(img_inputs) // 2)
        amap = f"{voice_idx}:a"              # plain input stream (no brackets for -map)
        if args.music:
            cmd += ["-stream_loop", "-1", "-i", args.music]
            music_idx = voice_idx + 1
            # lower music, mix under voice, cut to voice length
            filt.append(f"[{music_idx}:a]volume={args.music_vol}[mus]")
            filt.append(f"[{voice_idx}:a][mus]amix=inputs=2:duration=first:dropout_transition=0[aout]")
            amap = "[aout]"

        if filt:
            cmd += ["-filter_complex", ";".join(filt)]
            vmap = last if (args.srt and not args.no_subs) else "0:v"
            cmd += ["-map", vmap, "-map", amap]
        else:
            cmd += ["-map", "0:v", "-map", amap]

        cmd += ["-t", str(voice_dur), "-c:v", "libx264", "-crf", "19", "-preset", "slow",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", args.out]
        print(">> rendering final video...")
        run(cmd)

        d = dur_of(args.out)
        print(f"\nDONE ✅  ->  {args.out}  ({d:.1f}s, {W}x{H})")
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
