#!/usr/bin/env python3
"""
build_bed.py — build ONE continuous music bed from a cue sheet, so a video can
use different music for different emotional sections (crossfaded at the joins).

Cue file: one line per section, in order:
    TRACK_PATH   START_SEC
Lines starting with # ignored. First START should be 0. Each track plays from
its START until the next cue's START (last one runs to --duration). Short tracks
are looped. Sections crossfade over --xfade seconds.

Usage:
    python3 build_bed.py --cues cues.txt --duration 109.7 --out bed.mp3
"""
import os, sys, argparse, subprocess, tempfile, shutil

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-1500:]); raise SystemExit("ffmpeg failed")
    return p.stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--xfade", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cues = []
    for line in open(args.cues):
        line = line.strip()
        if not line or line.startswith("#"): continue
        parts = line.rsplit(None, 1)
        cues.append((parts[0], float(parts[1])))
    cues.sort(key=lambda c: c[1])
    if not cues: raise SystemExit("no cues")
    n = len(cues); xf = args.xfade

    work = tempfile.mkdtemp(prefix="bed.")
    try:
        segs = []
        for i, (track, start) in enumerate(cues):
            end = cues[i+1][1] if i+1 < n else args.duration
            span = end - start
            # extend by xfade on the side(s) that join a neighbour
            seg_len = span + (xf if i < n-1 else 0)
            seg = os.path.join(work, f"s{i}.wav")
            # loop the track to be safe, trim to seg_len, fade in (first) / out (last)
            af = []
            if i == 0: af.append(f"afade=t=in:d={min(xf,seg_len):.2f}")
            if i == n-1: af.append(f"afade=t=out:st={max(0,seg_len-xf):.2f}:d={xf:.2f}")
            afs = (",".join(af)) if af else "anull"
            run(["ffmpeg","-nostdin","-loglevel","error","-y","-stream_loop","-1",
                 "-i", track, "-t", f"{seg_len:.3f}", "-af", afs, "-ar","44100","-ac","2", seg])
            segs.append(seg)

        if n == 1:
            shutil.copy(segs[0], args.out if args.out.endswith(('.wav',)) else work+"/one.wav")
            run(["ffmpeg","-nostdin","-loglevel","error","-y","-i",segs[0],
                 "-t", f"{args.duration:.3f}","-c:a","libmp3lame","-b:a","192k",args.out])
        else:
            # chain acrossfade
            cur = segs[0]
            for i in range(1, n):
                nxt = os.path.join(work, f"x{i}.wav")
                run(["ffmpeg","-nostdin","-loglevel","error","-y","-i",cur,"-i",segs[i],
                     "-filter_complex", f"[0][1]acrossfade=d={xf}:c1=tri:c2=tri[a]",
                     "-map","[a]", nxt])
                cur = nxt
            run(["ffmpeg","-nostdin","-loglevel","error","-y","-i",cur,
                 "-t", f"{args.duration:.3f}","-c:a","libmp3lame","-b:a","192k",args.out])

        d = run(["ffprobe","-v","error","-show_entries","format=duration",
                 "-of","default=noprint_wrappers=1:nokey=1", args.out]).strip()
        print(f">> music bed: {args.out}  ({d}s, {n} sections)")
    finally:
        shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    main()
