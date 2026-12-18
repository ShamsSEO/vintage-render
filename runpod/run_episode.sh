#!/usr/bin/env bash
#
# run_episode.sh — full episode on RunPod: pull from R2 -> colorize+4K each clip
# (CUDA) -> assemble (voice+subs+music) -> push final to R2.
#
# Run on the pod (after setup.sh and rclone.conf are in place):
#   ./run_episode.sh MANIFEST VOICE SRT OUT [MUSIC]
# e.g.
#   ./run_episode.sh ../scripts/clips-v3.txt ../output/america-1939-v3.mp3 \
#                    ../output/america-1939-v3.srt out/ep1.mp4 ../music/options/solo-piano_2m04.mp3
#
# NOTE: no `-e` — the enhance loop handles per-clip failures itself (retry + fallback),
# and the skip-check's ffprobe returns non-zero on a not-yet-made clip, which must NOT abort.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"          # pipeline root (has assemble.py, scripts/, etc.)

MANIFEST="${1:?manifest required}"
VOICE="${2:?voice required}"
SRT="${3:?srt required}"
OUT="${4:?out required}"
MUSIC="${5:-}"

FOOTAGE="${FOOTAGE_DIR:-$ROOT/footage}"
ENH="$ROOT/enhanced"
RES="${RES:-4k}"
mkdir -p "$ENH" "$(dirname "$OUT")"

# 0. ensure footage present (pull from R2 if the dir is empty)
if [ -z "$(ls -A "$FOOTAGE" 2>/dev/null || true)" ]; then
  echo "==> footage dir empty, pulling from R2 footage/ ..."
  "$HERE/r2.sh" pull footage/ "$FOOTAGE/"
fi

# 1. enhance each clip (resumable). Colorize if 4th field is 'bw' OR filename looks B&W.
echo "==> enhancing clips (CUDA)"
i=0
while IFS= read -r line; do
  line="${line#"${line%%[![:space:]]*}"}"
  [[ -z "$line" || "$line" == \#* ]] && continue
  set -- $line
  file="$1"; start="$2"; dur="$3"; flag="${4:-}"
  co=""
  if [[ "$flag" == "bw" || "$file" == CityTheP1939* ]]; then co="--colorize"; fi
  idx="$(printf '%02d' "$i")"
  nf=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$ENH/c$idx.mp4" 2>/dev/null || echo 0)
  if [[ -s "$ENH/c$idx.mp4" && "${nf:-0}" =~ ^[0-9]+$ && "${nf:-0}" -gt 0 ]]; then
    echo ">>> CLIP $idx already done, skip"
  else
    rm -f "$ENH/c$idx.mp4"   # drop any truncated/invalid partial
    echo ">>> CLIP $idx : $file ${start}s +${dur}s ${co:+[colorize]}"
    if ! python "$HERE/enhance_fast.py" --input "$FOOTAGE/$file" --start "$start" --dur "$dur" $co \
         --scale 4 --out "$ENH/c$idx.mp4"; then
      echo ">>> CLIP $idx failed, retry with smaller batch"
      rm -f "$ENH/c$idx.mp4"
      ENH_BATCH=2 python "$HERE/enhance_fast.py" --input "$FOOTAGE/$file" --start "$start" --dur "$dur" $co \
        --scale 4 --out "$ENH/c$idx.mp4" || echo ">>> CLIP $idx still failed; assemble will fall back to raw footage"
    fi
  fi
  # SAVE EACH CLIP TO R2 IMMEDIATELY so GPU work is never lost, even if assembly fails later
  if [[ -s "$ENH/c$idx.mp4" ]]; then
    "$HERE/r2.sh" push "$ENH/c$idx.mp4" "output/clips/" && echo ">>> CLIP $idx saved to R2 output/clips/c$idx.mp4"
  fi
  i=$((i+1))
done < "$MANIFEST"
echo "==> enhanced $i clips (all saved to R2 output/clips/)"

# ENHANCE-ONLY mode: pod's job is just to produce clips into R2; the Mac assembles.
if [[ "${ENHANCE_ONLY:-0}" == "1" ]]; then
  echo "==> ENHANCE_ONLY: $i clips in R2 output/clips/ — skipping assembly (Mac will assemble)"
  echo "ENHANCE-ONLY DONE ✅"
  exit 0
fi

# 2. assemble (voice + burned subs + music) — reuses assemble.py
echo "==> assembling"
MARGS=()
[[ -n "$MUSIC" ]] && MARGS=(--music "$MUSIC" --music-vol 0.10)
python "$ROOT/assemble.py" --clipsdir "$ENH" --clips "$MANIFEST" --footage-dir "$FOOTAGE" \
  --voice "$VOICE" --srt "$SRT" --res "$RES" "${MARGS[@]+"${MARGS[@]}"}" --out "$OUT"

# 3. push final to R2
echo "==> uploading to R2 output/"
"$HERE/r2.sh" push "$OUT" "output/"
echo "FINAL ✅ -> $OUT  (and R2: datacollection/output/$(basename "$OUT"))"
