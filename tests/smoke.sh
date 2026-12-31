#!/usr/bin/env bash
# End-to-end smoke test on a small generated clip: prep -> (transcribe) -> face track -> build -> approval sheet ->
# preview -> render -> no-music version -> qa. Needs no recording and no API key. In Git Bash on Windows the clip has a
# spoken sentence (the built-in Windows voice) when whisper is installed; elsewhere it is a tone with fixed word times.
#
#   bash tests/smoke.sh [work-dir]
set -euo pipefail
S="$(cd "$(dirname "$0")/.." && pwd)"
source "$S/scripts/lib/venv.sh"
W="${1:-$(mktemp -d)}"; mkdir -p "$W"
P="$W/my reel"; mkdir -p "$P/build"          # a space in the path, as in "C:\Users\First Last"
if is_win; then PYTHON=python; else PYTHON=python3; fi
step() { echo; echo "=== $1 ($SECONDS s)"; }

step "generate a 4 s portrait clip"
speech=""
if is_win && command -v whisper >/dev/null; then
  speech="$W/speech.wav"
  SPEECH_OUT="$(cygpath -w "$speech")" powershell.exe -NoProfile -Command \
    'Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SetOutputToWaveFile($env:SPEECH_OUT); $s.Speak("This is a short test video for the editor. It should render on Windows."); $s.Dispose()'
  a=(-i "$speech")
else
  a=(-f lavfi -i "sine=f=300:r=48000:d=4,volume=0.5")
fi
ffmpeg -v error -y -f lavfi -i "testsrc2=s=540x960:r=30:d=4" "${a[@]}" -af apad -t 4 -c:v libx264 \
  -threads "$(cat "$S/scripts/X264_THREADS")" -preset ultrafast -pix_fmt yuv420p -c:a aac "$W/IMG 0001.mov"

step "prep.sh"
bash "$S/scripts/prep.sh" "$W/IMG 0001.mov" "$P"
[ -s "$P/assets/talk.mp4" ]

step "rawcut_prep.sh"
bash "$S/scripts/rawcut_prep.sh" "$W/IMG 0001.mov" "$W/raw cut"

step "words"
if [ -n "$speech" ]; then
  "$PYTHON" "$S/scripts/transcribe.py" "$P/assets/talk.mp4" --out "$P/build/words.whisper.json" --lang en --model tiny.en
else
  "$PYTHON" - "$P/build/words.whisper.json" <<'PY'
import json, sys
ws = [{"word": " " + w, "start": 0.2 + i * 0.4, "end": 0.55 + i * 0.4, "probability": 1} for i, w in enumerate("this is a short test video for you".split())]
json.dump({"segments": [{"text": "".join(w["word"] for w in ws), "start": 0.2, "end": ws[-1]["end"], "words": ws}]}, open(sys.argv[1], "w"))
PY
fi

step "face_track.py"
"$PYTHON" "$S/scripts/face_track.py" "$P/assets/talk.mp4" --out "$P/build/face.json"

step "build.mjs"
ffmpeg -v error -y -f lavfi -i "sine=f=110:r=48000:d=5" "$P/assets/bed.wav"
cat > "$P/reel.json" <<'JSON'
{"source": "assets/talk.mp4", "words": "build/words.whisper.json", "fps": 30, "outro": 0.4, "style": "clean",
 "takes": [{"a": 0.0, "b": 1.5}, {"a": 1.7, "b": 3.3}], "music": {"src": "assets/bed.wav", "db": -20}, "beats": [], "title": "smoke"}
JSON
node "$S/scripts/build.mjs" "$P"
[ -s "$P/index.html" ]

step "approval_sheet.py"
"$PYTHON" "$S/scripts/approval_sheet.py" "$P"
[ -s "$P/build/approval.html" ]

step "finals.py preview + render (+ no music)"
"$PYTHON" "$S/scripts/finals.py" preview "$P" --out "$W/finals" --code T01 --style Smoke
"$PYTHON" "$S/scripts/finals.py" render "$P" --out "$W/finals" --code T01 --style Smoke
ls -l "$W/finals"

step "finals.py qa (the B-roll people check needs a Gemini key: this step only has to finish)"
"$PYTHON" "$S/scripts/finals.py" qa "$P" --out "$W/finals" --code T01 --style Smoke

step "check the files"
rc=0
for f in "T01 - Smoke (preview)" "T01 - Smoke" "T01 - Smoke (no music)"; do
  if [ ! -s "$W/finals/$f.mp4" ]; then echo "MISSING $f.mp4"; tail -25 "$W/finals/$f.log" 2>/dev/null || true; rc=1; continue; fi
  got=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=width,height,nb_read_packets -of csv=p=0 "$W/finals/$f.mp4" | tr -d '\r')
  aud=$(ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$W/finals/$f.mp4" | tr -d '\r')
  echo "$f.mp4: $got $aud"
  case "$f" in *preview*) want="720,1280,105";; *) want="1080,1920,105";; esac      # (1.5 + 1.6 + 0.4) s x 30 fps
  [ "${got%,}" = "$want" ] && [ -n "$aud" ] || { echo "  want $want and an audio stream"; rc=1; }
done
[ -s "$W/finals/T01 - Smoke.qa.json" ] || { echo "MISSING the QA report"; tail -25 "$W/finals/T01 - Smoke.qa.log" || true; rc=1; }
[ "$rc" = 0 ] && echo "SMOKE OK ($SECONDS s)"
exit $rc
