#!/usr/bin/env python3
"""Transcribe the WHOLE recording (every take) with whisper word timestamps
and print the segment table: the take map you choose takes from.

    transcribe.py <project>/assets/talk.mp4 --out <project>/build/words.whisper.json \
        [--model turbo] [--lang en] [--raw existing.json] [--backend whisper|mlx|whisperx] [--mlx-model ~/.cache/mlxw-turbo]
        [--device cpu|cuda] [--compute-type int8|float16|...]      (whisperx only)

Times are ORIGINAL-recording seconds, the unit reel.json uses. Product names
get mangled; fix them in reel.json -> captions.fixes, not here.
Backends: whisper = the openai-whisper CLI on PATH (or $WHISPER); mlx = mlx_whisper large-v3-turbo (Apple silicon; when
this python lacks mlx_whisper the script re-runs itself in $MLXW_PY or ~/.venvs/mlxw/bin/python). The audio goes in as
16 kHz mono. Both decode anti-merge: no conditioning on previous text (else a retake is merged into one clean
sentence), temperature fallback 0/0.2/0.4 (the CLI cannot cap it: 0..1 in steps of 0.2), no_speech 0.6, compression
ratio 2.2, hallucination_silence_threshold 1.0. The fallback samples: the mlx and python-API paths seed it (repeatable
runs); the whisper CLI cannot be seeded.
whisperx = faster-whisper text + wav2vec2 forced alignment (Windows / Linux; when this python lacks whisperx the script
re-runs itself in $WHISPERX_PY, or a .venv in the current folder or the skill folder). Processor + int8 by default. The
output has the whisper json's keys, so later steps read it unchanged. Words the aligner could not time get an estimate
from their neighbours and probability 0. It has no temperature fallback and cuts speech by voice activity first, so
"tokens" is empty and "no_speech_prob" is 0.
Importable: load_words(path) (islands.json / whisper json / flat list -> [{w, a, b, p}]), asr(lang) for the per-piece
transcribers (islands_tx.py, subcheck.py).
"""
import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib

RESTART = re.compile(r"(okay,? again|let me (do|say) that again|one more time|take two|from the top|let's try again|wait,? no)", re.I)
MLXW_PY = os.path.expanduser(os.environ.get("MLXW_PY", "~/.venvs/mlxw/bin/python"))
MLX_MODEL = "~/.cache/mlxw-turbo"
COMPUTE_TYPES = ("int8", "int8_float32", "int8_float16", "float16", "float32")
NO_SPACES = ("ja", "zh")  # whisperx aligns these per character; whisper writes them without a leading space
EST_WORD = 1.0  # longest estimate, in seconds, for a word the aligner could not time
ANTI_MERGE = dict(condition_on_previous_text=False, temperature=(0.0, 0.2, 0.4), no_speech_threshold=0.6,
                  compression_ratio_threshold=2.2, hallucination_silence_threshold=1.0)


def find_whisper():
    w = os.environ.get("WHISPER") or shutil.which("whisper")
    if not w:
        sys.exit("whisper not found: pip install openai-whisper (or set WHISPER=/path/to/whisper)")
    return w


def has_mlx():
    try:
        import mlx_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_mlx(script):
    """re-run `script` (same argv) in a python that has mlx_whisper; returns False when there is none"""
    if has_mlx():
        return True
    if os.environ.get("_MLXW_REEXEC") or not os.path.exists(MLXW_PY):
        return False
    os.environ["_MLXW_REEXEC"] = "1"
    os.execv(MLXW_PY, [MLXW_PY, os.path.abspath(script)] + sys.argv[1:])


def has_whisperx():
    return importlib.util.find_spec("whisperx") is not None


def ensure_whisperx(script):
    """like ensure_mlx, for whisperx. A child process, not execv: on Windows execv returns to the shell at once"""
    if has_whisperx():
        return True
    if os.environ.get("_WHISPERX_REEXEC"):
        return False
    py = os.environ.get("WHISPERX_PY")
    skill = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.path.expanduser(py)] if py else [os.path.join(d, ".venv", *x) for d in (os.getcwd(), skill)
                                                 for x in (("Scripts", "python.exe"), ("bin", "python"))]
    for c in cands:
        if os.path.exists(c):
            env = {**os.environ, "_WHISPERX_REEXEC": "1", "PYTHONUTF8": "1"}
            if subprocess.run([c, "-c", "import importlib.util as u, sys; sys.exit(u.find_spec('whisperx') is None)"], env=env).returncode == 0:
                sys.exit(subprocess.run([c, os.path.abspath(script)] + sys.argv[1:], env=env).returncode)
    return False


def seed(backend, n=0):
    """fix the sampling PRNG: the temperature fallback samples, so unseeded runs differ (one 3-min take: 156, 200, 207 words)"""
    if backend == "mlx":
        import mlx.core as mx
        mx.random.seed(n)
    else:
        import torch
        torch.manual_seed(n)


def asr(lang, mlx_model=MLX_MODEL, whisper_model="turbo"):
    """-> (backend name, f(audio path or 16 kHz float32 array, **decode) -> whisper result dict); mlx first"""
    if has_mlx():
        import mlx_whisper
        seed("mlx")
        path = os.path.expanduser(mlx_model)
        return "mlx", lambda x, **kw: mlx_whisper.transcribe(x, path_or_hf_repo=path, language=lang, **kw)
    import whisper
    seed("whisper")
    m = whisper.load_model(whisper_model)
    return "whisper", lambda x, **kw: m.transcribe(x, language=lang, fp16=False, **kw)


def load_words(path):
    """islands.json ([{a, b, text, words: [{w, a, b, p}]}]), a whisper json ({segments: [{words: [{word, start, end}]}]})
    or a flat [{w|word, a|start, b|end}] list -> [{w, a, b, p}] in time order"""
    d = json.load(open(path))
    if isinstance(d, dict):
        return [{"w": x["word"].strip(), "a": x["start"], "b": x["end"], "p": x.get("probability", 1)}
                for s in d["segments"] for x in s.get("words") or []]
    if d and "words" in d[0]:
        return [{"w": x["w"], "a": x["a"], "b": x["b"], "p": x.get("p", 1)} for i in d for x in i["words"]]
    return [{"w": (x.get("w") or x.get("word", "")).strip(), "a": x.get("a", x.get("start")), "b": x.get("b", x.get("end")),
             "p": x.get("p", x.get("probability", 1))} for x in d]


def _num(x):
    """a finite float, or None (whisperx leaves out what it could not align; some values come back as NaN)"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _spread(ws, a, b):
    """share a..b between words, by their length"""
    n = [max(1, len(w["word"].strip())) for w in ws]
    t = a
    for i, w in enumerate(ws):
        w["start"], t = t, (b if i == len(ws) - 1 else t + (b - a) * n[i] / sum(n))
        w["end"] = t


def fill_times(segs, dur):
    """give every untimed word (start None) a time, in place; returns how many.
    A run of untimed words goes right after the timed word before it in its segment, else right before the one after it,
    never past a neighbouring word and at most EST_WORD each. With no room it shares that word's own time. A segment with
    no timed word is spread over the segment."""
    count = 0
    flat = [w for s in segs for w in s["words"]]
    pos = {id(w): i for i, w in enumerate(flat)}
    for s in segs:
        ws, i = s["words"], 0
        if ws and all(w["start"] is None for w in ws):
            a = s["start"] if s["start"] is not None else next((w["end"] for w in reversed(flat[:pos[id(ws[0])]]) if w["end"] is not None), 0.0)
            b = s["end"] if s["end"] is not None else next((w["start"] for w in flat[pos[id(ws[-1])] + 1:] if w["start"] is not None), dur)
            _spread(ws, a, max(a, b))
            count += len(ws)
            continue
        while i < len(ws):
            if ws[i]["start"] is not None:
                i += 1
                continue
            j = i
            while j < len(ws) and ws[j]["start"] is None:
                j += 1
            run, k = ws[i:j], pos[id(ws[i])]
            lo = next((w["end"] for w in reversed(flat[:k]) if w["end"] is not None), 0.0)
            hi = next((w["start"] for w in flat[k + len(run):] if w["start"] is not None), dur)
            room = min(hi - lo, EST_WORD * len(run))
            if room >= 0.05 * len(run):
                a = lo if i else hi - room
                _spread(run, a, a + room)
            elif i:
                _spread([ws[i - 1]] + run, ws[i - 1]["start"], max(ws[i - 1]["end"], hi))
            else:
                _spread(run + [ws[j]], min(ws[j]["start"], lo), ws[j]["end"])
            count += len(run)
            i = j
    return count


def from_whisperx(aligned, lang, dur):
    """whisperx.align() output -> (the whisper json's shape, number of words whose time is an estimate)"""
    sp = "" if lang in NO_SPACES else " "
    segs = []
    for s in aligned["segments"]:
        text = s["text"].strip()
        if not text:
            continue
        ws = []
        for w in s.get("words") or []:
            a, b, p = _num(w.get("start")), _num(w.get("end")), _num(w.get("score"))
            if a is None or b is None or p is None:  # no score = whisperx copied a neighbour's time onto the word
                a = b = None
            ws.append({"word": sp + w["word"].strip(), "start": a, "end": b, "probability": p if a is not None else 0.0})
        if not ws:  # the whole segment failed to align: whisperx keeps its text and returns no words
            ws = [{"word": sp + t, "start": None, "end": None, "probability": 0.0} for t in (text.split() if sp else text)]
        segs.append({"text": sp + text, "start": _num(s.get("start")), "end": _num(s.get("end")), "words": ws, "lp": _num(s.get("avg_logprob"))})
    n = fill_times(segs, dur)
    out = []
    for i, s in enumerate(segs):
        for w in s["words"]:
            w["start"], w["end"] = round(w["start"], 3), round(w["end"], 3)
        raw = s["text"].encode("utf-8")
        out.append({"id": i, "seek": 0, "start": s["words"][0]["start"], "end": s["words"][-1]["end"], "text": s["text"], "tokens": [],
                    "temperature": 0.0, "avg_logprob": s["lp"] if s["lp"] is not None else 0.0,
                    "compression_ratio": len(raw) / len(zlib.compress(raw)), "no_speech_prob": 0.0, "words": s["words"]})
    return {"text": "".join(s["text"] for s in out), "segments": out, "language": lang}, n


def run_whisperx(wav, model, lang, device="cpu", compute_type=None):
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")  # its voice detector reports usage to pyannote.ai unless told not to
    import whisperx
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            sys.exit("--device cuda: this python's torch sees no NVIDIA GPU (a processor-only torch build?). Leave --device out to use the processor")
    compute_type = compute_type or ("float16" if device == "cuda" else "int8")
    audio = whisperx.load_audio(wav)
    dur = len(audio) / 16000
    r = whisperx.load_model(model, device, compute_type=compute_type, language=lang).transcribe(audio, batch_size=8 if device == "cuda" else 1)
    lang = r.get("language") or lang
    if not r["segments"]:
        return {"text": "", "segments": [], "language": lang}
    try:
        am, meta = whisperx.load_align_model(language_code=lang, device=device)
    except ValueError as e:
        sys.exit(f"--backend whisperx: no word aligner for language '{lang}' ({e}). Use --backend whisper")
    data, n = from_whisperx(whisperx.align(r["segments"], am, meta, audio, device), lang, dur)
    if n:
        print(f"note: {n} word(s) had no time from the aligner; estimated from their neighbours (probability 0)")
    return data


def transcribe(src, model, lang, backend="whisper", mlx_model=MLX_MODEL, device="cpu", compute_type=None):
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "audio.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
        if backend == "mlx":
            import mlx_whisper
            seed("mlx")
            return mlx_whisper.transcribe(wav, path_or_hf_repo=os.path.expanduser(mlx_model), language=lang,
                                          word_timestamps=True, **ANTI_MERGE)
        if backend == "whisperx":
            return run_whisperx(wav, model, lang, device, compute_type)
        cmd = [find_whisper(), wav, "--model", model, "--word_timestamps", "True",
               "--output_format", "json", "--output_dir", td, "--fp16", "False",
               "--condition_on_previous_text", "False", "--temperature", "0", "--temperature_increment_on_fallback", "0.2",
               "--no_speech_threshold", "0.6", "--compression_ratio_threshold", "2.2", "--hallucination_silence_threshold", "1.0"]
        if lang:
            cmd += ["--language", lang]
        if sys.platform == "win32":  # whisper prints the transcript; a cp1252 console can't encode most languages -> UTF-8 mode, no printing
            subprocess.run(cmd + ["--verbose", "False"], check=True, stdout=subprocess.DEVNULL, env={**os.environ, "PYTHONUTF8": "1"})
        else:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return json.load(open(os.path.join(td, "audio.json"), encoding="utf-8"))


def main():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the take table is in the speaker's language
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="turbo")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--raw", help="reuse an existing whisper json")
    ap.add_argument("--backend", choices=("whisper", "mlx", "whisperx"), default="whisper")
    ap.add_argument("--mlx-model", default=MLX_MODEL, help="mlx_whisper model dir (large-v3-turbo)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="whisperx only (default: the processor)")
    ap.add_argument("--compute-type", choices=COMPUTE_TYPES, help="whisperx only (default: int8 on cpu, float16 on cuda)")
    a = ap.parse_args()
    if a.backend != "whisperx" and (a.device != "cpu" or a.compute_type):
        ap.error("--device and --compute-type work with --backend whisperx only")
    if a.device == "cpu" and a.compute_type in ("float16", "int8_float16"):
        ap.error(f"--compute-type {a.compute_type} needs --device cuda; on the processor use int8 (default) or float32")
    if a.backend == "mlx" and not a.raw and not ensure_mlx(__file__):
        sys.exit(f"--backend mlx: no mlx_whisper in this python or {MLXW_PY} (set MLXW_PY)")
    if a.backend == "whisperx" and not a.raw and not ensure_whisperx(__file__):
        sys.exit("--backend whisperx: whisperx is not installed in this python"
                 + (f" or in WHISPERX_PY={os.environ['WHISPERX_PY']}" if os.environ.get("WHISPERX_PY") else " or in a .venv here")
                 + ".\n  install it: python -m pip install whisperx\n  or point to the python that has it: WHISPERX_PY=/path/to/.venv/Scripts/python.exe"
                 + "\n  or leave out --backend to use openai-whisper")
    data = json.load(open(a.raw, encoding="utf-8")) if a.raw else transcribe(a.src, a.model, a.lang, a.backend, a.mlx_model, a.device, a.compute_type)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(data, open(a.out, "w", encoding="utf-8"))
    print("\n  start    end   gap  text   (original seconds; * = restart marker)")
    prev = 0.0
    for s in data["segments"]:
        t = s["text"].strip()
        if not t:
            continue
        ws = s.get("words") or []
        st = ws[0]["start"] if ws else s["start"]
        en = ws[-1]["end"] if ws else s["end"]
        mark = "*" if RESTART.search(t) else " "
        print(f"{st:7.2f} {en:7.2f} {st - prev:5.1f} {mark}{t}")
        prev = en
    n = sum(len(s.get("words") or []) for s in data["segments"])
    print(f"\n{n} words -> {a.out}")


if __name__ == "__main__":
    main()
