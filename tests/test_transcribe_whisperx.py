#!/usr/bin/env python3
"""transcribe.py --backend whisperx with a fake whisperx module (no models, no network; needs ffmpeg and python3 stdlib).

    python3 tests/test_transcribe_whisperx.py

Checks the output file against the whisper json's keys, words that come back without a time (missing, NaN, or a copy of a
neighbour's time, which has no score), a segment that failed to align, the processor defaults, and the error messages.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPT = os.path.join(REPO, "scripts", "transcribe.py")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import transcribe as T  # noqa: E402

SEG_KEYS = {"id", "seek", "start", "end", "text", "tokens", "temperature", "avg_logprob", "compression_ratio", "no_speech_prob", "words"}
FAKE = '''
import json, os
def load_audio(p): return [0.0] * 16000 * 6
class M:
    def transcribe(self, audio, batch_size=None): return {"segments": [{"text": " hi", "start": 0.0, "end": 6.0}], "language": "en"}
def load_model(name, device, compute_type=None, language=None):
    json.dump([name, device, compute_type, language], open(os.environ["FAKE_LOG"], "w")); return M()
def load_align_model(language_code, device): return None, {}
def align(segs, model, meta, audio, device):
    return {"segments": [{"text": "It cost 20 dollars.", "start": 1.0, "end": 2.5, "words": [
        {"word": "It", "start": 1.0, "end": 1.2, "score": .9}, {"word": "cost", "start": 1.3, "end": 1.6, "score": .8},
        {"word": "20"}, {"word": "dollars.", "start": 2.1, "end": 2.5, "score": .7}]}]}
'''


def w(word, a=None, b=None, score=0.9):
    d = {"word": word}
    if a is not None:
        d.update(start=a, end=b)
        if score is not None:
            d["score"] = score
    return d


def conv(*segs, lang="en", dur=20.0):
    data, n = T.from_whisperx({"segments": [dict(text=" ".join(x["word"] for x in ws) if ws else t, start=a, end=b, words=ws)
                                            for t, a, b, ws in segs]}, lang, dur)
    return data, n, [x for s in data["segments"] for x in s["words"]]


class Convert(unittest.TestCase):
    def ordered(self, ws):
        for x in ws:
            self.assertGreater(x["end"], x["start"], x)
        for p, q in zip(ws, ws[1:]):
            self.assertLessEqual(p["end"], q["start"] + 1e-6, (p, q))

    def test_timed_words_kept(self):
        d, n, ws = conv(("", 1, 2, [w("Hello", 1.0, 1.4), w("there.", 1.5, 2.0)]))
        self.assertEqual((n, d["text"]), (0, " Hello there."))
        self.assertEqual(ws[0], {"word": " Hello", "start": 1.0, "end": 1.4, "probability": 0.9})
        self.assertEqual(set(d["segments"][0]), SEG_KEYS)

    def test_middle_first_last(self):
        for miss in range(3):
            words = [w("one", 1.0, 1.3), w("two", 1.6, 1.9), w("three", 2.2, 2.6)]
            words[miss] = w(words[miss]["word"])
            _, n, ws = conv(("", 1, 2.6, words))
            self.assertEqual((n, ws[miss]["probability"]), (1, 0.0))
            self.ordered(ws)

    def test_copied_or_nan_time_is_untimed(self):
        for bad in (w("20", 1.3, 1.6, None), w("20", float("nan"), float("nan"))):
            _, n, ws = conv(("", 1, 2.5, [w("cost", 1.3, 1.6), bad, w("dollars", 2.1, 2.5)]))
            self.assertEqual((n, ws[1]["start"], ws[1]["end"]), (1, 1.6, 2.1))

    def test_no_room_shares_the_neighbour(self):
        for words in ([w("cost", 1.0, 1.6), w("20"), w("now", 1.6, 2.0)], [w("20"), w("now", 0.0, 0.5)]):
            _, n, ws = conv(("", 0, 2, words))
            self.assertEqual(n, 1)
            self.ordered(ws)

    def test_estimate_stays_by_its_own_sentence(self):
        _, _, ws = conv(("", 1, 2, [w("Done.", 1.0, 2.0)]), ("", 10, 11, [w("20"), w("more", 10.0, 10.5)]))
        self.assertEqual((ws[1]["start"], ws[1]["end"]), (9.0, 10.0))
        self.ordered(ws)

    def test_segment_without_words(self):
        d, n, ws = conv(("", 0, 1, [w("Hi.", 0.2, 0.8)]), ("100 % 200", 3.0, 6.0, []))
        self.assertEqual((n, len(ws), ws[1]["start"], ws[-1]["end"]), (3, 4, 3.0, 6.0))
        self.ordered(ws)

    def test_no_space_language(self):
        _, _, ws = conv(("", 0, 1, [w("你", 0.1, 0.3), w("好", 0.3, 0.6)]), lang="zh")
        self.assertEqual([x["word"] for x in ws], ["你", "好"])


class Cli(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        d = self.d = self.td.name
        self.wav, self.out, self.log = (os.path.join(d, x) for x in ("a.wav", "o.json", "log.json"))
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", self.wav], check=True)

    def tearDown(self):
        self.td.cleanup()

    def run_cli(self, *args, fake=True, **env):
        e = {**{k: v for k, v in os.environ.items() if k != "WHISPERX_PY"}, "FAKE_LOG": self.log, **env}
        if fake:
            Path(self.d, "whisperx.py").write_text(FAKE)
            e["PYTHONPATH"] = self.d
        return subprocess.run([sys.executable, SCRIPT, self.wav, "--out", self.out, *args], env=e, cwd=self.d, capture_output=True, text=True)

    def test_end_to_end(self):
        r = self.run_cli("--backend", "whisperx", "--lang", "en")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(Path(self.log).read_text()), ["turbo", "cpu", "int8", "en"])
        self.assertEqual(set(json.loads(Path(self.out).read_text())), {"text", "segments", "language"})
        ws = T.load_words(self.out)
        self.assertEqual([x["w"] for x in ws], ["It", "cost", "20", "dollars."])
        self.assertEqual((ws[2]["a"], ws[2]["b"]), (1.6, 2.1))
        self.assertIn("4 words", r.stdout)

    @unittest.skipIf(T.has_whisperx(), "whisperx is installed in this python")
    def test_missing(self):
        nowhere = os.path.join(self.d, "none")
        r = self.run_cli("--backend", "whisperx", fake=False, WHISPERX_PY=nowhere)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pip install whisperx", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_bad_options(self):
        self.assertIn("needs --device cuda", self.run_cli("--backend", "whisperx", "--compute-type", "float16").stderr)
        self.assertIn("whisperx only", self.run_cli("--device", "cuda").stderr)


if __name__ == "__main__":
    unittest.main()
