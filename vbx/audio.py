"""Detect which syllable of a spoken word carries primary stress.

Signal-processing pipeline (numpy only):
  1. read WAV -> mono float samples
  2. energy envelope (dB), trim silence
  3. split into the expected number of syllables at energy valleys
     (falls back to equal parts, with a warning, if the peaks are unclear)
  4. per syllable: peak energy, mean pitch (autocorrelation), duration
  5. z-score each cue across syllables, add them, pick the maximum

This is a PILOT-grade detector. It is validated here only on synthetic signals.
Before using it for research, check it against human-labelled recordings.
"""
from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

MAX_SECONDS = 15.0


@dataclass
class StressResult:
    position: Optional[int]                 # 1-based; None if no decision
    scores: List[float] = field(default_factory=list)
    syllables: List[dict] = field(default_factory=list)
    confidence: float = 0.0                 # margin between best and second-best score
    warnings: List[str] = field(default_factory=list)


def read_wav_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    """PCM WAV bytes -> (mono float32 in [-1, 1], sample rate)."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            if n > sr * MAX_SECONDS:
                raise ValueError(f"Record just one word, up to {MAX_SECONDS:g} seconds.")
            if sr > 96000 or ch > 8:
                raise ValueError("Use a mono or stereo WAV at 16–96 kHz.")
            raw = w.readframes(n)
            if len(raw) != n * ch * width:
                raise ValueError("Incomplete WAV. Record the word again.")
    except (wave.Error, EOFError) as e:
        raise ValueError(f"Could not read this as a PCM WAV file ({e}). "
                         "Record or export 16-bit PCM WAV.") from e
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype="u1").astype(np.float32) - 128.0) / 128.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        x = vals.astype(np.float32) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{8 * width}-bit WAV is not supported. Use 16-bit PCM.")
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    if sr < 8000:
        raise ValueError(f"Sample rate {sr} Hz is too low. Use at least 16000 Hz.")
    return x, sr


def check_recording(x: np.ndarray, sr: int) -> Tuple[float, str]:
    """Return peak level (0–1) and a blocking warning, if any."""
    if x.size < 0.15 * sr or not np.isfinite(x).all():
        return 0.0, "Clip too short. Start recording before you speak."
    levels = np.abs(x - np.mean(x))
    peak = float(np.max(levels))
    if peak < 0.01 or np.count_nonzero(levels > 0.005) < 0.015 * sr:
        return peak, "Almost silent. Check your input device and move closer to the microphone."
    if np.mean(np.abs(x) > 0.98) > 0.01:
        return peak, "Audio is clipping. Move back or lower your microphone level."
    return peak, ""


def _frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _pitch(frame: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 400.0) -> Optional[float]:
    f = frame - frame.mean()
    if np.sqrt(np.mean(f ** 2)) < 1e-4:
        return None
    ac = np.correlate(f, f, mode="full")[len(f) - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(ac) - 1)
    if hi <= lo + 1:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return float(sr / lag) if ac[lag] > 0.3 else None


def _smooth(v: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return v
    padded = np.pad(v, (n // 2, (n - 1) // 2), mode="edge")
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def detect_stress(x: np.ndarray, sr: int, n_syllables: int) -> StressResult:
    res = StressResult(position=None)
    if n_syllables < 2:
        res.warnings.append("Stress needs a word of at least 2 syllables.")
        return res
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.isfinite(x).all():
        res.warnings.append("Empty or invalid audio.")
        return res
    if x.size / sr > MAX_SECONDS:
        res.warnings.append(f"Recording is longer than {MAX_SECONDS:.0f} s; say one word only.")
        return res
    if np.max(np.abs(x)) < 0.01:
        res.warnings.append("Recording is almost silent. Move closer to the microphone.")
        return res
    if np.mean(np.abs(x) > 0.98) > 0.01:
        res.warnings.append("Recording is clipped (too loud). Pitch and energy cues may be unreliable.")

    size, hop = int(0.040 * sr), int(0.010 * sr)
    fr = _frames(x, size, hop)
    rms = np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    env = _smooth(db, 5)
    active = np.where(env > env.max() - 30.0)[0]
    if active.size < n_syllables * 4:
        res.warnings.append("Speech is too short to split into syllables.")
        return res
    a, b = int(active[0]), int(active[-1]) + 1
    seg = env[a:b]

    # peaks = candidate syllable nuclei
    minsep = max(3, int(0.08 / 0.010))
    cand = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    peaks: List[int] = []
    for i in sorted(cand, key=lambda j: -seg[j]):
        if all(abs(i - p) >= minsep for p in peaks):
            peaks.append(i)
    peaks = sorted(peaks)

    def prominence(i):
        left = seg[: i + 1][::-1]
        right = seg[i:]
        lmin = left[: next((k for k, v in enumerate(left) if v > seg[i] + 1e-9), len(left))].min()
        rmin = right[: next((k for k, v in enumerate(right) if v > seg[i] + 1e-9), len(right))].min()
        return seg[i] - max(lmin, rmin)

    good = [p for p in peaks if prominence(p) >= 3.0]
    if len(good) > n_syllables:
        good = sorted(sorted(good, key=lambda j: -prominence(j))[:n_syllables])
    if not good or np.ptp(seg) < 4.0:
        res.warnings.append("Inconclusive. No clear syllable peaks. Record one word away from background noise.")
        return res
    if len(good) == n_syllables:
        cuts = [0] + [int(g1 + np.argmin(seg[g1:g2 + 1])) for g1, g2 in zip(good[:-1], good[1:])] + [len(seg)]
    else:
        res.warnings.append(f"Found {len(good)} energy peaks but expected {n_syllables}; "
                            "syllable boundaries are approximate.")
        cuts = [int(round(i * len(seg) / n_syllables)) for i in range(n_syllables + 1)]

    rows = []
    for s in range(n_syllables):
        lo, hi = a + cuts[s], a + max(cuts[s + 1], cuts[s] + 1)
        energy = float(db[lo:hi].max())
        dur = (hi - lo) * 0.010
        f0s = []
        for j in range(lo, hi):
            if db[j] > db[lo:hi].max() - 12.0:
                p = _pitch(fr[j], sr)
                if p:
                    f0s.append(p)
        rows.append({"syllable": s + 1, "energy_db": energy, "duration_s": dur,
                     "f0_hz": float(np.median(f0s)) if len(f0s) >= 2 else None})

    def z(vals, floor):
        """z-score with a minimum spread, so tiny differences are not blown up."""
        v = np.array(vals, dtype=float)
        return (v - v.mean()) / max(v.std(), floor)

    # floors = smallest differences worth treating as real cues
    zs = z([r["energy_db"] for r in rows], 2.0) + z([r["duration_s"] for r in rows], 0.03)
    f0 = [r["f0_hz"] for r in rows]
    if sum(v is not None for v in f0) >= max(2, n_syllables - 1):
        mean_f0 = np.mean([w for w in f0 if w is not None])
        semis = [12 * np.log2((v if v is not None else mean_f0) / 100.0) for v in f0]
        zs = zs + z(semis, 1.5)
    else:
        if not any(v is not None for v in f0):
            res.warnings.append("Inconclusive. No voiced syllables detected. Please record again.")
            return res
        res.warnings.append("Pitch could not be tracked reliably. Using energy and duration only.")
    order = np.argsort(-zs)
    res.position = int(order[0]) + 1
    res.scores = [float(v) for v in zs]
    res.syllables = rows
    res.confidence = float(zs[order[0]] - zs[order[1]])
    if res.confidence < 0.5:
        res.position = None
        res.warnings.append("Inconclusive. Low confidence: the two strongest syllables are close. "
                            "Repeat the recording or check by ear.")
    return res


def transcribe_wav_bytes(data: bytes) -> Optional[str]:
    """Recognize the spoken word from WAV bytes silently when SpeechRecognition + network are available."""
    try:
        import speech_recognition as sr  # type: ignore
        rec = sr.Recognizer()
        rec.operation_timeout = 6
        with sr.AudioFile(io.BytesIO(data)) as src:
            audio_data = rec.record(src)
        text = rec.recognize_google(audio_data, language="en-US")
        words = [w.strip(".,!?\"'").lower() for w in str(text).split() if w.strip()]
        return words[0] if words else None
    except Exception:  # noqa: BLE001
        return None


def explain_difference(res: StressResult, expected_pos: Optional[int], word: str = "",
                       syl_parts: Optional[List[str]] = None,
                       alt_positions: Optional[set] = None) -> List[Tuple[str, str]]:
    """Return evidence-based reasons why spoken stress differed from expected stress."""
    if res.position is None or expected_pos is None or res.position == expected_pos:
        return []

    def _lbl(pos: int) -> str:
        if syl_parts and 1 <= pos <= len(syl_parts):
            return f"Syllable {pos} (\"{syl_parts[pos - 1].upper()}\")"
        return f"Syllable {pos}"

    det_lbl, exp_lbl = _lbl(res.position), _lbl(expected_pos)
    reasons: List[Tuple[str, str]] = []

    if alt_positions and res.position in alt_positions:
        reasons.append((
            "Dictionary variant",
            f"The dictionary also records an alternate pronunciation of '{word}' with primary stress on {det_lbl}.",
        ))

    by_syl = {int(r["syllable"]): r for r in res.syllables}
    det_r, exp_r = by_syl.get(res.position), by_syl.get(expected_pos)
    if det_r and exp_r:
        cues = []
        de = det_r["energy_db"] - exp_r["energy_db"]
        if de > 2.0:
            cues.append(f"{de:.1f} dB louder")
        dd = det_r["duration_s"] - exp_r["duration_s"]
        if dd > 0.03:
            cues.append(f"{dd:.2f} s longer")
        if det_r.get("f0_hz") and exp_r.get("f0_hz"):
            df0 = det_r["f0_hz"] - exp_r["f0_hz"]
            if df0 > 8.0:
                cues.append(f"{df0:.0f} Hz higher pitch")
        if cues:
            reasons.append((
                "Measured voice cues",
                f"In your recording, {det_lbl} scored higher than {exp_lbl} because it was " + ", ".join(cues) + ".",
            ))
        if de > 10.0 and res.position < expected_pos:
            reasons.append((
                "Volume drop / trailing off",
                f"Volume dropped sharply ({de:.1f} dB) toward the end of the word, making {exp_lbl} much quieter than the opening.",
            ))

    if any("energy peaks" in w for w in res.warnings):
        reasons.append((
            "Syllable boundary estimate",
            "Automatic peak detection did not find clean energy valleys between every syllable, so syllable boundaries were approximated.",
        ))

    reasons.append((
        "Accent & English variety",
        "The baseline dictionary uses General American English. Speakers of Indian English, British English, or other regional accents often stress different syllables (for example, initial stress on greetings or borrowed words).",
    ))
    reasons.append((
        "Tone, emotion & emphasis",
        "Speaking style changes stress: a firm greeting, exclamation, or falling tone emphasizes earlier syllables, while surprise or a rising question tone lifts later syllables.",
    ))
    return reasons
