"""Synthesize real speech WAV + millisecond-exact SAPI5/WinRT viseme & syllable alignment."""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import threading
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np

# SAPI5 Viseme IDs (0..21) -> WordKin articulatory viseme poses (diphthongs split into 2 targets)
_SAPI_TO_VIS: Dict[int, List[str]] = {
    0: ["rest"],
    1: ["uh"],
    2: ["wide"],
    3: ["aw"],
    4: ["eh"],
    5: ["uh"],
    6: ["ee"],
    7: ["oo"],
    8: ["oh", "oo"],     # oʊ
    9: ["wide", "oo"],   # aʊ
    10: ["aw", "ee"],    # ɔɪ
    11: ["wide", "ee"],  # aɪ
    12: ["eh"],          # h aspirate (refined to following vowel)
    13: ["pal"],         # ɹ
    14: ["alv"],         # l
    15: ["sz"],          # s, z
    16: ["pal"],         # ʃ, ʒ, tʃ, dʒ
    17: ["th"],          # θ, ð
    18: ["fv"],          # f, v
    19: ["alv"],         # d, t, n
    20: ["vel"],         # k, g, ŋ
    21: ["bilabial"],    # p, b, m
}

_VOWEL_VIS = {"ee", "ih", "eh", "uh", "wide", "aw", "oh", "oo", "mid", "round", "smile"}
_VDUR = {
    "bilabial": 52.0, "fv": 68.0, "th": 68.0, "sz": 72.0, "alv": 52.0, "pal": 68.0, "vel": 50.0,
    "uh": 95.0, "ih": 100.0, "eh": 115.0, "ee": 128.0, "wide": 138.0, "aw": 132.0, "oh": 108.0, "oo": 112.0,
    "mid": 100.0, "round": 135.0, "smile": 122.0,
}

_PS_WORKER = r"""
$ErrorActionPreference = 'Stop'
try {
    Add-Type -AssemblyName System.Speech
    $sapi = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $sapiVoices = @($sapi.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo })
} catch {
    [Console]::Out.WriteLine('INIT_ERR')
    [Console]::Out.Flush()
    exit 1
}

$winrtOk = $false
$winrt = $null
$winrtVoices = @()
$awaitFn = $null
$streamType = $null
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime] | Out-Null
    $asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    })[0]
    $winrt = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
    $winrtVoices = @([Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices)
    $streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream]
    $awaitFn = {
        param($op)
        $m = $asTaskGeneric.MakeGenericMethod($streamType)
        $t = $m.Invoke($null, @($op))
        $t.Wait()
        return $t.Result
    }
    $winrtOk = $true
} catch {
    $winrtOk = $false
}

[Console]::Out.WriteLine('READY')
[Console]::Out.Flush()

while (($line = [Console]::In.ReadLine()) -ne $null) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $req = $line | ConvertFrom-Json
        $targetLang = [string]$req.lang

        $sapiExact = $sapiVoices | Where-Object { $_.Culture.Name -ieq $targetLang } | Select-Object -First 1
        $winrtExact = $null
        if ($winrtOk) {
            $winrtExact = $winrtVoices | Where-Object { $_.Language -ieq $targetLang } | Select-Object -First 1
        }

        $useWinrt = $false
        $exactAccent = $false
        $voiceUsed = ""

        if ($targetLang -ieq 'en-US' -and $sapiExact) {
            $sapi.SelectVoice($sapiExact.Name)
            $useWinrt = $false
            $exactAccent = $true
            $voiceUsed = $sapiExact.Name
        } elseif ($winrtExact) {
            $winrt.Voice = $winrtExact
            $useWinrt = $true
            $exactAccent = $true
            $voiceUsed = $winrtExact.DisplayName
        } elseif ($sapiExact) {
            $sapi.SelectVoice($sapiExact.Name)
            $useWinrt = $false
            $exactAccent = $true
            $voiceUsed = $sapiExact.Name
        } else {
            # Fallback when OS lacks local en-GB or en-AU voice: pick distinct voice timbre + dialect IPA/prosody
            $exactAccent = $false
            if ($targetLang -ieq 'en-AU' -and $winrtOk) {
                $mark = $winrtVoices | Where-Object { $_.DisplayName -like '*Mark*' } | Select-Object -First 1
                if ($mark) {
                    $winrt.Voice = $mark
                    $useWinrt = $true
                    $voiceUsed = $mark.DisplayName
                }
            }
            if (-not $useWinrt) {
                $zira = $sapiVoices | Where-Object { $_.Name -like '*Zira*' } | Select-Object -First 1
                if ($zira) { $sapi.SelectVoice($zira.Name); $voiceUsed = $zira.Name }
                elseif ($sapiVoices.Count -gt 0) { $sapi.SelectVoice($sapiVoices[0].Name); $voiceUsed = $sapiVoices[0].Name }
            }
        }

        $outItems = New-Object System.Collections.Generic.List[object]
        foreach ($item in $req.items) {
            if ($useWinrt) {
                $stream = $null
                if ($item.ssml) {
                    try {
                        $stream = & $awaitFn ($winrt.SynthesizeSsmlToStreamAsync([string]$item.ssml))
                    } catch {
                        throw
                    }
                } else {
                    $stream = & $awaitFn ($winrt.SynthesizeTextToStreamAsync([string]$item.text))
                }
                $ns = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
                $ms = New-Object System.IO.MemoryStream
                $ns.CopyTo($ms)
                $b64 = [Convert]::ToBase64String($ms.ToArray())
                $outItems.Add(@{ wav = $b64; vis = @() })
            } else {
                $ms = New-Object System.IO.MemoryStream
                $sapi.SetOutputToWaveStream($ms)
                $vis = New-Object System.Collections.Generic.List[object]
                $handler = {
                    param($sender, $e)
                    $vis.Add(@{
                        t = [math]::Round($e.AudioPosition.TotalMilliseconds, 2)
                        v = [int]$e.Viseme
                        d = [math]::Round($e.Duration.TotalMilliseconds, 2)
                    })
                }
                $sapi.add_VisemeReached($handler)
                try {
                    if ($item.ssml) {
                        try {
                            $sapi.SpeakSsml([string]$item.ssml)
                        } catch {
                            throw
                        }
                    } else {
                        $sapi.Speak([string]$item.text)
                    }
                } finally {
                    $sapi.remove_VisemeReached($handler)
                    $sapi.SetOutputToNull()
                }
                $b64 = [Convert]::ToBase64String($ms.ToArray())
                $outItems.Add(@{ wav = $b64; vis = $vis })
            }
        }
        $resp = @{ ok = $true; exact_accent = $exactAccent; voice = $voiceUsed; items = $outItems } | ConvertTo-Json -Depth 6 -Compress
        [Console]::Out.WriteLine($resp)
        [Console]::Out.Flush()
    } catch {
        $err = @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($err)
        [Console]::Out.Flush()
    }
}
"""

_LOCK = threading.Lock()
_PROC: Optional[subprocess.Popen] = None
_DISABLED = False


def _stop_proc() -> None:
    global _PROC
    if _PROC is not None:
        try:
            _PROC.kill()
        except Exception:  # noqa: BLE001
            pass
        _PROC = None


def _worker_line(proc, timeout=8):
    """A silent Windows speech process must not block the Streamlit session."""
    timer = threading.Timer(timeout, proc.kill)
    timer.daemon = True
    timer.start()
    try:
        return proc.stdout.readline()
    finally:
        timer.cancel()


def _ensure_worker() -> Optional[subprocess.Popen]:
    global _PROC, _DISABLED
    if _DISABLED or sys.platform != "win32" or os.environ.get("VBX_DISABLE_SAPI") == "1":
        return None
    if _PROC is not None and _PROC.poll() is None:
        return _PROC
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _PS_WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=creationflags,
        )
        assert proc.stdout is not None
        ready = _worker_line(proc).strip()
        if ready != "READY":
            _DISABLED = True
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            return None
        _PROC = proc
        return _PROC
    except Exception:  # noqa: BLE001
        _DISABLED = True
        return None


def _call_worker(payload: dict) -> Optional[dict]:
    with _LOCK:
        proc = _ensure_worker()
        if proc is None or proc.stdin is None or proc.stdout is None:
            return None
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
            proc.stdin.flush()
            raw = _worker_line(proc)
            if not raw:
                _stop_proc()
                return None
            res = json.loads(raw)
            return res if res.get("ok") else None
        except Exception:  # noqa: BLE001
            _stop_proc()
            return None


def _build_ssml(text: str, ipa: str, bcp47: str) -> str:
    clean_ipa = (ipa or "").replace(".", "").strip()
    if not clean_ipa:
        return ""
    lang = xml_escape(bcp47 or "en-US")
    ph_attr = xml_escape(clean_ipa, {'"': "&quot;", "'": "&apos;"})
    body = xml_escape(text or "word")
    inner = f'<phoneme alphabet="ipa" ph="{ph_attr}">{body}</phoneme>'
    if bcp47 == "en-GB":
        inner = f'<prosody rate="1.05" pitch="+4%">{inner}</prosody>'
    elif bcp47 == "en-AU":
        inner = f'<prosody rate="1.04" pitch="+6%">{inner}</prosody>'
    return f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{lang}">{inner}</speak>'


def _decode_pcm(raw_wav_b64: str) -> Tuple[np.ndarray, int]:
    raw_bytes = base64.b64decode(raw_wav_b64)
    with wave.open(io.BytesIO(raw_bytes), "rb") as wr:
        sr = wr.getframerate()
        ch = wr.getnchannels()
        sw = wr.getsampwidth()
        n = wr.getnframes()
        pcm = wr.readframes(n)
    if sw != 2 or n <= 0:
        return np.zeros(0, dtype=np.int16), max(16000, sr)
    arr = np.frombuffer(pcm, dtype="<i2")
    if ch > 1:
        arr = arr[: (len(arr) // ch) * ch].reshape(-1, ch).mean(axis=1).astype("<i2")
    return arr, sr


def _encode_pcm(arr: np.ndarray, sr: int) -> Tuple[str, float]:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as ww:
        ww.setnchannels(1)
        ww.setsampwidth(2)
        ww.setframerate(sr)
        ww.writeframes(arr.astype("<i2").tobytes())
    dur_ms = len(arr) * 1000.0 / max(1, sr)
    return base64.b64encode(buf.getvalue()).decode("ascii"), round(dur_ms, 1)


def _trim_wav_b64(raw_wav_b64: str, start_ms: float, end_ms: float) -> Tuple[str, float]:
    """Trim leading/trailing silence and return (trimmed_wav_b64, actual_duration_ms)."""
    arr, sr = _decode_pcm(raw_wav_b64)
    if arr.size == 0:
        return raw_wav_b64, 0.0
    i0 = max(0, min(len(arr), int(round(start_ms * sr / 1000.0))))
    i1 = max(i0 + 1, min(len(arr), int(round(end_ms * sr / 1000.0))))
    return _encode_pcm(arr[i0:i1], sr)


def _expand_sapi_events(vis_list: Sequence[dict]) -> Tuple[List[dict], float, float]:
    """Normalize SAPI VisemeReached events: detect speech window, separate diphthong timings."""
    if not vis_list:
        return [], 0.0, 400.0
    non_zero = [ev for ev in vis_list if int(ev.get("v", 0)) != 0]
    if not non_zero:
        return [], 0.0, 400.0

    first_t = float(non_zero[0]["t"])
    last_ev = non_zero[-1]
    last_end = float(last_ev["t"]) + max(40.0, float(last_ev.get("d", 80.0)))
    for ev in vis_list:
        if int(ev.get("v", 0)) == 0 and float(ev["t"]) > float(last_ev["t"]):
            last_end = float(ev["t"])
            break

    trim_start = max(0.0, first_t - 24.0)
    trim_end = last_end + 48.0

    expanded: List[dict] = []
    prev_t = -1.0
    prev_d = 0.0
    for idx, ev in enumerate(non_zero):
        t = float(ev["t"])
        d = max(25.0, float(ev.get("d", 60.0)))
        vid = int(ev["v"])
        if abs(t - prev_t) < 1.0:
            t = t + prev_d
        prev_t = float(ev["t"])
        prev_d = d

        if idx + 1 < len(non_zero):
            nxt_t = float(non_zero[idx + 1]["t"])
            if nxt_t > t:
                d = min(d, max(25.0, nxt_t - t))

        rel_t = max(0.0, t - trim_start)
        targets = _SAPI_TO_VIS.get(vid, ["uh"])
        if len(targets) == 2:
            d1 = d * 0.56
            expanded.append({"t": round(rel_t, 1), "d": round(d1, 1), "vid": vid, "vis": targets[0]})
            expanded.append({"t": round(rel_t + d1, 1), "d": round(d - d1, 1), "vid": vid, "vis": targets[1]})
        else:
            expanded.append({"t": round(rel_t, 1), "d": round(d, 1), "vid": vid, "vis": targets[0]})

    return expanded, trim_start, trim_end


def _vis_score(sapi_vis: str, guide_vis: str) -> float:
    if sapi_vis == guide_vis:
        return 4.0
    sv_v = sapi_vis in _VOWEL_VIS
    gv_v = guide_vis in _VOWEL_VIS
    if sv_v and gv_v:
        return 2.0
    if (not sv_v) and (not gv_v):
        if {sapi_vis, guide_vis} <= {"alv", "sz", "th"}:
            return 2.2
        return 1.2
    return -3.0


def _align_events_to_syllables(
    events: List[dict], syl_visemes: Sequence[Sequence[str]]
) -> Tuple[List[dict], List[dict]]:
    """Monotonically align SAPI viseme events to guide syllables and refine vowel shapes."""
    if not events:
        return [], []
    g_flat: List[Tuple[int, str]] = [
        (si, v) for si, seq in enumerate(syl_visemes) for v in (seq or ["uh"])
    ]
    if not g_flat:
        for ev in events:
            ev["syl"] = 0
        return events, [{"syl": 0, "start": 0.0, "end": events[-1]["t"] + events[-1]["d"]}]

    k_n, m_n = len(events), len(g_flat)
    dp = [[-1e9] * (m_n + 1) for _ in range(k_n + 1)]
    bp: List[List[Tuple[int, int]]] = [[(0, 0)] * (m_n + 1) for _ in range(k_n + 1)]
    dp[0][0] = 0.0
    for i in range(1, k_n + 1):
        dp[i][0] = dp[i - 1][0] - 1.5
        bp[i][0] = (i - 1, 0)
    for j in range(1, m_n + 1):
        dp[0][j] = dp[0][j - 1] - 1.5
        bp[0][j] = (0, j - 1)

    for i in range(1, k_n + 1):
        sv = events[i - 1]["vis"]
        for j in range(1, m_n + 1):
            gv = g_flat[j - 1][1]
            c_diag = dp[i - 1][j - 1] + _vis_score(sv, gv)
            c_up = dp[i - 1][j] - 1.2 + (_vis_score(sv, gv) * 0.25)
            c_left = dp[i][j - 1] - 1.2
            if c_diag >= c_up and c_diag >= c_left:
                dp[i][j] = c_diag
                bp[i][j] = (i - 1, j - 1)
            elif c_up >= c_left:
                dp[i][j] = c_up
                bp[i][j] = (i - 1, j)
            else:
                dp[i][j] = c_left
                bp[i][j] = (i, j - 1)

    assign: Dict[int, int] = {}
    i, j = k_n, m_n
    while i > 0 or j > 0:
        pi, pj = bp[i][j]
        if pi == i - 1 and pj == j - 1:
            assign[i - 1] = j - 1
        elif pi == i - 1 and pj == j:
            assign[i - 1] = max(0, j - 1)
        i, j = pi, pj

    last_syl = 0
    for idx, ev in enumerate(events):
        gj = assign.get(idx)
        if gj is not None:
            si, gv = g_flat[gj]
            last_syl = max(last_syl, si)
            vid = ev["vid"]
            if vid not in (8, 9, 10, 11, 12) and ev["vis"] in _VOWEL_VIS and gv in _VOWEL_VIS:
                ev["vis"] = gv
        ev["syl"] = last_syl
    for idx, ev in enumerate(events):
        if ev["vid"] == 12 and idx + 1 < len(events) and events[idx + 1]["vis"] in _VOWEL_VIS:
            ev["vis"] = events[idx + 1]["vis"]

    n_syls = len(syl_visemes)
    syl_bounds: Dict[int, List[float]] = {}
    for ev in events:
        si = ev["syl"]
        t0, t1 = ev["t"], ev["t"] + ev["d"]
        if si not in syl_bounds:
            syl_bounds[si] = [t0, t1]
        else:
            syl_bounds[si][1] = max(syl_bounds[si][1], t1)

    ranges: List[dict] = []
    prev_end = 0.0
    for si in range(n_syls):
        if si in syl_bounds:
            s0, s1 = syl_bounds[si]
            if ranges:
                mid = (prev_end + s0) * 0.5
                ranges[-1]["end"] = round(mid, 1)
                s0 = mid
            ranges.append({"syl": si, "start": round(s0, 1), "end": round(s1, 1)})
            prev_end = s1
        else:
            est = prev_end + 80.0
            ranges.append({"syl": si, "start": round(prev_end, 1), "end": round(est, 1)})
            prev_end = est
    return events, ranges


def _pack_wav_envelope_clip(
    raw_wav_b64: str,
    syl_visemes: Sequence[Sequence[str]],
    stress: Sequence[int],
    align_syls: bool = True,
) -> dict:
    """Align guide phonemes/syllables directly onto a WinRT WAV waveform using RMS peaks/valleys."""
    arr, sr = _decode_pcm(raw_wav_b64)
    if arr.size == 0:
        return {"wav_b64": raw_wav_b64, "dur_ms": 400.0, "keys": [{"t": 0.0, "vis": "rest", "syl": -1}], "syl_ranges": []}

    x = arr.astype(np.float64) / 32768.0
    win = max(16, int(0.020 * sr))
    hop = max(8, int(0.005 * sr))
    n_frames = max(1, 1 + max(0, len(x) - win) // hop)
    rms = np.array([
        np.sqrt(np.mean(x[k * hop : k * hop + win] ** 2)) + 1e-8
        for k in range(n_frames)
    ])
    peak = float(np.max(rms))
    active = np.where(rms > peak * 0.035)[0]
    hop_ms = hop * 1000.0 / sr
    if active.size > 0:
        sp_start_ms = float(active[0]) * hop_ms
        sp_end_ms = float(active[-1] + 1) * hop_ms
    else:
        sp_start_ms, sp_end_ms = 0.0, len(x) * 1000.0 / sr

    trim_start = max(0.0, sp_start_ms - 22.0)
    trim_end = min(len(x) * 1000.0 / sr, sp_end_ms + 45.0)
    i0 = max(0, min(len(arr), int(round(trim_start * sr / 1000.0))))
    i1 = max(i0 + 1, min(len(arr), int(round(trim_end * sr / 1000.0))))
    wav_b64, dur_ms = _encode_pcm(arr[i0:i1], sr)

    lead_ms = max(0.0, sp_start_ms - trim_start)
    tail_ms = max(0.0, trim_end - sp_end_ms)
    active_span = max(80.0, dur_ms - lead_ms - tail_ms)

    n_syls = max(1, len(syl_visemes))
    # Try acoustic energy-valley cutting inside the trimmed active envelope
    cuts_ms: Optional[List[float]] = None
    if align_syls and n_syls >= 2 and active.size >= n_syls * 4:
        a0, a1 = int(active[0]), int(active[-1]) + 1
        db = 20.0 * np.log10(rms[a0:a1])
        sm = np.convolve(np.pad(db, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        minsep = max(3, int(0.075 / (hop / sr)))
        cand = [k for k in range(1, len(sm) - 1) if sm[k] >= sm[k - 1] and sm[k] > sm[k + 1]]
        peaks: List[int] = []
        for k in sorted(cand, key=lambda j: -sm[j]):
            if all(abs(k - p) >= minsep for p in peaks):
                peaks.append(k)
        peaks = sorted(peaks)
        if len(peaks) >= n_syls:
            # Pick top n_syls prominent peaks in time order
            def prom(idx: int) -> float:
                left = sm[: idx + 1][::-1]
                right = sm[idx:]
                lmin = float(np.min(left[: next((m for m, v in enumerate(left) if v > sm[idx] + 1e-9), len(left))]))
                rmin = float(np.min(right[: next((m for m, v in enumerate(right) if v > sm[idx] + 1e-9), len(right))]))
                return float(sm[idx]) - max(lmin, rmin)
            chosen = sorted(sorted(peaks, key=lambda j: -prom(j))[:n_syls])
            valleys = [int(p1 + np.argmin(sm[p1 : p2 + 1])) for p1, p2 in zip(chosen[:-1], chosen[1:])]
            cuts_ms = [lead_ms] + [round(lead_ms + (v * hop_ms), 1) for v in valleys] + [round(lead_ms + active_span, 1)]

    if cuts_ms is None:
        weights: List[float] = []
        for si in range(n_syls):
            seq = syl_visemes[si] if si < len(syl_visemes) else ["uh"]
            st = stress[si] if si < len(stress) else 0
            v_scale = 1.38 if st == 1 else (1.15 if st == 2 else 0.88)
            if si == n_syls - 1:
                v_scale *= 1.12
            w = sum(_VDUR.get(v, 100.0) * (v_scale if v in _VOWEL_VIS else 1.0) for v in seq)
            weights.append(max(60.0, w))
        tot_w = sum(weights)
        cuts_ms = [lead_ms]
        acc = lead_ms
        for w in weights:
            acc += active_span * (w / tot_w)
            cuts_ms.append(round(acc, 1))

    keys = [{"t": 0.0, "vis": "rest", "syl": -1}]
    ranges: List[dict] = []
    for si in range(n_syls):
        s0, s1 = cuts_ms[si], cuts_ms[si + 1]
        syl_idx = si if align_syls else 0
        if align_syls:
            ranges.append({"syl": si, "start": round(s0, 1), "end": round(s1, 1)})
        seq = list(syl_visemes[si]) if si < len(syl_visemes) else ["uh"]
        st = stress[si] if si < len(stress) else 0
        v_scale = 1.35 if st == 1 else (1.12 if st == 2 else 0.90)
        raw_durs = [_VDUR.get(v, 100.0) * (v_scale if v in _VOWEL_VIS else 1.0) for v in seq]
        d_tot = max(1.0, sum(raw_durs))
        cur = s0
        span = max(0.0, s1 - s0)
        # Anchor the vowel opening to a strong acoustic frame within this syllable.
        vowels = [i for i, v in enumerate(seq) if v in _VOWEL_VIS]
        if vowels and span > 60:
            a = max(0, int((s0 + trim_start - 10) / hop_ms))
            b = min(len(rms), int((s1 + trim_start - 10) / hop_ms))
            if b > a:
                peak = (a + int(np.argmax(rms[a:b]))) * hop_ms + 10 - trim_start
                mid = (sum(raw_durs[:vowels[0]]) + sum(raw_durs[vowels[0]:vowels[-1]+1]) / 2) / d_tot
                target = 0.5 * mid + 0.5 * min(.8, max(.2, (peak - s0) / span))
                def warp(u):
                    return u * target / mid if u <= mid else target + (u-mid) * (1-target) / (1-mid)
                edges = np.cumsum([0.0] + raw_durs) / d_tot
                raw_durs = np.diff([warp(u) for u in edges]) * d_tot
        for v, rd in zip(seq, raw_durs):
            d = span * (rd / d_tot)
            if v in _VOWEL_VIS:
                keys.append({"t": round(cur + d * 0.28, 1), "vis": v, "syl": syl_idx})
                keys.append({"t": round(cur + d * 0.72, 1), "vis": v, "syl": syl_idx})
            elif v == "bilabial":
                # Hold the lip closure for /p b m/ across more than one display frame.
                for fraction in (0.1, 0.85):
                    keys.append({"t": round(cur + d * fraction, 1), "vis": v, "syl": syl_idx})
            else:
                keys.append({"t": round(cur + d * 0.45, 1), "vis": v, "syl": syl_idx})
            cur += d

    if not align_syls:
        ranges = [{"syl": 0, "start": 0.0, "end": dur_ms}]
    keys.append({"t": round(dur_ms, 1), "vis": "rest", "syl": -1})
    return {"wav_b64": wav_b64, "dur_ms": dur_ms, "keys": keys, "syl_ranges": ranges}


def _pack_clip(
    item: dict,
    syl_visemes: Sequence[Sequence[str]],
    stress: Sequence[int],
    align_syls: bool = True,
) -> dict:
    raw_vis = item.get("vis") or []
    if not raw_vis:
        return _pack_wav_envelope_clip(item["wav"], syl_visemes, stress, align_syls=align_syls)

    expanded, t_start, t_end = _expand_sapi_events(raw_vis)
    wav_b64, dur_ms = _trim_wav_b64(item["wav"], t_start, t_end)
    aligned, ranges = _align_events_to_syllables(expanded, syl_visemes)
    if not align_syls:
        for ev in aligned:
            ev["syl"] = 0
        ranges = [{"syl": 0, "start": 0.0, "end": dur_ms}]

    keys = [{"t": 0.0, "vis": "rest", "syl": -1}]
    for ev in aligned:
        t0 = float(ev["t"])
        dur = max(28.0, float(ev["d"]))
        if ev["vis"] in _VOWEL_VIS:
            keys.append({"t": round(t0 + dur * 0.28, 1), "vis": ev["vis"], "syl": ev["syl"]})
            keys.append({"t": round(t0 + dur * 0.72, 1), "vis": ev["vis"], "syl": ev["syl"]})
        else:
            keys.append({"t": round(t0 + dur * 0.45, 1), "vis": ev["vis"], "syl": ev["syl"]})
    speech_end = max((k["t"] for k in keys), default=0.0) + 25.0
    end_t = max(speech_end + 45.0, dur_ms)
    keys.append({"t": round(end_t, 1), "vis": "rest", "syl": -1})
    return {"wav_b64": wav_b64, "dur_ms": dur_ms, "keys": keys, "syl_ranges": ranges}


def synthesize_card_audio(
    word: str,
    bcp47: str,
    ipa_word: str,
    ipa_syllables: Sequence[str],
    syllables: Sequence[str],
    visemes: Sequence[Sequence[str]],
    stress: Optional[Sequence[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Generate audio-locked WAV clips + forced viseme tracks with real accent voices."""
    st_list = list(stress or [0] * len(syllables))
    items = [{
        "text": word,
        "ssml": _build_ssml(word, ipa_word, bcp47),
    }]
    for i, syl in enumerate(syllables):
        isyl = ipa_syllables[i] if i < len(ipa_syllables) else ""
        items.append({
            "text": syl,
            "ssml": _build_ssml(syl, isyl, bcp47),
        })

    resp = _call_worker({"lang": bcp47, "items": items})
    if not resp or len(resp.get("items") or []) < 1:
        from . import local_voice
        try:
            resp = local_voice.synthesize(word, bcp47, syllables, ipa_syllables, st_list, _encode_pcm)
        except (ImportError, OSError, AttributeError):
            return None
        if not resp:
            return None
    raw_items = resp["items"]
    word_clip = _pack_clip(raw_items[0], visemes, st_list, align_syls=True)
    syl_clips = [
        _pack_clip(
            raw_items[i + 1],
            [visemes[i] if i < len(visemes) else ["uh"]],
            [st_list[i] if i < len(st_list) else 1],
            align_syls=False,
        )
        for i in range(min(len(syllables), len(raw_items) - 1))
    ]
    return {
        "exact_accent": bool(resp.get("exact_accent", True)),
        "voice": resp.get("voice", ""),
        "word": word_clip,
        "syllables": syl_clips,
    }
