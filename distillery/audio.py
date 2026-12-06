"""Audio primitives: IO, resampling, filters, envelopes, reverb, mixing.

Everything is float32 stereo shaped (n, 2) at config.SR unless noted. No pydub /
pedalboard dependency — numpy + scipy + ffmpeg cover all of it, which keeps the
project runnable inside the existing essentia-explorer venv.
"""
import math
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy import signal

from . import config

SR = config.SR


# ---------------------------------------------------------------- io

def read(path, sr=SR, stereo=True):
    """Read any wav/flac soundfile can open, resampling if needed."""
    a, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if file_sr != sr:
        a = resample_to(a, file_sr, sr)
    if stereo:
        a = to_stereo(a)
    return a


def decode(path, sr=SR, start=None, dur=None):
    """ffmpeg-decode (a slice of) any media file to float32 stereo."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.4f}"]
    cmd += ["-i", str(path)]
    if dur is not None:
        cmd += ["-t", f"{dur:.4f}"]
    with tempfile.NamedTemporaryFile(suffix=".wav", dir=str(config.TMP_DIR),
                                     delete=True) as tmp:
        cmd += ["-ar", str(sr), "-ac", "2", "-c:a", "pcm_f32le", "-f", "wav", tmp.name]
        subprocess.run(cmd, check=True)
        a, _ = sf.read(tmp.name, dtype="float32", always_2d=True)
    return to_stereo(a)


def write(path, a, sr=SR, subtype="PCM_24"):
    sf.write(str(path), np.asarray(a, dtype=np.float32), sr, subtype=subtype)


def to_mp3(wav_path, mp3_path, bitrate="320k"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
                    "-b:a", bitrate, str(mp3_path)], check=True)


# ---------------------------------------------------------------- shape / level

def to_stereo(a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        return np.stack([a, a], axis=1)
    if a.shape[1] == 1:
        return np.repeat(a, 2, axis=1)
    return a[:, :2]


def mono(a):
    a = np.asarray(a, dtype=np.float32)
    return a if a.ndim == 1 else a.mean(axis=1)


def dbfs(a):
    m = mono(a)
    if not m.size:
        return -np.inf
    r = float(np.sqrt(np.mean(m.astype(np.float64) ** 2)))
    return 20 * math.log10(r) if r > 1e-12 else -np.inf


def peak_dbfs(a):
    p = float(np.max(np.abs(a))) if np.size(a) else 0.0
    return 20 * math.log10(p) if p > 1e-12 else -np.inf


def db2lin(db):
    return float(10 ** (db / 20.0))


def gain_db(a, db):
    return (np.asarray(a, dtype=np.float32) * db2lin(db)).astype(np.float32)


def normalize_rms(a, target_dbfs):
    cur = dbfs(a)
    if not np.isfinite(cur):
        return np.asarray(a, dtype=np.float32)
    return gain_db(a, target_dbfs - cur)


def peak_normalize(a, target_dbfs=config.MASTER_PEAK_DBFS):
    p = peak_dbfs(a)
    if not np.isfinite(p):
        return np.asarray(a, dtype=np.float32)
    return gain_db(a, target_dbfs - p)


def soft_clip(a, drive=1.0):
    return np.tanh(np.asarray(a, dtype=np.float32) * drive).astype(np.float32)


def pan(a, position):
    """Constant-power pan. position -1 = hard left, +1 = hard right."""
    a = to_stereo(a).copy()
    p = float(np.clip(position, -1.0, 1.0))
    ang = (p + 1.0) * (math.pi / 4.0)
    a[:, 0] *= math.cos(ang)
    a[:, 1] *= math.sin(ang)
    return a * math.sqrt(2.0)


def widen(a, amount=0.25):
    """Mid/side widening."""
    a = to_stereo(a)
    m = (a[:, 0] + a[:, 1]) * 0.5
    s = (a[:, 0] - a[:, 1]) * 0.5 * (1.0 + amount * 3.0)
    return np.stack([m + s, m - s], axis=1).astype(np.float32)


# ---------------------------------------------------------------- time

def resample_to(a, sr_in, sr_out):
    if sr_in == sr_out:
        return np.asarray(a, dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    g = math.gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out // g), int(sr_in // g)
    out = signal.resample_poly(a, up, down, axis=0)
    return out.astype(np.float32)


def resample_len(a, n_out):
    """Resample a clip to exactly `n_out` samples, band-limited, in ONE pass.

    soxr (VHQ) rather than linear interpolation. Linear interpolation is a
    sinc^2 lowpass with no anti-aliasing: measured on the retime path (which also
    ran it twice) it took -2.6 dB off 8-12 kHz, -5.1 dB off 12-16 kHz and -7.6 dB
    off 16-20 kHz — exactly where cymbals and hats live, which is a large part of
    why the borrowed drums sounded muddy. soxr is flat to ~20 kHz.
    """
    a = np.asarray(a, dtype=np.float32)
    n_out = int(n_out)
    if a.shape[0] == n_out:
        return a
    if a.shape[0] < 2:
        return np.zeros((n_out,) + a.shape[1:], np.float32)
    try:
        import soxr
        y = soxr.resample(np.ascontiguousarray(a), float(a.shape[0]), float(n_out),
                          quality="VHQ")
    except ImportError:                    # pragma: no cover - soxr ships with the venv
        src = np.linspace(0.0, a.shape[0] - 1.0, n_out, dtype=np.float64)
        cols = [np.interp(src, np.arange(a.shape[0]), c)
                for c in (a.T if a.ndim > 1 else [a])]
        y = np.stack(cols, axis=1) if a.ndim > 1 else cols[0]
    y = np.asarray(y, dtype=np.float32)
    if y.shape[0] < n_out:                 # soxr rounds; pad/trim the odd sample
        pad = np.zeros((n_out - y.shape[0],) + y.shape[1:], np.float32)
        y = np.concatenate([y, pad], axis=0)
    return y[:n_out]


def speed(a, rate):
    """Change playback speed by `rate` (2.0 = twice as fast / half as long).

    Plain resampling — pitch moves with tempo. This is deliberate for drums:
    phase-vocoder stretching smears transients ("whooshy"), and the pitch shift
    of a modest tempo correction is inaudible on percussion.
    """
    a = np.asarray(a, dtype=np.float32)
    if abs(rate - 1.0) < 1e-9 or a.shape[0] < 2:
        return a
    return resample_len(a, max(2, int(round(a.shape[0] / rate))))


def fit_length(a, n):
    """Resample so the clip is exactly n samples long (sub-percent nudge)."""
    a = np.asarray(a, dtype=np.float32)
    if a.shape[0] == n:
        return a
    return resample_len(a, n) if a.shape[0] > 1 else np.zeros((n, 2), np.float32)


def tile_to(a, n):
    """Repeat a loop to fill n samples (whole-loop repeats, exact tail cut)."""
    a = to_stereo(a)
    if a.shape[0] == 0:
        return np.zeros((n, 2), np.float32)
    reps = int(math.ceil(n / a.shape[0]))
    return np.tile(a, (reps, 1))[:n]


def pad_to(a, n):
    a = to_stereo(a)
    if a.shape[0] >= n:
        return a[:n]
    return np.vstack([a, np.zeros((n - a.shape[0], 2), np.float32)])


# ---------------------------------------------------------------- envelopes

def fade(a, in_s=0.0, out_s=0.0, sr=SR, shape="lin"):
    a = np.asarray(a, dtype=np.float32).copy()
    n = a.shape[0]
    ni = min(int(in_s * sr), n)
    no = min(int(out_s * sr), n - ni if n - ni > 0 else 0)
    if ni > 0:
        e = np.linspace(0.0, 1.0, ni, dtype=np.float32)
        if shape == "sqrt":
            e = np.sqrt(e)
        a[:ni] *= e[:, None] if a.ndim > 1 else e
    if no > 0:
        e = np.linspace(1.0, 0.0, no, dtype=np.float32)
        if shape == "sqrt":
            e = np.sqrt(e)
        a[n - no:] *= e[:, None] if a.ndim > 1 else e
    return a


def xfade_wrap(a, n_loop, n_x):
    """Equal-power seamless-wrap crossfade.

    `a` holds the loop plus n_x samples of post-roll; the post-roll is faded over
    the loop's head so the loop's end flows into its own start on repeat. This is
    the essentia-explorer fix — an MFCC seam score can be perfect and the splice
    still click.
    """
    a = to_stereo(a)
    n_x = int(min(n_x, n_loop // 4, max(0, a.shape[0] - n_loop)))
    if a.shape[0] < n_loop or n_x < 1:
        return pad_to(a, n_loop)
    body = a[:n_loop].copy()
    post = a[n_loop:n_loop + n_x]
    fin = np.sqrt(np.linspace(0.0, 1.0, n_x, dtype=np.float32))[:, None]
    fout = np.sqrt(np.linspace(1.0, 0.0, n_x, dtype=np.float32))[:, None]
    body[:n_x] = body[:n_x] * fin + post * fout
    return body


def env_adsr(n, sr=SR, a=0.01, d=0.1, s=0.7, r=0.3):
    """Simple ADSR gain envelope of length n."""
    na, nd = int(a * sr), int(d * sr)
    nr = int(r * sr)
    ns = max(0, n - na - nd - nr)
    parts = [np.linspace(0, 1, na, dtype=np.float32) if na else np.empty(0, np.float32),
             np.linspace(1, s, nd, dtype=np.float32) if nd else np.empty(0, np.float32),
             np.full(ns, s, dtype=np.float32),
             np.linspace(s, 0, nr, dtype=np.float32) if nr else np.empty(0, np.float32)]
    e = np.concatenate(parts)
    return e[:n] if e.size >= n else np.concatenate([e, np.zeros(n - e.size, np.float32)])


def exp_decay(n, sr=SR, tau=0.1):
    t = np.arange(n, dtype=np.float32) / sr
    return np.exp(-t / max(1e-4, tau)).astype(np.float32)


# ---------------------------------------------------------------- filters

def _sos(kind, cutoff, sr=SR, order=4):
    ny = sr * 0.5
    if kind in ("bp", "bandpass"):
        lo, hi = cutoff
        wn = [max(1e-4, lo / ny), min(0.999, hi / ny)]
        return signal.butter(order, wn, btype="bandpass", output="sos")
    wn = float(np.clip(cutoff / ny, 1e-4, 0.999))
    btype = "lowpass" if kind in ("lp", "lowpass") else "highpass"
    return signal.butter(order, wn, btype=btype, output="sos")


def lpf(a, cutoff, sr=SR, order=4):
    return signal.sosfilt(_sos("lp", cutoff, sr, order), np.asarray(a, np.float32),
                          axis=0).astype(np.float32)


def hpf(a, cutoff, sr=SR, order=4):
    return signal.sosfilt(_sos("hp", cutoff, sr, order), np.asarray(a, np.float32),
                          axis=0).astype(np.float32)


def bpf(a, lo, hi, sr=SR, order=4):
    return signal.sosfilt(_sos("bp", (lo, hi), sr, order), np.asarray(a, np.float32),
                          axis=0).astype(np.float32)


def lpf_sweep(a, f_start, f_end, sr=SR, order=4, chunks=96, curve="log"):
    """Time-varying lowpass. Filter state is carried across chunks so the sweep
    doesn't click at chunk boundaries."""
    a = to_stereo(a)
    n = a.shape[0]
    if n < chunks * 4:
        return lpf(a, min(f_start, f_end), sr, order)
    if curve == "log":
        freqs = np.geomspace(max(20.0, f_start), max(20.0, f_end), chunks)
    else:
        freqs = np.linspace(f_start, f_end, chunks)
    bounds = np.linspace(0, n, chunks + 1).astype(int)
    out = np.empty_like(a)
    zi = None
    for i, f in enumerate(freqs):
        s, e = bounds[i], bounds[i + 1]
        sos = _sos("lp", f, sr, order)
        if zi is None:
            zi = np.zeros((sos.shape[0], 2, a.shape[1]), dtype=np.float32)
        seg, zi = signal.sosfilt(sos, a[s:e], axis=0, zi=zi)
        out[s:e] = seg
    return out.astype(np.float32)


def transient_shape(a, amount=0.6, fast_ms=3.0, slow_ms=55.0, sr=SR, max_boost_db=6.0,
                    preserve_level=True):
    """Attack enhancement: boost where a fast envelope outruns a slow one.

    This is what "snappy" means mechanically — the leading edge of each hit gets
    gain, the sustain does not. Both followers are O(n) box filters, so it is cheap
    even on a nine-minute buffer.
    """
    from scipy.ndimage import uniform_filter1d
    a = to_stereo(a)
    if amount <= 0 or a.shape[0] < 16:
        return a
    env = np.abs(mono(a)).astype(np.float32)
    fast = uniform_filter1d(env, size=max(2, int(fast_ms * sr / 1000)), mode="nearest")
    slow = uniform_filter1d(env, size=max(4, int(slow_ms * sr / 1000)), mode="nearest")
    excess = np.maximum(0.0, fast - slow) / np.maximum(slow, 1e-5)
    g = 1.0 + amount * np.minimum(excess, db2lin(max_boost_db) - 1.0)
    g = np.minimum(g, db2lin(max_boost_db)).astype(np.float32)
    out = (a * g[:, None]).astype(np.float32)
    if preserve_level:
        # The shaper only ever boosts, so left alone it raises the whole bus and the
        # master's peak-normalization gives the level straight back. Matching RMS
        # keeps this a change of SHAPE rather than of loudness.
        before, after = dbfs(a), dbfs(out)
        if np.isfinite(before) and np.isfinite(after):
            out = gain_db(out, before - after)
    return out


def high_shelf(a, cutoff, gain_db, sr=SR, order=2):
    """Boost/cut everything above `cutoff` by gain_db (parallel-highpass shelf)."""
    a = to_stereo(a)
    if abs(gain_db) < 0.01:
        return a
    g = db2lin(gain_db) - 1.0
    return (a + g * hpf(a, cutoff, sr, order=order)).astype(np.float32)


def low_shelf(a, cutoff, gain_db, sr=SR, order=2):
    """Boost/cut everything below `cutoff` by gain_db (parallel-lowpass shelf)."""
    a = to_stereo(a)
    if abs(gain_db) < 0.01:
        return a
    g = db2lin(gain_db) - 1.0
    return (a + g * lpf(a, cutoff, sr, order=order)).astype(np.float32)


def peaking(a, hz, gain_db, q=0.8, sr=SR):
    """RBJ peaking EQ — one bell, for carving a band rather than tilting."""
    a = to_stereo(a)
    if abs(gain_db) < 0.01:
        return a
    A = 10 ** (gain_db / 40.0)
    w = 2 * math.pi * hz / sr
    alpha = math.sin(w) / (2 * q)
    b = np.array([1 + alpha * A, -2 * math.cos(w), 1 - alpha * A])
    den = np.array([1 + alpha / A, -2 * math.cos(w), 1 - alpha / A])
    sos = np.concatenate([b / den[0], den / den[0]])[None, :]
    return signal.sosfilt(sos, a, axis=0).astype(np.float32)


def _rbj(kind, hz, gain_db, q=0.8, sr=SR):
    """RBJ cookbook biquad as a one-section sos: 'peak', 'low', or 'high' shelf."""
    A = 10 ** (gain_db / 40.0)
    w = 2 * math.pi * hz / sr
    cw, sw = math.cos(w), math.sin(w)
    if kind == "peak":
        alpha = sw / (2 * q)
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        d = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    else:
        alpha = sw / 2 * math.sqrt(2.0)              # shelf slope S = 1
        sa = 2 * math.sqrt(A) * alpha
        if kind == "low":
            b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw),
                 A * ((A + 1) - (A - 1) * cw - sa)]
            d = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw),
                 (A + 1) + (A - 1) * cw - sa]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw),
                 A * ((A + 1) + (A - 1) * cw - sa)]
            d = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw),
                 (A + 1) - (A - 1) * cw - sa]
    b, d = np.array(b) / d[0], np.array(d) / d[0]
    return np.concatenate([b, d])[None, :]


OCTAVES = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


def octave_profile(a, sr=SR):
    """Power per octave band in dB, relative to the 1 kHz octave."""
    m = mono(a)
    f, p = signal.welch(m, sr, nperseg=16384)
    out = []
    for c in OCTAVES:
        sel = (f >= c / math.sqrt(2)) & (f < c * math.sqrt(2))
        out.append(10 * math.log10(float(p[sel].sum()) + 1e-20))
    out = np.array(out)
    return out - out[OCTAVES.index(1000)]


# The adaptive EQ's four bands: (kind, Hz, Q, (min dB, max dB)). Low-mid cut and
# high cut are allowed to go further than the boosts — those are the two ways these
# mixes go wrong.
TONAL_BANDS = (("low", 90.0, 0.7, (-4.0, 3.0)),
               ("peak", 300.0, 0.9, (-6.0, 1.5)),
               ("peak", 1600.0, 0.8, (-1.0, 4.0)),
               ("high", 5000.0, 0.7, (-6.0, 3.0)))


def tonal_match(a, target, strength=0.6, sr=SR, analyse=None):
    """EQ `a` part of the way toward a target octave balance. Returns (out, gains).

    The albums run from murky to glassy (loop-bus centroid 870 Hz on Fela, 5.6 kHz on
    On The Corner), so no fixed tilt suits them all. The four band gains are a bounded
    least-squares fit of the measured octave profile to `target` (overall level is a
    free parameter — loudness is the master's job), scaled by `strength` so the
    correction only moves part of the way.
    """
    from scipy.optimize import lsq_linear
    a = to_stereo(a)
    prof = octave_profile(a if analyse is None else analyse, sr)
    want = np.array([target[c] for c in OCTAVES]) - prof
    # each band's response at each octave centre, per dB of gain
    cols = []
    for kind, hz, q, _b in TONAL_BANDS:
        sos = _rbj(kind, hz, 6.0, q, sr)
        _w, h = signal.sosfreqz(sos, worN=np.array(OCTAVES, dtype=float), fs=sr)
        cols.append(20 * np.log10(np.abs(h) + 1e-12) / 6.0)
    A = np.column_stack(cols + [np.ones(len(OCTAVES))])
    lo = [b[0] / strength for *_x, b in TONAL_BANDS] + [-60.0]
    hi = [b[1] / strength for *_x, b in TONAL_BANDS] + [60.0]
    fit = lsq_linear(A, want, bounds=(lo, hi)).x
    gains = [round(float(g) * strength, 2) for g in fit[:-1]]
    out = a
    for (kind, hz, q, _b), g in zip(TONAL_BANDS, gains):
        if abs(g) >= 0.1:
            out = signal.sosfilt(_rbj(kind, hz, g, q, sr), out, axis=0).astype(np.float32)
    return out, dict(zip(("low", "lowmid", "presence", "high"), gains))


def split_bands(a, hz, sr=SR):
    """(low, high) with low + high == a exactly.

    The high band is the remainder rather than a second filter, so recombining is
    perfect whatever the gain applied to either side — no crossover notch.
    """
    a = to_stereo(a)
    low = lpf(lpf(a, hz, sr, order=2), hz, sr, order=2)      # LR4-shaped lowpass
    return low, (a - low).astype(np.float32)


# ---------------------------------------------------------------- reverb

_IR_CACHE = {}


def reverb_ir(seconds=2.6, sr=SR, damp_hz=6500.0, predelay_ms=18.0, seed=7):
    """Decaying-noise impulse response with early reflections, cached."""
    key = (round(seconds, 3), sr, round(damp_hz, 1), round(predelay_ms, 2), seed)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    decay = np.exp(-t * (6.9 / max(0.05, seconds)))
    ir = rng.normal(0.0, 1.0, size=(n, 2)).astype(np.float32) * decay[:, None]
    # early reflections give it a room rather than a noise cloud
    for d_ms, g in ((11.0, 0.5), (17.0, -0.4), (29.0, 0.32), (41.0, -0.24), (57.0, 0.18)):
        d = int(d_ms * sr / 1000.0)
        if d < n:
            ir[d:] += ir[:n - d] * g * 0.35
    ir = lpf(ir, damp_hz, sr, order=2)
    ir = hpf(ir, 90.0, sr, order=2)
    pre = int(predelay_ms * sr / 1000.0)
    if pre:
        ir = np.vstack([np.zeros((pre, 2), np.float32), ir])
    ir /= max(1e-9, float(np.max(np.abs(ir))))
    _IR_CACHE[key] = ir
    return ir


# The wet path's level relative to its input: convolving with a peak-normalized
# noise IR is a big gain (measured +12.7 dB RMS for a 1.3 s IR, +13.7 for 4.2 s on
# drum hits). Anything that takes `wet_only=True` and adds it back must scale by
# this, or "a little room" comes out louder than the dry signal.
REVERB_WET_GAIN_DB = 13.0


def reverb(a, wet=0.3, seconds=2.6, sr=SR, damp_hz=6500.0, predelay_ms=18.0,
           seed=7, wet_only=False):
    """Convolution reverb via overlap-add (cheap even on 9-minute buffers).

    `wet_only=True` returns the raw wet path, ~REVERB_WET_GAIN_DB above its input.
    """
    a = to_stereo(a)
    ir = reverb_ir(seconds, sr, damp_hz, predelay_ms, seed)
    w = np.stack([signal.oaconvolve(a[:, c], ir[:, c], mode="full")
                  for c in range(2)], axis=1).astype(np.float32)
    w *= 0.35
    if wet_only:
        return w
    n = max(a.shape[0], w.shape[0])
    return (pad_to(a, n) * (1.0 - wet) + pad_to(w, n) * wet).astype(np.float32)


# ---------------------------------------------------------------- ducking / delay

def duck_gain(n, onsets_s, depth_db=4.0, attack_ms=8.0, release_ms=180.0, sr=SR):
    """The gain curve `duck` applies: a dip at each onset, easing back."""
    g = np.ones(n, dtype=np.float32)
    na, nr = max(1, int(attack_ms * sr / 1000)), max(1, int(release_ms * sr / 1000))
    floor = db2lin(-abs(depth_db))
    down = np.linspace(1.0, floor, na, dtype=np.float32)
    up = np.linspace(floor, 1.0, nr, dtype=np.float32)
    shape = np.concatenate([down, up])
    for t in onsets_s:
        i = int(t * sr)
        if i < 0 or i >= n:
            continue
        j = min(n, i + shape.size)
        g[i:j] = np.minimum(g[i:j], shape[:j - i])
    return g


def duck(a, onsets_s, depth_db=4.0, attack_ms=8.0, release_ms=180.0, sr=SR):
    """Sidechain-style gain envelope: dip at each onset time, ease back.

    Cheaper and more predictable than a real compressor, and it is what makes a
    loop bus sit under a four-on-the-floor kick.
    """
    a = to_stereo(a)
    g = duck_gain(a.shape[0], onsets_s, depth_db, attack_ms, release_ms, sr)
    return (a * g[:, None]).astype(np.float32)


def duck_low(a, onsets_s, split_hz=180.0, low_db=8.0, high_db=1.0, attack_ms=6.0,
             release_ms=110.0, sr=SR):
    """Duck only the LOW band hard against the kick; barely touch the rest.

    Ducking the whole loop bus 4 dB on every synth kick pumped the album's hats and
    snares four times a bar — the part of the borrowed drums that carries their
    character was being modulated to make room for something that only lives below
    ~150 Hz. Split, duck the bottom, leave the top steady.
    """
    a = to_stereo(a)
    if not len(onsets_s):
        return a
    low, high = split_bands(a, split_hz, sr)
    gl = duck_gain(a.shape[0], onsets_s, low_db, attack_ms, release_ms, sr)
    gh = duck_gain(a.shape[0], onsets_s, high_db, attack_ms, release_ms, sr)
    return (low * gl[:, None] + high * gh[:, None]).astype(np.float32)


def clip_peaks(a, ceiling_db=-1.0, knee_db=3.0, oversample=4):
    """Soft-clip only the peaks: untouched below ceiling-knee, tanh into the ceiling.

    For drums this keeps more punch than a limiter at the same peak reduction: a
    limiter turns the whole hit and its tail down for ~its release time, while a
    clipper only rounds the few samples at the very top, leaving the attack envelope
    alone. Oversampled so the rounding doesn't alias.
    """
    from scipy.signal import resample_poly
    a = to_stereo(a)
    t, c = db2lin(ceiling_db - knee_db), db2lin(ceiling_db)
    if peak_dbfs(a) <= ceiling_db - knee_db:
        return a
    up = resample_poly(a, oversample, 1, axis=0)
    mag = np.abs(up)
    over = mag > t
    up[over] = np.sign(up[over]) * (t + (c - t) * np.tanh((mag[over] - t) / (c - t)))
    out = resample_poly(up, 1, oversample, axis=0)[:a.shape[0]]
    return out.astype(np.float32)


def kick_onsets(a, sr=SR, lo=40.0, hi=110.0, min_gap_s=0.2, rel=0.45, lead_ms=3.0):
    """Times (s) of the kicks in a drum signal: where the 40-110 Hz envelope jumps.

    Fast-minus-slow envelope (the transient shaper's detector) on the low band. A hit
    counts only if both its jump and its low-band level reach `rel` of the strongest
    within ~1.5 s either side: a global threshold over a whole piece also caught snare
    bodies, ghost notes and bass bleed (measured: ~3 "kicks" a beat on Dummy). Times
    are returned `lead_ms` early, so a duck keyed from them is already moving when
    the hit lands.
    """
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import find_peaks
    a = to_stereo(a)
    if a.shape[0] < sr // 4:
        return np.array([])
    band = lpf(hpf(a, lo, sr, order=2), hi, sr, order=4)
    env = np.abs(mono(band)).astype(np.float32)
    fast = uniform_filter1d(env, size=int(0.005 * sr), mode="nearest")
    slow = uniform_filter1d(env, size=int(0.100 * sr), mode="nearest")
    onset = np.maximum(0.0, fast - slow)
    if not np.any(onset > 1e-6):
        return np.array([])
    peaks, _ = find_peaks(onset, distance=int(min_gap_s * sr))
    if peaks.size == 0:
        return np.array([])
    win = int(3.0 * sr) | 1
    on_max = maximum_filter1d(onset, size=win, mode="nearest")
    lvl_max = maximum_filter1d(fast, size=win, mode="nearest")
    floor = 0.02 * float(fast.max())
    keep = ((onset[peaks] >= rel * on_max[peaks]) & (fast[peaks] >= rel * lvl_max[peaks])
            & (fast[peaks] > floor))
    return np.maximum(0.0, peaks[keep] / float(sr) - lead_ms / 1000.0)


def echo(a, delay_s, repeats=6, decay_db=-4.5, lp_start=6000.0, lp_factor=0.86,
         pan_amount=0.35, sr=SR, dry=True):
    """Ping-ponged, progressively lowpassed echo tail (dub throw).

    `dry=False` returns the repeats only, which is what a throw wants: the source
    is already in the mix, so including the dry copy would double it.
    """
    a = to_stereo(a)
    d = int(delay_s * sr)
    out = np.zeros((a.shape[0] + d * (repeats + 1), 2), np.float32)
    if dry:
        out[:a.shape[0]] += a
    tap = a
    for k in range(1, repeats + 1):
        cut = max(1000.0, lp_start * (lp_factor ** k))
        tap = lpf(tap, cut, sr, order=2)
        seg = pan(gain_db(tap, decay_db * k), pan_amount * (1 if k % 2 else -1))
        s = d * k
        out[s:s + seg.shape[0]] += seg
    return out


def _oversampled_peak(a, sr=SR, factor=4):
    """Per-sample peak of |a| measured on a 4x-oversampled copy, so inter-sample
    peaks count. Returns a length-n array aligned to `a`."""
    n = a.shape[0]
    try:
        import soxr
        os_ = np.abs(soxr.resample(np.ascontiguousarray(a), sr, sr * factor,
                                   quality="HQ"))
    except ImportError:                    # pragma: no cover
        return np.max(np.abs(a), axis=1)
    m = min(n * factor, os_.shape[0]) // factor
    peak = np.max(os_[:m * factor].reshape(m, factor, -1), axis=(1, 2))
    peak = np.pad(peak, (0, n - m), mode="edge") if m < n else peak[:n]
    # the resampler's anti-alias filter rolls off the very top, so on content near
    # Nyquist the oversampled copy can read LOWER than the samples themselves
    return np.maximum(peak, np.max(np.abs(a), axis=1))


def true_peak_dbfs(a, sr=SR):
    p = float(np.max(_oversampled_peak(to_stereo(a), sr))) if np.size(a) else 0.0
    return 20 * math.log10(p) if p > 1e-12 else -np.inf


def limiter(a, ceiling_db=-1.0, lookahead_ms=5.0, release_ms=80.0, sr=SR):
    """Lookahead true-peak limiter (the mashup-app one, in this layout).

    The detector runs 4x oversampled so inter-sample peaks count; the gain is the
    minimum over the lookahead window, then ramped over the same length, so it is
    already fully down when the peak arrives and never steps; release is an
    exponential at block rate.

    It replaces a max-filter/box-smoother design whose `min(smoothed, need)` put the
    raw step straight back: measured, it jumped gain by up to 3.7 dB between two
    adjacent samples on every limited transient — at both ends of the hold window.
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    a = to_stereo(a)
    n = a.shape[0]
    if n == 0:
        return a
    peak = _oversampled_peak(a, sr)
    g = np.minimum(1.0, db2lin(ceiling_db) / np.maximum(peak, 1e-9)).astype(np.float32)
    h = max(1, int(lookahead_ms * sr / 2000))
    # min over [i, i+2h] (look ahead), then the mean over [i-2h, i]: every value in
    # that mean already covers sample i, so the ramp never lets a peak through and
    # reaches full reduction exactly on it
    g = minimum_filter1d(g, size=2 * h + 1, origin=-h, mode="nearest")
    g = uniform_filter1d(g, size=2 * h + 1, origin=h, mode="nearest")
    blk = max(1, sr // 1000)
    nb = n // blk + 1
    gb = np.pad(g, (0, nb * blk - n), mode="edge").reshape(nb, blk).min(axis=1)
    rel = math.exp(-1.0 / max(1.0, release_ms))
    out_b = np.empty(nb, dtype=np.float32)
    e = 1.0
    for i, v in enumerate(gb.tolist()):
        e = v if v < e else v + rel * (e - v)
        out_b[i] = e
    smooth = np.interp(np.arange(n), np.arange(nb) * blk + blk / 2.0, out_b)
    return (a * np.minimum(g, smooth).astype(np.float32)[:, None]).astype(np.float32)


def lufs(a, sr=SR):
    """Integrated loudness (EBU R128), via Essentia — already a hard dependency."""
    a = to_stereo(a)
    if a.shape[0] < sr // 2:
        return dbfs(a)
    try:
        import essentia.standard as es
        return float(es.LoudnessEBUR128(sampleRate=sr)(
            np.ascontiguousarray(a, dtype=np.float32))[2])
    except Exception:                      # noqa: BLE001 - rough stand-in
        return dbfs(a) + 3.0


def stutter(bus, start, length, piece, decay=0.15):
    """Beat-repeat in place: fill bus[start:start+length] with repeats of its own
    first `piece` samples (short ramps on each so the repeats don't click)."""
    start, length, piece = int(start), int(length), int(piece)
    if start < 0 or piece < 64 or start + piece > bus.shape[0]:
        return
    p = bus[start:start + piece].copy()
    r = max(2, int(0.0015 * SR))
    p[:r] *= np.linspace(0, 1, r, dtype=np.float32)[:, None]
    p[-r:] *= np.linspace(1, 0, r, dtype=np.float32)[:, None]
    reps = max(1, length // piece)
    for k in range(reps):
        j = start + k * piece
        m = min(piece, bus.shape[0] - j, start + length - j)
        if m <= 0:
            break
        bus[j:j + m] = p[:m] * (1.0 - decay * k / reps)


def reverse_span(bus, start, length):
    """Play bus[start:start+length] backwards, in place, with edge ramps."""
    start, length = int(start), int(length)
    if start < 0 or length < 64 or start + length > bus.shape[0]:
        return
    seg = bus[start:start + length][::-1].copy()
    bus[start:start + length] = fade(seg, in_s=0.003, out_s=0.003)


def gate_span(bus, start, length, step, pattern=(1, 0, 1, 1)):
    """Chop bus[start:start+length] into `step`-long slices, muting the 0s."""
    start, length, step = int(start), int(length), int(step)
    if start < 0 or step < 64:
        return
    r = max(2, int(0.002 * SR))
    for k in range(max(1, length // step)):
        if pattern[k % len(pattern)]:
            continue
        j = start + k * step
        e = min(bus.shape[0], j + step)
        if e - j <= 2 * r:
            continue
        g = np.zeros(e - j, np.float32)
        g[:r] = np.linspace(1, 0, r, dtype=np.float32)
        g[-r:] = np.linspace(0, 1, r, dtype=np.float32)
        bus[j:e] *= g[:, None]


def tape_stop(bus, start, length):
    """Tape-stop in place: read bus[start:] at a speed sliding from 1x to ~0, so the
    pitch falls with it; silent once stopped."""
    start, length = int(start), int(length)
    if start < 0 or length < 64:
        return
    region = bus[start:start + length + 2].copy()
    n = min(length, region.shape[0] - 2)
    if n < 64:
        return
    t = np.arange(n, dtype=np.float64) / n
    spd = np.maximum((1.0 - t) ** 1.6, 0.02)
    pos = np.cumsum(spd) - spd[0]
    xp = np.arange(region.shape[0], dtype=np.float64)
    env = np.minimum(1.0, (1.0 - t) / 0.15).astype(np.float32)
    for ch in range(bus.shape[1]):
        bus[start:start + n, ch] = np.interp(pos, xp, region[:, ch]).astype(np.float32) * env
    bus[start + n:] = 0.0


def mix_at(bus, clip, start_sample, gain=1.0):
    """Add clip into bus at a sample offset, clipping to the bus length."""
    clip = to_stereo(clip)
    n = bus.shape[0]
    s = int(start_sample)
    if s >= n or clip.shape[0] == 0:
        return
    if s < 0:
        clip = clip[-s:]
        s = 0
    e = min(n, s + clip.shape[0])
    bus[s:e] += clip[:e - s] * gain
