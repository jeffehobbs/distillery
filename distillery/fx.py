"""Effects, via pedalboard.

pedalboard takes (samples, channels) float32 arrays — the same layout used
everywhere else here — so buffers pass straight through with no transposing.

Two layers:

  * `event_filter` / `bus_glue` — per-loop and per-bus character, used on every run.
  * the **delights**: one or two effects rolled per run by the arranger and applied
    at specific bars (a filter sweep into a drop, a reverb throw on the bar before
    a transition, a dub echo out of a breakdown, crushed drums under the climax).
    They're recorded in the plan and printed in the report, so a run you like can
    be reproduced from its seed.

Everything degrades gracefully: if pedalboard is missing, `available()` is False
and the numpy/scipy paths in `audio.py` are used instead.
"""
import numpy as np

from . import audio, config

try:
    import pedalboard as pb
    _PB = True
except ImportError:                       # pragma: no cover - optional dependency
    pb = None
    _PB = False


def available():
    return _PB and config.FX_ENABLED


def version():
    return pb.__version__ if _PB else None


def apply(plugins, x, sr=config.SR, reset=True):
    """Run x through a list of pedalboard plugins."""
    if not available() or not plugins:
        return audio.to_stereo(x)
    board = pb.Pedalboard(list(plugins))
    out = board(np.ascontiguousarray(audio.to_stereo(x)), sr, reset=reset)
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------- plugin builders

def ladder_lpf(cutoff_hz, resonance=0.15, drive=1.0):
    return pb.LadderFilter(mode=pb.LadderFilter.Mode.LPF12,
                           cutoff_hz=float(np.clip(cutoff_hz, 30.0, 18000.0)),
                           resonance=float(np.clip(resonance, 0.0, 0.85)),
                           drive=float(drive))


def ladder_hpf(cutoff_hz, resonance=0.1):
    return pb.LadderFilter(mode=pb.LadderFilter.Mode.HPF12,
                           cutoff_hz=float(np.clip(cutoff_hz, 20.0, 8000.0)),
                           resonance=float(np.clip(resonance, 0.0, 0.85)))


def reverb(room_size=0.6, damping=0.5, wet=0.3, width=1.0):
    return pb.Reverb(room_size=float(room_size), damping=float(damping),
                     wet_level=float(wet), dry_level=float(1.0 - wet),
                     width=float(width))


def delay(seconds, feedback=0.35, mix=0.3):
    return pb.Delay(delay_seconds=float(seconds), feedback=float(feedback),
                    mix=float(mix))


def chorus(rate_hz=0.6, depth=0.25, mix=0.3):
    return pb.Chorus(rate_hz=float(rate_hz), depth=float(depth), mix=float(mix))


def phaser(rate_hz=0.3, depth=0.5, mix=0.4):
    return pb.Phaser(rate_hz=float(rate_hz), depth=float(depth), mix=float(mix))


def drive(drive_db=8.0):
    return pb.Distortion(drive_db=float(drive_db))


def crush(bit_depth=8.0):
    return pb.Bitcrush(bit_depth=float(bit_depth))


def compressor(threshold_db=-18.0, ratio=2.0, attack_ms=8.0, release_ms=120.0):
    return pb.Compressor(threshold_db=float(threshold_db), ratio=float(ratio),
                         attack_ms=float(attack_ms), release_ms=float(release_ms))


# ---------------------------------------------------------------- per-event / bus

def event_filter(x, cutoff_hz, energy, sr=config.SR):
    """The per-loop tone shaping: a ladder lowpass, with a little resonance that eases
    off as energy rises. Resonance was up to 0.45 — on drums that is a honking peak
    at the cutoff, not character."""
    if not available():
        return audio.lpf(x, cutoff_hz, sr, order=4)
    res = float(np.clip(config.LOOP_RESONANCE_MAX * (1.0 - energy), 0.02,
                        config.LOOP_RESONANCE_MAX))
    return apply([ladder_lpf(cutoff_hz, resonance=res)], x, sr)


def parallel_compress(x, amount=0.35, sr=config.SR):
    """New York compression: blend a hard-compressed copy under the dry signal.

    The compressed copy is level-matched to the dry bus before blending, so this
    changes the SHAPE of each hit (more body against the same attack) rather than
    the bus level. It runs before the macro envelope, so it can't flatten the build.
    """
    x = audio.to_stereo(x)
    if amount <= 0 or not available():
        return x
    active = np.max(np.abs(x), axis=1) > 1e-4
    if not active.any():
        return x
    rms = audio.dbfs(x[active])
    comp = apply([compressor(threshold_db=rms - 8.0, ratio=8.0, attack_ms=1.0,
                             release_ms=70.0)], x, sr)
    comp = audio.gain_db(comp, rms - audio.dbfs(comp[active]))
    return ((1.0 - amount) * x + amount * comp).astype(np.float32)


def room_send(x, sr=config.SR, mix=0.12):
    """A short room on a high-passed send: space without mud.

    This replaced Chorus -> Freeverb (room 0.85) as an INSERT on every loop below
    ~0.6 energy. Chorus on drums smears every transient, and a long full-range tail
    piles up in the 200-500 Hz band — the two things "muddy" is made of. The send is
    high-passed at 350 Hz and darkened above 7 kHz, so the reverb carries the snare
    and hat ambience and leaves the low-mids to the dry signal.
    """
    x = audio.to_stereo(x)
    send = audio.lpf(audio.hpf(x, 350.0, sr, order=2), 7000.0, sr, order=2)
    wet = audio.reverb(send, seconds=1.3, damp_hz=6000.0, predelay_ms=12.0, seed=11,
                       wet_only=True)
    # `mix` maps to the room's level under the dry signal: 0.18 -> about -12 dB,
    # 0.06 -> about -22 dB (the wet path itself runs ~13 dB hot, see audio.reverb)
    g = float(mix) * 1.4 * audio.db2lin(-audio.REVERB_WET_GAIN_DB)
    n = wet.shape[0]
    return (audio.pad_to(x, n) + g * wet).astype(np.float32)


def ambient_smear(x, sr=config.SR, mix=0.35):
    """Kept for callers outside the loop path; see room_send."""
    return room_send(x, sr, mix=mix)


def sweep(x, f_start, f_end, sr=config.SR, resonance=0.35, chunks=96):
    """Time-varying resonant lowpass. Plugin state is kept across chunks
    (reset=False), which is what keeps the sweep from clicking at chunk seams."""
    x = audio.to_stereo(x)
    if not available():
        return audio.lpf_sweep(x, f_start, f_end, sr)
    n = x.shape[0]
    if n < chunks * 8:
        return apply([ladder_lpf(min(f_start, f_end), resonance)], x, sr)
    freqs = np.geomspace(max(30.0, f_start), max(30.0, f_end), chunks)
    bounds = np.linspace(0, n, chunks + 1).astype(int)
    board = pb.Pedalboard([ladder_lpf(freqs[0], resonance)])
    out = np.empty_like(x)
    for i, f in enumerate(freqs):
        board[0].cutoff_hz = float(np.clip(f, 30.0, 18000.0))
        s, e = bounds[i], bounds[i + 1]
        if e > s:
            out[s:e] = board(np.ascontiguousarray(x[s:e]), sr, reset=False)
    return out.astype(np.float32)


# ---------------------------------------------------------------- delights

DELIGHTS = {
    "filter-sweep": "resonant lowpass closing into the climax",
    "reverb-throw": "wet-only reverb on the last bar before a transition",
    "dub-echo": "feedback delay throw coming out of a breakdown",
    "drum-crush": "bitcrush + drive on the loop bus under the climax",
    "phaser-drift": "slow phaser over the texture and atmosphere",
    "tape-warp": "chorus + pitch drift on the loops in a quiet section",
    "beat-repeat": "the bar before the climax rolls in 8ths, then 16ths",
    "mute-drop": "a beat of near-silence right before the climax lands",
    "half-time": "two bars of the album's drums at half speed in the breakdown",
}


def _sec(sections, *wants):
    """First section matching each want in turn, by exact name then by role."""
    from .arrange import role
    for w in wants:
        for s in sections:
            if s["name"] == w:
                return s
        for s in sections:
            if role(s["name"]) == w:
                return s
    return None


def roll_delights(rng, sections, count_range=config.DELIGHTS_PER_RUN):
    """Choose this run's delights and place them at real bar positions.

    Placement works from section ROLES, so a delight finds its spot in any form
    variant — on the old fixed names, reverb-throw could never fire in the single
    form (it wanted build-2 or groove-2), and every nightly piece is a single.
    """
    if not available():
        return []
    names = list(DELIGHTS)
    n = int(rng.integers(count_range[0], count_range[1] + 1))
    picked = list(rng.permutation(names))
    out = []
    peak = _sec(sections, "climax", "drop")
    bd = _sec(sections, "breakdown")
    for name in picked:
        if len(out) >= n:
            break
        d = None
        if name == "filter-sweep" and peak and peak["start_bar"] >= 4:
            span = min(8, peak["start_bar"])
            d = {"bar": peak["start_bar"] - span, "bars": span,
                 "f_start": 16000.0, "f_end": 600.0}
        elif name == "reverb-throw":
            s = bd or peak
            if s and s["start_bar"] >= 1:
                d = {"bar": s["start_bar"] - 1, "bars": 1, "wet": 0.85}
        elif name == "dub-echo":
            s = bd or _sec(sections, "drop")
            if s:
                d = {"bar": s["start_bar"] + s["bars"] - 2, "bars": 4,
                     "beats": float(rng.choice([0.75, 1.0, 1.5])), "feedback": 0.55}
        elif name == "drum-crush":
            s = _sec(sections, "climax")
            if s:
                d = {"bar": s["start_bar"] + s["bars"] // 2,
                     "bars": min(16, s["bars"] // 2), "bits": 7.0, "drive_db": 9.0}
        elif name == "phaser-drift":
            s = _sec(sections, "groove", "build")
            if s:
                d = {"bar": s["start_bar"], "bars": s["bars"], "rate": 0.22}
        elif name == "tape-warp":
            s = _sec(sections, "breakdown-2", "breakdown")
            if s:
                d = {"bar": s["start_bar"], "bars": s["bars"], "semitones": -0.25}
        elif name == "beat-repeat" and peak and peak["start_bar"] >= 1:
            d = {"bar": peak["start_bar"] - 1, "bars": 1}
        elif name == "mute-drop" and peak and peak["start_bar"] >= 1:
            beats = float(rng.choice([1.0, 1.0, 2.0]))
            d = {"bar": peak["start_bar"] - 1, "bars": 1, "beats": beats}
        elif name == "half-time" and bd and bd["bars"] >= 4:
            d = {"bar": bd["start_bar"], "bars": 2}
        if d:
            out.append({"name": name, **d})
    return out


def _slice(bus, bar, bars, sr=config.SR):
    s = int(bar * config.SEC_PER_BAR * sr)
    e = min(bus.shape[0], int((bar + bars) * config.SEC_PER_BAR * sr))
    return s, e


def _splice(bus, s, e, new, xfade_ms=8.0, sr=config.SR):
    """Replace bus[s:e] with `new`, crossfading in and out.

    Delights used to overwrite their span outright: a processed (filtered, crushed,
    pitch-shifted, filter-reset) copy cut in against the original with no seam, which
    measured as a click — on one render a high-frequency burst 31 dB above the next
    beat at the start of a dub-echo.
    """
    new = audio.pad_to(new, e - s)
    k = min(int(xfade_ms * sr / 1000.0), (e - s) // 4)
    if k > 1:
        up = np.sqrt(np.linspace(0.0, 1.0, k, dtype=np.float32))[:, None]
        down = up[::-1]
        old = bus[s:e].copy()
        new = new.copy()
        new[:k] = old[:k] * down + new[:k] * up
        new[-k:] = new[-k:] * down + old[-k:] * up
    bus[s:e] = new


def apply_delight(d, loop_bus, atmos_bus, sr=config.SR, texture_bus=None,
                  bed_bus=None):
    """Apply one delight in place. Returns a short log line."""
    name = d["name"]
    beat_n = int(round(config.SEC_PER_BEAT * sr))
    if name == "beat-repeat":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        # beats 1-2 play; beat 3 repeats its first 8th; beat 4 its first 16th, then 32nds
        b3, b4 = s + 2 * beat_n, s + 3 * beat_n
        audio.stutter(loop_bus, b3, beat_n, beat_n // 2)
        audio.stutter(loop_bus, b4, beat_n // 2, beat_n // 4)
        audio.stutter(loop_bus, b4 + beat_n // 2, beat_n // 2, beat_n // 8)
        return f"beat-repeat bar {d['bar']}"
    if name == "mute-drop":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        m0 = e - int(d["beats"] * beat_n)
        # throw the beat before the gap into a reverb tail that fills it
        pre = loop_bus[max(0, m0 - beat_n):m0].copy()
        buses = [b for b in (loop_bus, atmos_bus, texture_bus, bed_bus) if b is not None]
        ramp = int(0.004 * sr)
        for b in buses:
            seg = b[m0:e]
            g = np.zeros(seg.shape[0], np.float32)
            r = min(ramp, g.size // 2)
            if r:
                g[:r] = np.linspace(1.0, 0.0, r, dtype=np.float32)
                g[g.size - r:] = np.linspace(0.0, 1.0, r, dtype=np.float32)
            seg *= g[:, None]
        if pre.shape[0]:
            # the tail sits ~8 dB under the beat that fed it (wet path runs 13 hot)
            wet = audio.reverb(pre, seconds=1.6, damp_hz=5000.0, wet_only=True)
            n = min(wet.shape[0], e - m0 + beat_n)
            audio.mix_at(loop_bus, audio.gain_db(wet[beat_n // 2:n],
                                                 -8.0 - audio.REVERB_WET_GAIN_DB), m0)
        return f"mute-drop {d['beats']:g} beat(s) before bar {d['bar'] + 1}"
    if name == "half-time":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        bar_n = int(round(config.SEC_PER_BAR * sr))
        src = loop_bus[s:s + bar_n].copy()
        _splice(loop_bus, s, e, audio.resample_len(src, e - s), sr=sr)
        return f"half-time bars {d['bar']}-{d['bar'] + d['bars'] - 1}"
    if name == "filter-sweep":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        _splice(loop_bus, s, e, sweep(loop_bus[s:e], d["f_start"], d["f_end"], sr,
                                      resonance=0.4), sr=sr)
        return f"filter-sweep bars {d['bar']}-{d['bar'] + d['bars'] - 1} " \
               f"({d['f_start']:.0f}->{d['f_end']:.0f} Hz)"
    if name == "reverb-throw":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        wet = apply([reverb(room_size=0.9, damping=0.25, wet=1.0)], loop_bus[s:e], sr)
        tail = min(loop_bus.shape[0] - s, wet.shape[0])
        loop_bus[s:s + tail] += audio.gain_db(wet[:tail], -3.0)
        return f"reverb-throw bar {d['bar']}"
    if name == "dub-echo":
        # a throw, not a replacement: the dry bus carries on untouched and the
        # darkened echoes are added on top, ringing past the span instead of being
        # cut off at its end
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        ring = int(2 * config.SEC_PER_BAR * sr)
        src = audio.pad_to(audio.fade(loop_bus[s:e], in_s=0.004, out_s=0.004, sr=sr),
                           (e - s) + ring)
        wet = apply([delay(d["beats"] * config.SEC_PER_BEAT, feedback=d["feedback"],
                           mix=1.0),
                     ladder_lpf(2600.0, resonance=0.2)], src, sr)
        audio.mix_at(loop_bus, audio.fade(wet, out_s=0.5, sr=sr) * 0.7, s)
        return f"dub-echo bars {d['bar']}-{d['bar'] + d['bars'] - 1} " \
               f"({d['beats']:g}-beat)"
    if name == "drum-crush":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        seg = loop_bus[s:e]
        before = audio.peak_dbfs(seg)
        seg = apply([crush(d["bits"]), drive(d["drive_db"]),
                     ladder_lpf(14000.0, resonance=0.1)], seg, sr)
        # peak-match so a drive stage can't hijack the master's headroom
        _splice(loop_bus, s, e, audio.gain_db(seg[:e - s], before - audio.peak_dbfs(seg)),
                sr=sr)
        return f"drum-crush bars {d['bar']}-{d['bar'] + d['bars'] - 1} " \
               f"({d['bits']:g}-bit, {d['drive_db']:g}dB)"
    if name == "phaser-drift":
        # on the texture as well as the atmosphere: the atmosphere alone sits ~27 dB
        # under the mix, where a phaser is inaudible
        for bus in (atmos_bus, texture_bus):
            if bus is None:
                continue
            s, e = _slice(bus, d["bar"], d["bars"], sr)
            _splice(bus, s, e, apply([phaser(rate_hz=d["rate"], depth=0.6, mix=0.5)],
                                     bus[s:e], sr)[:e - s], sr=sr)
        return f"phaser-drift bars {d['bar']}-{d['bar'] + d['bars'] - 1}"
    if name == "tape-warp":
        s, e = _slice(loop_bus, d["bar"], d["bars"], sr)
        _splice(loop_bus, s, e, apply([pb.PitchShift(semitones=d["semitones"]),
                                       chorus(rate_hz=0.25, depth=0.5, mix=0.5)],
                                      loop_bus[s:e], sr)[:e - s], sr=sr)
        return f"tape-warp bars {d['bar']}-{d['bar'] + d['bars'] - 1}"
    return f"(unknown delight {name})"
