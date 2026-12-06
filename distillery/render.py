"""Render a Plan to audio: synthesized bed + sample-loop bus -> master.

Loop bus treatment, per event:
  reverse (only at low energy) -> tile to the event length -> energy-mapped
  lowpass (fully open from energy 0.7) -> highpass (100 Hz, or 40 Hz when no synth
  kick is playing) -> a short high-passed room send -> pan -> gain -> short fades.

Then the bus gets the phrase-end fills, its LOW band is ducked against the synth
kick (the top stays steady), a de-mud bell and an air shelf, transient shaping and
the macro build envelope. The master is gained to a loudness target into a
true-peak limiter, and the run's ending shapes the last bar.
"""
import math
import threading
import time

import numpy as np

from . import arrange, audio, config, fx, parallel, techno

SR = config.SR


_CACHE_LOCK = threading.Lock()


def _loop_audio(path, cache, max_crest_db=None):
    """Read (and cache) a loop wav. Locked because several event workers can want
    the same loop at once — the arrangement reuses loops heavily.

    `max_crest_db`: peaks more than this far above the loop's own RMS are brought
    down by the clean limiter. Demucs drum stems throw the odd transient far above
    the rest of the loop, and one of those decides how hard the master has to limit.
    """
    key = path if max_crest_db is None else (path, max_crest_db)
    with _CACHE_LOCK:
        hit = cache.get(key)
    if hit is None:
        hit = audio.read(path)
        if max_crest_db is not None and hit.shape[0] > 64:
            ceiling = audio.dbfs(hit) + max_crest_db
            if np.isfinite(ceiling) and audio.peak_dbfs(hit) > ceiling:
                # wrap-aware: limit three copies end to end and keep the middle, so
                # the lookahead sees across the loop point and the seam stays clean
                n = hit.shape[0]
                hit = audio.limiter(np.vstack([hit, hit, hit]), ceiling_db=ceiling,
                                    lookahead_ms=3.0, release_ms=15.0)[n:2 * n]
        with _CACHE_LOCK:
            cache[key] = hit
    return hit


# High-pass per drum lane. Lane 0 carries the body; the others become "top loops".
# Four full-range loops from four different songs each brought a kick body, toms and
# Demucs bleed to the same 100-500 Hz band: measured, the loop bus in a climax was
# 67-77% low-mid with the filter fully open. Thinning the supporting layers is how
# layered breaks are normally built.
LANE_HPF_HZ = (None, 220.0, 380.0, 550.0)


def _render_texture_event(ev, cache):
    """Texture from the "other" stem: transposed into key, then pushed back.

    The pitch shift is what makes it harmonically safe (the arranger picked the
    interval); everything after it is about keeping this a texture rather than a
    tune — dark filtering, long reverb, slow fades, low level.
    """
    clip = _loop_audio(ev.wav, cache)
    if ev.reverse:
        clip = clip[::-1].copy()
    n = int(round(ev.bars * config.SEC_PER_BAR * SR))
    x = audio.tile_to(clip, n)
    if abs(ev.semitones) > 0.01 and fx.available():
        x = fx.apply([fx.pb.PitchShift(semitones=float(ev.semitones))], x, SR)[:n]
    # 300 Hz, not 200: the texture measured DARK (654 Hz centroid vs the mix's 1934),
    # so its energy was piling into the low-mids where the kick, sub and drone live —
    # which is what made it feel congested and present rather than merely loud.
    x = audio.hpf(x, 300.0, SR, order=2)
    x = audio.lpf(x, ev.lpf_hz, SR, order=4)
    x = audio.high_shelf(x, config.TEXTURE_AIR_HZ, config.TEXTURE_AIR_DB, SR)
    x = audio.reverb(x, wet=ev.reverb_wet, seconds=3.4, damp_hz=4200.0,
                     predelay_ms=30.0, seed=23)[:n + int(1.2 * SR)]
    x = audio.pan(x, ev.pan)
    x = audio.gain_db(x, ev.gain_db)
    fade_s = ev.fade_beats * config.SEC_PER_BEAT
    x = audio.fade(x, in_s=fade_s * 0.5, out_s=fade_s, sr=SR, shape="sqrt")

    if ev.delay_beats and ev.delay_repeats:
        # Throw the event's LAST BEAT, not the whole loop: echoing the entire clip
        # just smears it into mush. This is the tape-delay throw — one hit sent
        # ringing past the end of the event.
        beat_n = int(round(config.SEC_PER_BEAT * SR))
        grab = x[max(0, n - beat_n):n]
        if grab.shape[0] > 64:
            throw = audio.echo(audio.gain_db(grab, config.TEXTURE_DELAY_GAIN_DB),
                               ev.delay_beats * config.SEC_PER_BEAT,
                               repeats=ev.delay_repeats,
                               decay_db=config.TEXTURE_DELAY_DECAY_DB,
                               lp_start=5200.0, lp_factor=0.88, pan_amount=0.45,
                               sr=SR, dry=False)
            start = max(0, n - beat_n)
            total = max(x.shape[0], start + throw.shape[0])
            out = np.zeros((total, 2), np.float32)
            out[:x.shape[0]] = x
            audio.mix_at(out, throw, start)
            x = out
    return x


# Per-stem high-pass for the source style: only rumble comes off; these are the
# album's own parts at their own balance.
STEM_HPF_HZ = {"drums": 30.0, "bass": 25.0, "other": 40.0, "vocals": 70.0}


def _render_stem_event(ev, cache):
    """One stem of a segment (source style): the song's own part, kept as it is."""
    clip = _loop_audio(ev.wav, cache,
                       max_crest_db=config.LOOP_MAX_CREST_DB if ev.stem == "drums" else None)
    n = int(round(ev.bars * config.SEC_PER_BAR * SR))
    x = audio.tile_to(clip, n)
    if getattr(ev, "sweep_from_hz", 0.0):
        x = fx.sweep(x, ev.sweep_from_hz, ev.lpf_hz, SR, resonance=0.2)
    elif ev.lpf_hz < 17000:
        x = audio.lpf(x, ev.lpf_hz, SR, order=2)
    x = audio.hpf(x, STEM_HPF_HZ.get(ev.stem, 30.0), SR, order=2)
    if abs(ev.pan) > 1e-3:
        x = audio.pan(x, ev.pan)
    x = audio.gain_db(x, ev.gain_db)
    fade_s = ev.fade_beats * config.SEC_PER_BEAT
    return audio.fade(x, in_s=min(0.006, fade_s), out_s=fade_s, sr=SR, shape="sqrt")


def album_tonal_target(plan, max_seconds=90.0, sr=SR):
    """The octave balance of the album itself, from the segments this plan uses.

    Each segment's stems are summed back into the original mix and measured; the
    source-style master is pulled toward THAT, rather than toward a dance-music
    reference that would make every album come out the same shape.
    """
    groups = {}
    for ev in plan.loop_events:
        if getattr(ev, "kind", "") == "stem" and ev.group:
            groups.setdefault(ev.group, {})[ev.stem] = ev.wav
    chunks, total = [], 0
    for g in sorted(groups):
        try:
            mix = sum(audio.read(w) for w in groups[g].values())
        except Exception:                  # noqa: BLE001 - a missing file costs one sample
            continue
        chunks.append(mix)
        total += mix.shape[0]
        if total > max_seconds * sr:
            break
    if not chunks:
        return None
    prof = audio.octave_profile(np.vstack(chunks), sr)
    return {c: float(v) for c, v in zip(audio.OCTAVES, prof)}


def _render_event(ev, cache, full_range=False):
    """Turn one LoopEvent into a stereo clip ready to be mixed in.

    `full_range`: no synth kick this run, so the album's own kick carries the low
    end and the loops keep it.
    """
    if getattr(ev, "kind", "drum") == "texture":
        return _render_texture_event(ev, cache)
    if getattr(ev, "kind", "drum") == "stem":
        return _render_stem_event(ev, cache)
    clip = _loop_audio(ev.wav, cache, max_crest_db=config.LOOP_MAX_CREST_DB)
    if ev.reverse:
        clip = clip[::-1].copy()
    n = int(round(ev.bars * config.SEC_PER_BAR * SR))
    x = audio.tile_to(clip, n)
    lead = getattr(ev, "role", "") == "lead"
    lane_hpf = (LANE_HPF_HZ[ev.lane] if 0 <= ev.lane < len(LANE_HPF_HZ) else None)
    if getattr(ev, "sweep_from_hz", 0.0):
        # the filter intro: the album's drums open up from a dark lowpass
        x = fx.sweep(x, ev.sweep_from_hz, ev.lpf_hz, SR, resonance=0.25)
    elif ev.lpf_hz < 17000:
        x = fx.event_filter(x, ev.lpf_hz, ev.energy, SR)
    if getattr(ev, "band", "") == "radio":
        # a distant, transistor-radio version of the loop: the tease before the drop
        x = audio.lpf(audio.hpf(x, 350.0, SR, order=2), 3200.0, SR, order=2)
        x = audio.soft_clip(x * 1.6) / 1.6
    if lane_hpf and not lead:
        x = audio.hpf(x, lane_hpf, SR, order=2)       # a top loop: no body
    else:
        x = audio.hpf(x, 40.0 if (lead or full_range) else config.LOOP_HPF_HZ, SR,
                      order=2)
    if ev.reverb_wet > 0.06:
        x = fx.room_send(x, SR, mix=ev.reverb_wet)[:n + int(0.6 * SR)]
    x = audio.pan(x, ev.pan)
    x = audio.gain_db(x, ev.gain_db)
    # fast in, slower out: the attack is the snap, the release can breathe
    fade_s = ev.fade_beats * config.SEC_PER_BEAT
    return audio.fade(x, in_s=fade_s * 0.3, out_s=fade_s, sr=SR, shape="sqrt")


def _apply_fills(plan, loop_bus, sr=SR):
    """Phrase-end fills that act on the album's drums. (Kick drops and snare rolls
    are rendered by the bed.)"""
    beat_n = int(round(config.SEC_PER_BEAT * sr))
    for k, f in enumerate(getattr(plan, "fills", None) or []):
        start = int(round((f["bar"] * config.BEATS_PER_BAR + f["beat"]) * beat_n))
        length = int(round(f["beats"] * beat_n))
        if f["kind"] == "roll":
            if f["beats"] >= 2:
                half = length // 2
                audio.stutter(loop_bus, start, half, beat_n // 2)
                audio.stutter(loop_bus, start + half, length - half, beat_n // 4)
            else:
                audio.stutter(loop_bus, start, length, beat_n // 4)
        elif f["kind"] == "reverse":
            audio.reverse_span(loop_bus, start, length)
        elif f["kind"] == "gate":
            pat = ((1, 0, 1, 1), (1, 1, 0, 1), (1, 0, 0, 1), (1, 0, 1, 0))[k % 4]
            audio.gate_span(loop_bus, start, length, beat_n // 4, pat)


def _apply_ending(plan, mix, total_n, loop_bus, sr=SR):
    """Shape the last moments. Returns the mix trimmed to its final length."""
    beat_n = int(round(config.SEC_PER_BEAT * sr))
    bar_n = beat_n * config.BEATS_PER_BAR
    ending = getattr(plan, "ending", "fade")
    ring = int(3.0 * sr)
    if ending == "tape-stop":
        stop = int(beat_n * (2 if config.TARGET_BPM < 120 else 4))
        audio.tape_stop(mix, total_n - stop, stop)
        out = mix[:total_n].copy()
        return audio.fade(out, in_s=0.0, out_s=0.01, sr=sr)
    if ending in ("button", "solo", "echo-out"):
        out = np.zeros((total_n + ring, 2), np.float32)
        out[:total_n] = audio.fade(mix[:total_n], out_s=0.012, sr=sr)
        if ending == "echo-out":
            # the last beat, thrown into a darkening tempo-synced echo
            grab = audio.fade(mix[total_n - beat_n:total_n], in_s=0.003, out_s=0.01,
                              sr=sr)
            d = 0.75 if config.TARGET_BPM >= 120 else 1.0
            reps = int(min(12, ring // int(d * beat_n)))
            tail = audio.echo(grab, d * config.SEC_PER_BEAT, repeats=reps,
                              decay_db=-3.5, lp_start=6000.0, lp_factor=0.85,
                              pan_amount=0.35, sr=sr, dry=False)
            audio.mix_at(out, audio.gain_db(tail, 2.0), total_n - beat_n)
        else:
            # one final hit on the downbeat: the downbeat of the last bar (the whole
            # mix for a button, the album's drums alone after a solo), ringing out
            src = mix if ending == "button" else loop_bus
            a = max(0, total_n - bar_n)
            hit = audio.fade(src[a:a + beat_n].copy(), in_s=0.0, out_s=beat_n / sr * 0.6,
                             sr=sr)
            wet = audio.reverb(hit, seconds=2.6, damp_hz=5000.0, predelay_ms=10.0,
                               wet_only=True)
            audio.mix_at(out, hit, total_n)
            # the ring-out a few dB under the hit (the wet path runs ~13 dB hot)
            audio.mix_at(out, audio.gain_db(wet, -4.0 - audio.REVERB_WET_GAIN_DB),
                         total_n)
        return audio.fade(out, out_s=0.8, sr=sr)
    # "fade": the old ending
    return audio.fade(mix[:total_n].copy(), in_s=0.0, out_s=2.5, sr=sr, shape="sqrt")


# Loop-bus level swing from energy 0 to energy 1. 17 dB buried the borrowed drums in
# the quieter sections; 12 dB still reads as a build (the bed's own voices scale with
# energy too) while keeping the album's drums audible throughout.
LOOP_MACRO_RANGE_DB = 12.0


def macro_envelope(plan, n, range_db=LOOP_MACRO_RANGE_DB, sr=SR):
    """Per-sample gain from the plan's energy curve, smoothed over ~a beat.

    One envelope, derived from the same curve the arranger used, carries the whole
    dynamic build. Smoothing matters: stepping the gain at bar lines would click.
    """
    from scipy.ndimage import uniform_filter1d
    g = np.ones(n, dtype=np.float32)
    for b in plan.bars:
        s = int(b.index * config.SEC_PER_BAR * sr)
        e = min(n, int((b.index + 1) * config.SEC_PER_BAR * sr))
        if s >= n:
            break
        g[s:e] = audio.db2lin(-range_db * (1.0 - b.energy))
    if n > int(config.SEC_PER_BAR * sr):
        g[int(plan.total_bars * config.SEC_PER_BAR * sr):] = g[
            min(n - 1, int(plan.total_bars * config.SEC_PER_BAR * sr) - 1)]
    return uniform_filter1d(g, size=max(3, int(0.5 * sr)), mode="nearest")


def render(plan, meta=None, verbose=True, return_stems=False):
    """Render the plan. Returns (master, info dict)."""
    rng = np.random.default_rng(plan.seed)
    total_n = int(round(plan.total_bars * config.SEC_PER_BAR * SR))
    tail_n = int(6.0 * SR)

    t0 = time.time()
    source = getattr(plan, "style", "techno") == "source"
    if source:
        # nothing synthesized: the album is the whole piece
        bed = np.zeros((total_n + tail_n, 2), np.float32)
        atmos = np.zeros((total_n + tail_n, 2), np.float32)
        kick_times = []
    else:
        if verbose:
            print(f"  synthesizing ambient techno bed "
                  f"({'chords' if plan.chords else 'drone, no chords'}) ...", flush=True)
        bed, kick_times, atmos = techno.render_bed(plan, plan.key, plan.key_scale, rng,
                                                  chords=plan.chords, bass=plan.bass)
    bed = audio.pad_to(bed, total_n + tail_n)
    atmos = audio.pad_to(atmos, total_n + tail_n)
    t_bed = time.time() - t0

    # Each loop event is an independent chain (filter -> reverb -> pan -> fade), so
    # they render concurrently; only the mixing is serial. Results arrive in event
    # order, which keeps the output bit-identical to a single-worker run.
    t0 = time.time()
    workers = parallel.worker_count("cpu", n_items=len(plan.loop_events),
                                   per_worker_gb=0.4)
    if verbose:
        print(f"  placing {len(plan.loop_events)} loop events "
              f"({workers} worker{'s' if workers != 1 else ''}) ...", flush=True)
    loop_bus = np.zeros((total_n + tail_n, 2), np.float32)
    texture_bus = np.zeros((total_n + tail_n, 2), np.float32)
    music_bus = np.zeros((total_n + tail_n, 2), np.float32)   # source: pitched stems
    cache = {}
    done = 0
    full_range = not kick_times              # no synth kick: keep the album's lows
    for ev, clip in parallel.imap_ordered(lambda e: _render_event(e, cache, full_range),
                                          plan.loop_events, workers):
        kind = getattr(ev, "kind", "drum")
        if kind == "texture":
            bus = texture_bus
        elif kind == "stem" and ev.stem != "drums":
            bus = music_bus
        else:
            bus = loop_bus
        audio.mix_at(bus, clip, ev.bar * config.SEC_PER_BAR * SR)
        done += 1
        if verbose and done % 40 == 0:
            print(f"    {done}/{len(plan.loop_events)}", flush=True)
    t_events = time.time() - t0

    _apply_fills(plan, loop_bus)
    # sidechain the borrowed drums against the synth kick — low band only, so the
    # album's hats and snares don't pump
    if len(kick_times):
        loop_bus = audio.duck_low(loop_bus, kick_times,
                                  split_hz=config.LOOP_DUCK_SPLIT_HZ,
                                  low_db=config.LOOP_DUCK_LOW_DB,
                                  high_db=config.LOOP_DUCK_HIGH_DB,
                                  release_ms=config.LOOP_DUCK_RELEASE_MS, sr=SR)
    loop_bus = audio.peaking(loop_bus, config.LOOP_DEMUD_HZ, config.LOOP_DEMUD_DB,
                             q=0.8, sr=SR)
    loop_bus = audio.high_shelf(loop_bus, config.LOOP_AIR_HZ, config.LOOP_AIR_DB)
    # attack enhancement before the soft clip, and a gentler clip: tanh at 1.15 was
    # rounding off the very transients we want to hear
    if source:
        f_hz, g_db = config.SOURCE_DRUM_LOW_SHELF
        loop_bus = audio.low_shelf(loop_bus, f_hz, g_db, SR)
    loop_bus = audio.transient_shape(
        loop_bus, amount=config.SOURCE_LOOP_TRANSIENT if source else config.LOOP_TRANSIENT,
        sr=SR)
    loop_bus = fx.parallel_compress(
        loop_bus, config.SOURCE_LOOP_PARALLEL if source else config.LOOP_PARALLEL, SR)
    loop_bus = audio.soft_clip(loop_bus, drive=1.05) * 0.90
    # the build: one smooth energy-derived envelope across the whole loop bus
    macro_db = config.SOURCE_MACRO_RANGE_DB if source else LOOP_MACRO_RANGE_DB
    env = macro_envelope(plan, loop_bus.shape[0], range_db=macro_db)[:, None]
    loop_bus *= env
    if source:
        # the album's own kicks carve room in the bass for themselves
        kicks = audio.kick_onsets(loop_bus[:total_n], SR)
        if len(kicks) and config.SOURCE_KICK_DUCK_DB > 0:
            music_bus = audio.duck_low(music_bus, kicks,
                                       split_hz=config.SOURCE_KICK_DUCK_SPLIT_HZ,
                                       low_db=config.SOURCE_KICK_DUCK_DB,
                                       high_db=config.SOURCE_KICK_DUCK_HIGH_DB,
                                       attack_ms=4.0,
                                       release_ms=config.SOURCE_KICK_DUCK_RELEASE_MS,
                                       sr=SR)
        f_hz, g_db = config.SOURCE_MUSIC_DEMUD
        music_bus = audio.peaking(music_bus, f_hz, g_db, q=0.9, sr=SR)
        music_bus *= env

    n_tex = sum(1 for e in plan.loop_events if getattr(e, "kind", "drum") == "texture")
    if n_tex:
        texture_bus = audio.duck(texture_bus, kick_times, depth_db=3.0,
                                 release_ms=200.0, sr=SR)
        texture_bus = audio.gain_db(texture_bus, config.TEXTURE_LEVEL_DB)

    # this run's delights (pedalboard), placed at real bars by the arranger. The bed
    # is passed scaled to its mix level so a mute-drop silences it too.
    fx_log = []
    bed = audio.gain_db(bed, -3.0)
    if plan.delights and fx.available():
        for d in plan.delights:
            try:
                fx_log.append(fx.apply_delight(
                    d, loop_bus, atmos, SR,
                    texture_bus=music_bus if source else texture_bus, bed_bus=bed))
            except Exception as e:        # noqa: BLE001 - never lose a mix to an fx
                fx_log.append(f"!! {d.get('name')}: {type(e).__name__}: {e}")
        if verbose:
            for line in fx_log:
                print(f"  fx: {line}", flush=True)

    t0 = time.time()
    if verbose:
        print("  mixing master ...", flush=True)
    # each bus's ACTUAL contribution, so what we measure is what is in the mix
    loop_level = 0.0 if source else config.LOOP_LEVEL_DB
    contrib = {"bed": bed,
               "atmos": audio.gain_db(atmos, 0.0),
               "loops": audio.gain_db(loop_bus, loop_level),
               "texture": texture_bus}
    if source:
        contrib["music"] = music_bus
    pre = sum(contrib.values())
    tonal = None
    album_target = album_tonal_target(plan) if source else None
    if album_target:
        album_target = {c: v + config.SOURCE_TONAL_TILT.get(c, 0.0)
                        for c, v in album_target.items()}
    if source and album_target and config.SOURCE_TONAL_STRENGTH > 0:
        pre, tonal = audio.tonal_match(pre, album_target,
                                       strength=config.SOURCE_TONAL_STRENGTH, sr=SR,
                                       analyse=pre[:total_n])
    elif source:
        pass                     # no album measurement: leave the album's tone alone
    elif config.MASTER_TONAL_STRENGTH > 0:
        # adaptive: pull this mix part of the way toward a target balance, measured
        # on the body of the piece (not the ring-out tail)
        pre, tonal = audio.tonal_match(pre, config.TONAL_TARGET,
                                       strength=config.MASTER_TONAL_STRENGTH, sr=SR,
                                       analyse=pre[:total_n])
    else:
        # the old fixed tilt
        pre = audio.high_shelf(pre, config.MASTER_TILT_HIGH_HZ, config.MASTER_TILT_HIGH_DB)
        pre = audio.low_shelf(pre, config.MASTER_TILT_LOW_HZ, config.MASTER_TILT_LOW_DB)
    pre = _apply_ending(plan, pre, total_n, audio.gain_db(loop_bus, loop_level), SR)

    # Loudness, not peak: gain the whole mix to MASTER_LUFS into a true-peak
    # limiter, but never let the limiter take more than MASTER_MAX_GR_DB off the
    # peaks — a peaky album lands a little quieter instead of being crushed. The
    # gain is ONE scalar for the whole piece, so section-to-section dynamics (the
    # build) are untouched apart from the top few dB of transients. Renders used to
    # be peak-normalized after a fixed 6.5 dB shave: -13.8 to -17 LUFS depending on
    # the album, with true peaks up to +0.3 dBTP.
    ceiling = config.MASTER_TRUE_PEAK
    # measured on the body of the piece: a button's final hit plus its reverb can be
    # the single biggest peak, and letting it set the gain dropped a whole render
    # 5 dB to protect one note (the limiter still catches it)
    body = pre[:total_n]
    lufs_pre = audio.lufs(body)
    tp_pre = audio.true_peak_dbfs(body)
    max_gain = ceiling + (config.SOURCE_MAX_GR_DB if source
                          else config.MASTER_MAX_GR_DB) - tp_pre
    gain = min(config.MASTER_LUFS - lufs_pre, max_gain)

    def _peak_stage(x):
        if source:      # clip the tops first, so the limiter only does the last bit
            x = audio.clip_peaks(x, ceiling + config.SOURCE_LIMIT_SHARE_DB,
                                 knee_db=config.SOURCE_CLIP_KNEE_DB)
        return audio.limiter(x, ceiling_db=ceiling)
    master = _peak_stage(audio.gain_db(pre, gain))
    # limiting itself costs loudness (~1 dB at 4-5 dB of peak reduction), so measure
    # what came out and correct once, still inside the GR cap
    short = config.MASTER_LUFS - audio.lufs(master[:total_n])
    if short > 0.3 and gain < max_gain - 0.05:
        gain = min(gain + short, max_gain)
        master = _peak_stage(audio.gain_db(pre, gain))
    gr_db = round(max(0.0, tp_pre + gain - audio.true_peak_dbfs(master)), 2)
    tp = audio.true_peak_dbfs(master)
    if tp > ceiling:                     # resampler ringing can leave a hair over
        master = audio.gain_db(master, ceiling - tp)
        gain += ceiling - tp
    master = audio.fade(master, in_s=0.005, out_s=0.0, sr=SR)
    norm_db = gain

    info = {
        "limiter_gr_db": gr_db,
        "lufs": round(audio.lufs(master), 2),
        "true_peak_dbtp": round(audio.true_peak_dbfs(master), 2),
        "tonal_eq_db": tonal,
        "style": "source" if source else "techno",
        "variant": getattr(plan, "variant", None),
        "intro": getattr(plan, "intro", None),
        "ending": getattr(plan, "ending", None),
        "groove": (getattr(plan, "kit", None) or {}).get("groove"),
        "duration_s": round(master.shape[0] / SR, 3),
        "bars": plan.total_bars, "bpm": config.TARGET_BPM,
        "loop_events": len(plan.loop_events),
        "unique_loops": len({e.loop_id for e in plan.loop_events}),
        "texture_events": n_tex,
        "songs_used": len({e.track_no for e in plan.loop_events}),
        "same_song_overlaps": len(arrange.check_overlaps(plan)),
        "same_song_rule": plan.same_song_rule,
        "self_overlaps": len(arrange.check_self_overlaps(plan)),
        "peak_dbfs": round(audio.peak_dbfs(master), 2),
        "rms_dbfs": round(audio.dbfs(master), 2),
        "seed": plan.seed, "key": plan.key, "key_scale": plan.key_scale,
        "chords": plan.chords,
        "pedalboard": fx.version() if fx.available() else None,
        "delights": fx_log or [d["name"] for d in plan.delights],
        "workers": workers,
        "timings_s": {"bed": round(t_bed, 1), "events": round(t_events, 1),
                      "master": round(time.time() - t0, 1)},
    }
    if verbose:
        print(f"  timings: bed {t_bed:.1f}s  events {t_events:.1f}s  "
              f"master {info['timings_s']['master']:.1f}s", flush=True)
    if return_stems:
        # post-gain and post-normalization: directly comparable to `master`
        info["stems"] = {k: audio.gain_db(v[:total_n], norm_db)
                         for k, v in contrib.items()}
    return master, info


def section_levels(master, plan):
    """Per-section RMS — a quick numeric read on whether the build actually builds."""
    out = []
    for s in plan.sections:
        s0 = int(s["start_bar"] * config.SEC_PER_BAR * SR)
        s1 = int((s["start_bar"] + s["bars"]) * config.SEC_PER_BAR * SR)
        seg = master[s0:min(s1, master.shape[0])]
        out.append((s["name"], round(audio.dbfs(seg), 2)))
    return out
