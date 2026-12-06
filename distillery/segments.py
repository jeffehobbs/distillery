"""Segments: time-aligned slices of a song, kept as its separate stems.

The drum-loop pool cuts each song's drums in isolation, and the techno style lays
them over a synthesized bed — so every piece came out sounding like the bed. A
segment is the opposite: one bar-aligned window of the ORIGINAL song (2 or 4 bars),
cut from all four Demucs stems at once, so the arranger can play the song back as
itself (all stems up) or take it apart (drums out, bass and drums only, the melodic
part alone...) without anything synthesized in the way.

Retiming keeps the stems phase-locked: every stem of a window is mapped onto the
same exact number of target samples. Drums are resampled, as the drum loops are
(transients stay sharp; a small pitch move is harmless on drums). The pitched stems
are time-stretched with Rubber Band instead, so the album's bass, chords and voices
keep their real key — resampling them by a few semitones is the difference between
hearing the record and hearing a chipmunk of it.

Stems are written with ONE gain per segment, never normalized one by one: their
balance against each other IS the original mix.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import audio, config, loops as loopmod

BEATS_PER_BAR = config.BEATS_PER_BAR
PITCHED = ("bass", "other", "vocals")


def segments_index(slug):
    return loopmod.retimed_dir(slug) / "segments.json"


def _stretch(clip, n_out, sr=config.SR):
    """Time-stretch `clip` (samples, 2) to exactly n_out samples, pitch kept."""
    import pedalboard
    clip = audio.to_stereo(clip)
    if clip.shape[0] < 64:
        return audio.fit_length(clip, n_out)
    factor = clip.shape[0] / float(n_out)          # >1 shortens
    if abs(factor - 1.0) < 1e-4:
        return audio.fit_length(clip, n_out)
    y = pedalboard.time_stretch(np.ascontiguousarray(clip.T, dtype=np.float32), sr,
                                stretch_factor=float(factor), high_quality=True,
                                transient_mode="crisp")
    return audio.fit_length(np.ascontiguousarray(y.T), n_out)


def _retime_stem(raw, n_loop, n_target, stem, xfade_ms=config.XFADE_MS):
    """Map a stem window (+post-roll) onto n_target samples and wrap it seamlessly."""
    n_x = int(round(xfade_ms * config.SR / 1000.0))
    scale = n_target / float(n_loop)
    n_whole = int(round(raw.shape[0] * scale))
    if stem == "drums":
        whole = audio.resample_len(audio.to_stereo(raw), n_whole)
    else:
        whole = _stretch(raw, n_whole)
    if whole.shape[0] >= n_target + n_x:
        return audio.xfade_wrap(whole, n_target, n_x)
    return audio.fit_length(whole, n_target)


def _song_energy(track):
    """Inputs for the arranger's per-song energy, recorded with every segment."""
    return {"onset_rate": round(float(track.get("onset_rate") or 0.0), 3),
            "loudness_lufs": round(float(track.get("loudness_lufs") or -20.0), 2),
            "danceability": round(float(track.get("danceability") or 0.0), 3),
            "dynamic_complexity": round(float(track.get("dynamic_complexity") or 0.0), 3)}


def extract_track_segments(track, slug, bar_sizes=config.SEGMENT_BAR_SIZES,
                           per_size=config.SEGMENTS_PER_SIZE,
                           xfade_ms=config.XFADE_MS):
    """Cut + retime the best-looping windows of one song, as aligned stems."""
    beats = np.asarray(track.get("beats_position") or [], dtype=float)
    if beats.size < 8:
        print(f"  ! {track['name']}: no usable beat grid")
        return []
    stem_paths = {s: track.get(f"{s}_path") for s in config.SOURCE_STEMS}
    stem_paths = {s: p for s, p in stem_paths.items() if p and Path(p).exists()}
    if "drums" not in stem_paths or len(stem_paths) < 2:
        print(f"  ! {track['name']}: segments need the separated stems")
        return []

    # Windows are scored on the FULL MIX: a segment should loop as the song, not
    # just as its drums.
    times, mfccs, cents, energies = loopmod._frame_features(track["path"])
    if energies.size == 0:
        return []
    ref = float(np.sqrt(np.percentile(energies, 90)))
    gate = 0.35 * ref                 # the song's body, not its fade-in or count-off
    phase = loopmod._pick_phase(beats, times, energies)
    stems = {s: audio.read(p) for s, p in stem_paths.items()}
    out_dir = loopmod.retimed_dir(slug)
    out_dir.mkdir(parents=True, exist_ok=True)

    made = []
    taken = []                        # (t0, t1) already used, across sizes
    for bars in bar_sizes:
        step = int(round(bars * BEATS_PER_BAR))
        cands = []
        start = phase
        while start + step < beats.size:
            t0, t1 = float(beats[start]), float(beats[start + step])
            m = loopmod._window_metrics(t0, t1, beats[start:start + step + 1],
                                        times, mfccs, energies)
            if m is not None and m["rms"] >= gate:
                cands.append({"t0": t0, "t1": t1, "m": m, "beats": step})
            # step a whole bar at a time so 4-bar windows can start on any bar
            start += BEATS_PER_BAR
        if not cands:
            continue
        loopmod._normalize_scores(cands)
        cands.sort(key=lambda c: c["score"], reverse=True)
        n_made = 0
        for c in cands:
            if n_made >= per_size:
                break
            # distinct passages: no overlap with a window already taken
            if any(c["t0"] < b and a < c["t1"] for a, b in taken):
                continue
            dur = c["t1"] - c["t0"]
            loop_bpm = c["beats"] * 60.0 / dur
            rate, mult = loopmod.choose_rate(loop_bpm)
            out_beats = c["beats"] * mult
            if abs(out_beats - round(out_beats)) > 1e-6 or round(out_beats) < 1:
                mult, out_beats = 1.0, c["beats"]
            out_beats = int(round(out_beats))
            n_target = int(round(out_beats * config.SEC_PER_BEAT * config.SR))
            n_loop = int(round(dur * config.SR))
            n_x = int(round(xfade_ms * config.SR / 1000.0))
            i0 = int(round(c["t0"] * config.SR))
            post = int(n_loop * 0.08) + 2 * n_x + 256
            rendered = {}
            for s, a in stems.items():
                raw = a[i0:i0 + n_loop + post]
                if raw.shape[0] < n_loop:
                    rendered = {}
                    break
                rendered[s] = _retime_stem(raw, n_loop, n_target, s, xfade_ms)
            if not rendered:
                continue
            mix = sum(rendered.values())
            mix_db = audio.dbfs(mix)
            if not np.isfinite(mix_db) or mix_db < -50:
                continue
            g = config.LOOP_TARGET_DBFS - mix_db       # one gain for the whole segment
            stem_db, wavs = {}, {}
            name = (f"{track['track_no']:02d}_seg_{bars:g}bar_{out_beats}b_"
                    f"{c['t0']:06.1f}s_l{c['score']:.3f}")
            for s, x in rendered.items():
                lvl = audio.dbfs(x)
                rel = round(float(lvl - mix_db), 2) if np.isfinite(lvl) else -99.0
                # a stem that is essentially absent here (an instrumental's vocal
                # stem is Demucs bleed) is not kept: it would only add noise
                if rel < config.SEGMENT_STEM_FLOOR_DB:
                    continue
                stem_db[s] = rel
                p = out_dir / f"{name}_{s}.wav"
                audio.write(p, audio.gain_db(x, g), subtype="FLOAT")
                wavs[s] = str(p)
            if "drums" not in wavs and len(wavs) < 2:
                continue
            harm = [rendered[s] for s in ("bass", "other") if s in rendered]
            k, sc, ks = (loopmod.detect_key(sum(harm)) if harm else (None, None, 0.0))
            dseg = cents[(times >= c["t0"]) & (times < c["t1"])]
            _tex, dens = loopmod._texture(rendered["drums"],
                                          float(np.mean(dseg)) if dseg.size else 0.0)
            made.append({
                "id": f"{slug}:{name}", "kind": "segment",
                "cut": config.SEGMENT_CUT_VERSION,
                "track_no": track["track_no"], "track_name": track["name"],
                "track_title": track.get("tag_title"),
                "src_fp": config.fingerprint(track["path"]),
                "target_bpm": config.TARGET_BPM,
                "src_bars": bars, "src_beats": c["beats"],
                "src_start_s": round(c["t0"], 3), "src_dur_s": round(dur, 3),
                "src_bpm": round(loop_bpm, 2), "track_bpm": round(track["bpm"], 2),
                "stretch": round(n_target / float(n_loop), 5),
                "out_beats": out_beats, "out_bars": out_beats / BEATS_PER_BAR,
                "loopability": round(c["score"], 4),
                "mix_dbfs_raw": round(float(mix_db), 2),
                "position": round(c["t0"] / max(1.0, track.get("duration_s") or 1.0), 3),
                "stems": wavs, "stem_db": stem_db,
                "drum_density": round(dens, 2),
                "seg_key": k, "seg_scale": sc, "seg_key_strength": round(ks, 4),
                "key": track.get("key"), "key_scale": track.get("key_scale"),
                "camelot": track.get("camelot"),
                "song": _song_energy(track),
            })
            taken.append((c["t0"], c["t1"]))
            n_made += 1
    made.sort(key=lambda d: (-d["out_bars"], -d["loopability"]))
    print(f"  {track['name']}: {len(made)} segments "
          f"(stems {', '.join(sorted(stem_paths))}; bpm {track['bpm']:.1f} -> "
          f"{config.TARGET_BPM:g})")
    return made


def extract_album_segments(tracks, slug, force=False):
    """Segments for every track that has stems, cached per track and per tempo."""
    index = segments_index(slug)
    have_stems = [t for t in tracks if t.get("drums_path")]
    fps = {t["track_no"]: config.fingerprint(t["path"]) for t in have_stems}
    cached = []
    if index.exists() and not force:
        try:
            cached = [s for s in json.loads(index.read_text())
                      if s.get("cut", 0) >= config.SEGMENT_CUT_VERSION
                      and s.get("src_fp") == fps.get(s["track_no"])
                      and all(Path(p).exists() for p in s["stems"].values())]
        except (json.JSONDecodeError, KeyError, TypeError):
            cached = []
    done = {s["track_no"] for s in cached}
    todo = [t for t in have_stems if t["track_no"] not in done]
    if cached:
        print(f"  cached: {len(cached)} segments from {len(done)} tracks")
    new = []
    if todo:
        new = loopmod._extract_parallel(todo, slug, {}, label="segment",
                                        module="distillery.segments")
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(cached + new, indent=2))
    want = {t["track_no"] for t in tracks}
    return [s for s in cached + new if s["track_no"] in want]


if __name__ == "__main__":            # child-process entry: cut one track's segments
    _job = json.loads(Path(sys.argv[1]).read_text())
    if _job.get("target_bpm"):
        config.set_tempo(_job["target_bpm"])
    _made = extract_track_segments(_job["track"], _job["slug"], **_job["kw"])
    Path(_job["out"]).write_text(json.dumps(_made))
