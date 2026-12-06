"""The source-style arrangement: the album, in its own running order, taken apart
and put back together.

    section 1          section 2          section 3   ...
    song A             song C             song F          (album order)
    |drums|groove|full|full|music|groove|full|full|inst|...  (4-bar phrases)
       + other songs' drums layered on top, more of them where the song is hotter

Every section features ONE song from the album and is built from that song's own
segments (time-aligned stem slices, see segments.py): a phrase plays some subset of
its stems — drums alone, drums and bass, everything, the melodic part with the drums
out — following a per-section script. Nothing is synthesized: there is no kick, no
bass line, no drone. The energy of a section comes mostly from the song it features
(how busy, loud and danceable that song is next to the rest of the album), so the
shape of the piece is the shape of the record.

The harmony stays the record's too. Pitched stems are time-stretched, not
resampled, so each song keeps its own key, and pitched material from two different
songs never sounds at once: songs change at section boundaries, and only drums
(from other songs) are layered across them.

The same-song rule still holds for everything that is not one segment's own stems:
two drum loops from one song never overlap, and no other song's loop comes from the
song being featured.
"""
import math
import re

import numpy as np

from . import config
from .arrange import (BarSpec, LoopEvent, Plan, _overlapping_tracks, _score_loop,
                      _targets, _weighted)

BEATS_PER_BAR = config.BEATS_PER_BAR
PHRASE = 4

# Which stems a phrase plays.
MASKS = {
    "drums":  ("drums",),
    "groove": ("drums", "bass"),
    "inst":   ("drums", "bass", "other"),
    "full":   ("drums", "bass", "other", "vocals"),
    "music":  ("bass", "other", "vocals"),     # the drums drop out
    "bare":   ("other", "vocals"),              # just the song's melodic part
}
# Phrase-by-phrase masks for one section. The first and last entries are kept; the
# middle is repeated or trimmed to fit the section's phrase count.
SCRIPTS = {
    "build-in":    ("drums", "groove", "full", "full"),
    "straight":    ("full", "inst", "full", "full"),
    "breakdown":   ("full", "music", "groove", "full"),
    "strip":       ("inst", "groove", "drums", "full"),
    "drop-out":    ("full", "full", "music", "full"),
    "groove-ride": ("groove", "inst", "inst", "full"),
}
# script -> weight at low energy, weight at high energy
SCRIPT_WEIGHTS = {
    "build-in":    (0.6, 1.0),
    "straight":    (0.4, 1.2),
    "breakdown":   (1.2, 0.6),
    "strip":       (0.8, 0.8),
    "drop-out":    (1.0, 0.7),
    "groove-ride": (1.0, 0.8),
}
INTRO_STYLES = {
    "cold":     1.0,   # the first song's drums alone
    "bare":     0.9,   # the first song's melodic part alone, then the drums land
    "filter":   0.8,   # the first song opening up from a dark lowpass
    "straight": 0.5,   # straight in
}
ENDINGS = {"button": 1.0, "echo-out": 1.0, "tape-stop": 0.5, "fade": 0.8, "solo": 0.6}

STEM_LANES = {"drums": 0, "bass": 10, "other": 11, "vocals": 12}
TOP_LANES = (1, 2)


def _norm_title(name):
    """'07_Captain Korma' and '08_Captain Korma' are the same song."""
    t = re.sub(r"^\s*\d+[\s._-]*", "", str(name or "")).lower()
    return re.sub(r"[^a-z0-9]+", "", t) or str(name)


def section_lengths(total_bars, rng):
    """Split the piece into song sections of SOURCE_SECTION_SECONDS each.

    Sections are whole 4-bar phrases (at least two), so every song change lands on
    the phrase grid; only the last section takes the odd bars left over.
    """
    def phrases_for(sec):
        return max(2, int(round(sec / config.SEC_PER_BAR / PHRASE)))
    total_ph, extra = divmod(int(total_bars), PHRASE)
    longest = phrases_for(max(config.SOURCE_SECTION_SECONDS))
    if total_ph <= longest + 2:
        return [total_bars]
    out, left = [], total_ph
    while left > 0:
        if left <= longest + 1:
            out.append(left)
            break
        n = phrases_for(float(rng.choice(config.SOURCE_SECTION_SECONDS)))
        if left - n < 2:
            n = left - 2
        out.append(n)
        left -= n
    out = [n * PHRASE for n in out]
    out[-1] += extra
    return out


def phrase_lengths(n_bars):
    """4-bar phrases; the last absorbs a remainder (so 4-7 bars)."""
    if n_bars < 2 * PHRASE:
        return [n_bars]
    k = n_bars // PHRASE
    out = [PHRASE] * k
    out[-1] += n_bars - PHRASE * k
    return out


def script_masks(script, n):
    s = list(SCRIPTS[script])
    if n <= 1:
        return [s[-1]]
    if n <= len(s):
        return s[:n - 1] + [s[-1]]
    mid = s[1:-1] or [s[0]]
    out = [s[0]]
    i = 0
    while len(out) < n - 1:
        out.append(mid[i % len(mid)])
        i += 1
    return out + [s[-1]]


def song_energies(segments):
    """track_no -> 0..1: how hot each song is RELATIVE TO THE REST OF THE ALBUM.

    Ranked, not min-maxed, so one outlier (a 30-second interlude at -30 LUFS) can't
    squash every other song into the same value.
    """
    songs = {}
    for s in segments:
        songs.setdefault(s["track_no"], s.get("song") or {})
    nos = sorted(songs)
    if len(nos) < 2:
        return {n: 0.65 for n in nos}

    def ranks(key):
        vals = [float(songs[n].get(key) or 0.0) for n in nos]
        order = np.argsort(np.argsort(vals))
        return {n: float(r) / (len(nos) - 1) for n, r in zip(nos, order)}
    onset, loud, dance = ranks("onset_rate"), ranks("loudness_lufs"), ranks("danceability")
    return {n: round(0.4 * onset[n] + 0.35 * loud[n] + 0.25 * dance[n], 4) for n in nos}


def arc(t):
    """A gentle imposed shape: rises into the last third, eases off at the end."""
    return 0.5 + 0.45 * math.sin(math.pi * min(1.0, max(0.0, t)) * 0.85)


def _choose_songs(segments, n_sections, rng):
    """The featured song for each section, in album order.

    Songs with good 4-bar segments are preferred; duplicate titles (an album with
    every song twice, a single edit next to the album version) count once.
    """
    by_song = {}
    for s in segments:
        by_song.setdefault(s["track_no"], []).append(s)
    titles, songs = set(), []
    for tn in sorted(by_song):
        t = _norm_title(by_song[tn][0]["track_name"])
        if t in titles:
            continue
        titles.add(t)
        songs.append(tn)
    if not songs:
        return []
    if len(songs) >= n_sections:
        w = np.array([max(0.05, max(x["loopability"] + 0.3 * (x["out_bars"] >= 4)
                                    for x in by_song[tn])) for tn in songs])
        idx = sorted(rng.choice(len(songs), size=n_sections, replace=False,
                                p=w / w.sum()))
        return [songs[i] for i in idx]
    # fewer songs than sections: walk the album in order again
    start = int(rng.integers(0, len(songs)))
    return [songs[(start + k) % len(songs)] for k in range(n_sections)]


def _pick_segments(song_segs, used, rng):
    """Two segments of the featured song (A and B), fresh ones first."""
    ranked = sorted(song_segs, key=lambda s: (s["id"] in used, -s["out_bars"],
                                              -s["loopability"]))
    a = ranked[int(rng.integers(0, min(2, len(ranked))))]
    rest = [s for s in ranked if s["id"] != a["id"]]
    b = rest[0] if rest else a
    return a, b


def _resolve_mask(mask, seg, vocal_uses):
    """The stems this phrase actually plays from this segment."""
    want = [st for st in MASKS[mask] if st in seg["stems"]]
    if "vocals" in want and vocal_uses.get(seg["id"], 0) >= config.SOURCE_VOCAL_MAX_PHRASES:
        want.remove("vocals")
    if not want:                       # e.g. "bare" on a song with no melodic stem
        want = [st for st in MASKS["full"] if st in seg["stems"]]
    return want


def drum_gain_db(seg):
    """The featured song's drums: a little forward always, and lifted further on a
    song whose drums sit far back in its own mix."""
    rel = (seg.get("stem_db") or {}).get("drums")
    lift = 0.0
    if rel is not None:
        lift = min(config.SOURCE_DRUMS_MAX_LIFT_DB,
                   max(0.0, config.SOURCE_DRUMS_TARGET_REL_DB - float(rel)))
    return config.SOURCE_DRUMS_DB + lift


def roll_source_shape(seed, intro=None, ending=None):
    rng = np.random.default_rng([int(seed), 111])
    i = _weighted(rng, INTRO_STYLES)
    e = _weighted(rng, ENDINGS)
    i = intro if intro in INTRO_STYLES else (config.FORCE_INTRO
                                             if config.FORCE_INTRO in INTRO_STYLES else i)
    e = ending if ending in ENDINGS else (config.FORCE_ENDING
                                          if config.FORCE_ENDING in ENDINGS else e)
    return i, e


def _pick_top(loops, e, blocked, usage, rng, prefer_track=None, avoid_ids=()):
    pool = [l for l in loops if l["track_no"] not in blocked and l["id"] not in avoid_ids]
    if not pool:
        return None
    if prefer_track is not None:
        pref = [l for l in pool if l["track_no"] == prefer_track]
        if pref:
            pool = pref
    tgt = _targets(e)
    tgt["bars"] = 2.0 if e < 0.7 else 4.0
    mean_usage = sum(usage.values()) / max(1, len(usage))
    ranked = sorted(pool, key=lambda l: -_score_loop(l, tgt, usage, None, rng, mean_usage))
    return ranked[int(rng.integers(0, min(6, len(ranked))))]


def _plan_fills(sections, rng):
    fills = []
    for k, s in enumerate(sections):
        end = s["start_bar"] + s["bars"]
        if k + 1 < len(sections) and rng.random() < 0.8:
            kind = _weighted(rng, {"roll": 1.0, "reverse": 0.6, "gate": 0.6})
            beats = 2.0 if kind != "reverse" and rng.random() < 0.4 else 1.0
            fills.append({"bar": end - 1, "beat": 4.0 - beats, "beats": beats,
                          "kind": kind})
        for p in s["phrases"][:-1]:
            if "drums" in p["stems"] and rng.random() < 0.2:
                b = p["bar"] + p["bars"] - 1
                fills.append({"bar": b, "beat": 3.0, "beats": 1.0,
                              "kind": _weighted(rng, {"roll": 1.0, "gate": 0.7})})
    return sorted(fills, key=lambda f: (f["bar"], f["beat"]))


def _roll_delights(sections, rng):
    """One or two edits at real section boundaries, on the drum bus."""
    if len(sections) < 2:
        return []
    peak = max(sections[1:], key=lambda s: s["energy_start"])
    out, taken = [], set()
    n = int(rng.integers(1, 3))
    for name in rng.permutation(["beat-repeat", "mute-drop", "dub-echo", "reverb-throw",
                                 "half-time", "filter-sweep"]):
        if len(out) >= n:
            break
        d = None
        s = sections[int(rng.integers(1, len(sections)))]
        if name in ("beat-repeat", "mute-drop") and peak["start_bar"] >= 1:
            d = {"bar": peak["start_bar"] - 1, "bars": 1}
            if name == "mute-drop":
                d["beats"] = float(rng.choice([1.0, 1.0, 2.0]))
        elif name == "dub-echo":
            d = {"bar": max(0, s["start_bar"] - 2), "bars": 2,
                 "beats": float(rng.choice([0.75, 1.0, 1.5])), "feedback": 0.5}
        elif name == "reverb-throw" and s["start_bar"] >= 1:
            d = {"bar": s["start_bar"] - 1, "bars": 1, "wet": 0.85}
        elif name == "half-time" and s["bars"] >= 8:
            d = {"bar": s["start_bar"] + s["bars"] - 2, "bars": 1}
        elif name == "filter-sweep" and peak["start_bar"] >= 4:
            d = {"bar": peak["start_bar"] - 4, "bars": 4,
                 "f_start": 16000.0, "f_end": 900.0}
        if d and d["bar"] not in taken:
            taken.add(d["bar"])
            out.append({"name": str(name), **d})
    return sorted(out, key=lambda d: d["bar"])


def build_source_plan(segments, loops, key=None, key_scale=None, total_bars=None,
                      seed=None, intro=None, ending=None):
    """Compose a source-style arrangement from an album's segments + drum loops."""
    total_bars = config.TOTAL_BARS if total_bars is None else int(total_bars)
    seed = int(seed if seed is not None else np.random.default_rng().integers(1, 10 ** 9))
    rng = np.random.default_rng(seed)
    intro, ending = roll_source_shape(seed, intro, ending)

    lens = section_lengths(total_bars, rng)
    songs = _choose_songs(segments, len(lens), rng)
    if not songs:
        raise ValueError("no segments to build from")
    by_song = {}
    for s in segments:
        by_song.setdefault(s["track_no"], []).append(s)
    energy = song_energies(segments)
    w = config.SOURCE_SONG_ENERGY_WEIGHT

    plan = Plan(total_bars=total_bars, key=key, key_scale=key_scale, seed=seed,
                chords=False, form="source", variant="album-order", intro=intro,
                ending=ending, style="source")
    usage = {l["track_no"]: 0 for l in loops}
    used_segs, vocal_uses = set(), {}
    events, sections, bars = [], [], []
    last_script = None
    bar0 = 0
    for k, (n_bars, tn) in enumerate(zip(lens, songs)):
        t = (k + 0.5) / len(lens)
        e = round(w * (0.3 + 0.7 * energy.get(tn, 0.5)) + (1 - w) * arc(t), 4)
        e = min(1.0, max(0.15, e))
        table = {name: lo + (hi - lo) * e for name, (lo, hi) in SCRIPT_WEIGHTS.items()
                 if name != last_script}
        script = _weighted(rng, table)
        last_script = script
        plens = phrase_lengths(n_bars)
        masks = script_masks(script, len(plens))
        if k == 0:
            masks[0] = {"cold": "drums", "bare": "bare", "filter": "inst",
                        "straight": masks[0]}[intro]
        if k == len(lens) - 1:
            if ending == "solo" and len(masks) >= 2:
                masks[-2], masks[-1] = "full", "drums"   # the song, then its drums alone
            else:
                masks[-1] = "full"
        seg_a, seg_b = _pick_segments(by_song[tn], used_segs, rng)
        used_segs.update({seg_a["id"], seg_b["id"]})
        nxt = songs[k + 1] if k + 1 < len(songs) else None

        phrases = []
        pbar = bar0
        for j, (pl, mask) in enumerate(zip(plens, masks)):
            seg = seg_a if (j // 2) % 2 == 0 else seg_b
            stems = _resolve_mask(mask, seg, vocal_uses)
            if "vocals" in stems:
                vocal_uses[seg["id"]] = vocal_uses.get(seg["id"], 0) + 1
            sweep = 400.0 if (k == 0 and j == 0 and intro == "filter") else 0.0
            for st in stems:
                events.append(LoopEvent(
                    bar=pbar, bars=pl, lane=STEM_LANES[st],
                    loop_id=f"{seg['id']}:{st}", track_no=tn,
                    track_name=seg["track_name"], wav=seg["stems"][st],
                    gain_db=round(drum_gain_db(seg) if st == "drums" else 0.0, 2),
                    lpf_hz=config.LOOP_LPF_MAX_HZ if not sweep else 12000.0,
                    pan=0.0, reverb_wet=0.0, reverse=False, fade_beats=0.08,
                    energy=e, texture="", kind="stem", stem=st, group=seg["id"],
                    sweep_from_hz=sweep))
            phrases.append({"bar": pbar, "bars": pl, "mask": mask, "segment": seg["id"],
                            "stems": stems})
            pbar += pl

        # other songs' drums on top: none where the song's drums are out, more where
        # the song runs hot; the last phrase previews the next song's drums
        for j, p in enumerate(phrases):
            if "drums" not in p["stems"] or (k == 0 and j == 0 and intro != "straight"):
                continue
            n_tops = 0 if e < 0.45 else (1 if e < 0.7 else 2)
            if rng.random() < 0.25:
                n_tops += int(rng.choice([-1, 1]))
            last = j == len(phrases) - 1 and nxt is not None
            if last:
                n_tops = max(1, n_tops)
            for lane in TOP_LANES[:max(0, min(2, n_tops))]:
                end = p["bar"] + p["bars"]
                blocked = _overlapping_tracks(events, p["bar"], end, lane)
                pref = nxt if (last and lane == TOP_LANES[0]) else None
                loop = _pick_top(loops, e, blocked, usage, rng, prefer_track=pref)
                if loop is None:
                    continue
                lb = max(0.25, loop["out_bars"])
                span = math.floor(p["bars"] / lb) * lb
                if span < lb:
                    continue
                if loop["track_no"] in _overlapping_tracks(events, p["bar"],
                                                           p["bar"] + span, lane):
                    continue
                events.append(LoopEvent(
                    bar=p["bar"], bars=span, lane=lane, loop_id=loop["id"],
                    track_no=loop["track_no"], track_name=loop["track_name"],
                    wav=loop["wav"],
                    gain_db=round(config.SOURCE_TOP_DB - 2.5 * (lane - 1)
                                  + float(rng.normal(0, 0.6)), 2),
                    lpf_hz=config.LOOP_LPF_MAX_HZ,
                    pan=round(float((-1) ** lane * (0.2 + 0.1 * lane)), 3),
                    reverb_wet=0.0, reverse=False, fade_beats=0.25, energy=e,
                    texture=loop.get("texture", ""), kind="drum"))
                usage[loop["track_no"]] = usage.get(loop["track_no"], 0) + 1

        sections.append({"name": f"song-{k + 1}", "start_bar": bar0, "bars": n_bars,
                         "energy_start": e, "energy_end": e, "lanes": 2,
                         "track_no": tn, "track_name": seg_a["track_name"],
                         "script": script, "song_energy": energy.get(tn),
                         "phrases": phrases})
        for i in range(n_bars):
            bars.append(BarSpec(index=bar0 + i, section=f"song-{k + 1}", energy=e,
                                kick=False, hats=False, clap=False, perc=False,
                                pad=False, sub=False, wash=False))
        bar0 += n_bars

    plan.loop_events = sorted(_merge_runs(events), key=lambda x: (x.bar, x.lane))
    plan.sections = sections
    plan.bars = bars
    plan.fills = _plan_fills(sections, np.random.default_rng([seed, 303]))
    plan.delights = _roll_delights(sections, np.random.default_rng([seed, 505]))
    plan.features = [{"section": s["name"], "track_no": s["track_no"],
                      "track_name": s["track_name"], "script": s["script"],
                      "masks": [p["mask"] for p in s["phrases"]]} for s in sections]
    return plan


def _merge_runs(events):
    """Join a stem that keeps playing across phrases into one event, so it isn't
    faded out and struck again at every phrase line. Only when the earlier event is
    a whole number of the loop's repeats, so the merged event stays in phase."""
    out = []
    last = {}
    for ev in sorted(events, key=lambda x: (x.lane, x.bar)):
        prev = last.get(ev.lane)
        if (prev is not None and ev.kind == "stem" and prev.kind == "stem"
                and prev.loop_id == ev.loop_id and abs(prev.end_bar - ev.bar) < 1e-9
                and abs(prev.bars % PHRASE) < 1e-9
                and not prev.sweep_from_hz and not ev.sweep_from_hz):
            prev.bars = prev.bars + ev.bars
            continue
        out.append(ev)
        last[ev.lane] = ev
    return out
