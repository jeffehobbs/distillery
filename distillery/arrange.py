"""The arrangement: what plays where.

The long form is a build with two breakdowns:

    intro  pulse  groove-1  build-1  bd-1  groove-2  build-2  bd-2  climax  outro
     16     16      32        32      16     40        32      12     48      26

Shorter forms have fewer sections, and each form has several VARIANTS (an early
drop, a slow burn, two peaks...). Each run also rolls an intro style, an ending and
phrase-end fills, so two albums at the same length are no longer the same piece.

Excitement is built with knobs moving together, not just "more loops":

  * layer count      1 -> 4 concurrent sample loops
  * lowpass on loops ~4 kHz -> fully open (only deliberate moments go darker)
  * loop gain        one smooth macro envelope from the energy curve
  * reverb           a little roomier early -> dry and present
  * bed voices       kit voices accumulating per the run's groove

**Hard rule: two loops playing at the same time never come from the same song on
the album.** Enforced at selection time by checking the candidate's track number
against every event already scheduled that overlaps the new event's bar range,
and re-verified afterwards by `check_overlaps`.
"""
import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np

from . import config

BEATS_PER_BAR = config.BEATS_PER_BAR


@dataclass
class BarSpec:
    index: int
    section: str
    energy: float
    kick: bool = True
    hats: bool = True
    clap: bool = False
    perc: bool = False
    pad: bool = True
    sub: bool = True
    wash: bool = True


@dataclass
class LoopEvent:
    bar: int
    bars: int
    lane: int
    loop_id: str
    track_no: int
    track_name: str
    wav: str
    gain_db: float
    lpf_hz: float
    pan: float
    reverb_wet: float
    reverse: bool
    fade_beats: float
    energy: float
    texture: str
    kind: str = "drum"
    semitones: float = 0.0
    delay_beats: float = 0.0      # dub throw on the event's tail (0 = none)
    delay_repeats: int = 0
    role: str = ""                # "lead": the album's drums, featured (intro / coda)
    sweep_from_hz: float = 0.0    # >0: lowpass opens from here to lpf_hz over the event
    band: str = ""                # "radio": band-limited 300 Hz-3 kHz, a distant tease
    stem: str = ""                # source style: which stem of a segment this is
    group: str = ""               # source style: the segment it belongs to

    @property
    def end_bar(self):
        return self.bar + self.bars


@dataclass
class Plan:
    total_bars: int
    bars: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    loop_events: list = field(default_factory=list)
    fx_events: list = field(default_factory=list)
    delights: list = field(default_factory=list)
    key: str = None
    key_scale: str = None
    seed: int = 0
    chords: bool = False
    form: str = "long"
    ideas: int = None
    bass: dict = None
    same_song_rule: bool = True   # False on albums too small to sustain it
    variant: str = "classic"      # which shape of the form this run uses
    intro: str = "drone"          # how the piece opens (INTRO_STYLES)
    ending: str = "fade"          # how it lands (ENDINGS)
    kit: dict = None              # this run's synth kit and groove (techno.kit_design)
    fills: list = field(default_factory=list)   # phrase-end fills
    lead: dict = None             # the loop featured in the intro / coda
    style: str = "techno"         # "techno" (synth bed) or "source" (the album itself)
    features: list = None         # source style: the song featured in each section


# Forms. Each is a list of (name, bars, e_start, e_end, lanes, flags); the bar
# numbers are proportions — the whole thing is scaled to the target length.
#
# Short pieces need FEWER sections, not thinner ones. Scaling the 10-section form
# down to three minutes gave a 4-bar second breakdown, which isn't a breakdown, it's
# a stumble. So the section count follows the duration.
_LONG = [
    ("intro",       16, 0.02, 0.10, 0, dict(kick=False, hats=False, sub=False, clap=False, perc=False)),
    ("pulse",       16, 0.12, 0.24, 1, dict(kick=True,  hats=False, clap=False, perc=False)),
    ("groove-1",    32, 0.26, 0.42, 2, dict(clap=False, perc=True)),
    ("build-1",     32, 0.42, 0.60, 2, dict(clap=True,  perc=True)),
    ("breakdown-1", 16, 0.52, 0.14, 1, dict(kick=False, hats=False, clap=False, perc=False)),
    ("groove-2",    40, 0.46, 0.66, 3, dict(clap=True,  perc=True)),
    ("build-2",     32, 0.66, 0.86, 3, dict(clap=True,  perc=True)),
    ("breakdown-2", 12, 0.80, 0.24, 1, dict(kick=False, hats=False, clap=False, perc=False)),
    ("climax",      48, 0.86, 1.00, 4, dict(clap=True,  perc=True)),
    ("outro",       26, 0.60, 0.04, 2, dict(clap=False, perc=True)),
]

_EXTENDED = [   # one breakdown instead of two
    ("intro",       12, 0.02, 0.10, 0, dict(kick=False, hats=False, sub=False, clap=False, perc=False)),
    ("pulse",       12, 0.12, 0.26, 1, dict(kick=True,  hats=False, clap=False, perc=False)),
    ("groove-1",    24, 0.28, 0.44, 2, dict(clap=False, perc=True)),
    ("build-1",     24, 0.44, 0.62, 2, dict(clap=True,  perc=True)),
    ("breakdown-1", 12, 0.56, 0.16, 1, dict(kick=False, hats=False, clap=False, perc=False)),
    ("groove-2",    28, 0.50, 0.70, 3, dict(clap=True,  perc=True)),
    ("build-2",     24, 0.70, 0.88, 3, dict(clap=True,  perc=True)),
    ("climax",      32, 0.88, 1.00, 4, dict(clap=True,  perc=True)),
    ("outro",       12, 0.60, 0.04, 2, dict(clap=False, perc=True)),
]

_SINGLE = [     # one groove, one build, one breakdown, one climax
    # The old single opened on 8 bars of drone alone (-30 to -43 LUFS — on a social
    # feed, a silent first ten seconds) and then 8 bars of muffled kick: about a
    # quarter of a 2:48 piece passed before the album's drums were really heard, and
    # it was the same quarter on every album. The intro is now short and its shape
    # comes from the run's intro style; the pulse is gone.
    ("intro",        6, 0.30, 0.42, 0, dict(kick=False, hats=False, sub=False, clap=False, perc=False)),
    ("groove-1",    22, 0.40, 0.54, 2, dict(clap=False, perc=True)),
    ("build-1",     22, 0.54, 0.74, 3, dict(clap=True,  perc=True)),
    ("breakdown-1", 10, 0.60, 0.25, 1, dict(kick=False, hats=False, clap=False, perc=False)),
    ("climax",      32, 0.82, 1.00, 4, dict(clap=True,  perc=True)),
    ("outro",       12, 0.62, 0.20, 2, dict(clap=False, perc=True)),
]

_SKETCH = [     # no pulse, no breakdown: state it, build it, land it
    ("intro",        4, 0.32, 0.42, 0, dict(kick=False, hats=False, sub=False, clap=False, perc=False)),
    ("groove-1",    16, 0.42, 0.56, 2, dict(clap=False, perc=True)),
    ("build-1",     16, 0.56, 0.78, 3, dict(clap=True,  perc=True)),
    ("climax",      20, 0.86, 1.00, 4, dict(clap=True,  perc=True)),
    ("outro",        8, 0.58, 0.20, 1, dict(clap=False, perc=True)),
]

# name -> (sections, natural duration in minutes when the form is asked for by name)
FORMS = {
    "sketch":   (_SKETCH, 2.25),
    "single":   (_SINGLE, 4.0),
    "extended": (_EXTENDED, 6.0),
    "long":     (_LONG, 9.0),
}

_NO_DRUMS = dict(kick=False, hats=False, clap=False, perc=False)
_INTRO_FLAGS = dict(kick=False, hats=False, sub=False, clap=False, perc=False)

# Other shapes for the same durations. Every nightly piece used to be the same seven
# sections with the same energy curve — the album changed, the piece didn't. A
# section's ROLE is its name up to the first dash (intro, pulse, groove, build,
# breakdown, drop, climax, outro); placement code works from roles, so a variant can
# peak early or skip the breakdown without special cases.
VARIANTS = {
    "sketch": {
        "classic": _SKETCH,
        "punch": [
            ("intro",        4, 0.40, 0.48, 0, _INTRO_FLAGS),
            ("drop-1",      16, 0.78, 0.88, 3, dict(clap=True, perc=True)),
            ("breakdown-1",  8, 0.55, 0.25, 1, _NO_DRUMS),
            ("climax",      20, 0.86, 1.00, 4, dict(clap=True, perc=True)),
            ("outro",        6, 0.60, 0.25, 1, dict(clap=False, perc=True)),
        ],
    },
    "single": {
        "classic": _SINGLE,
        "early-drop": [
            ("intro",        4, 0.36, 0.46, 0, _INTRO_FLAGS),
            ("drop-1",      16, 0.76, 0.86, 3, dict(clap=True, perc=True)),
            ("breakdown-1", 10, 0.55, 0.22, 1, _NO_DRUMS),
            ("groove-2",    14, 0.46, 0.60, 2, dict(clap=False, perc=True)),
            ("build-1",     14, 0.60, 0.80, 3, dict(clap=True, perc=True)),
            ("climax",      28, 0.86, 1.00, 4, dict(clap=True, perc=True)),
            ("outro",       10, 0.62, 0.20, 2, dict(clap=False, perc=True)),
        ],
        "slow-burn": [      # no breakdown: one long climb that never lets go
            ("intro",        6, 0.28, 0.40, 0, _INTRO_FLAGS),
            ("groove-1",    26, 0.40, 0.56, 2, dict(clap=False, perc=True)),
            ("build-1",     30, 0.56, 0.80, 3, dict(clap=True, perc=True)),
            ("climax",      36, 0.86, 1.00, 4, dict(clap=True, perc=True)),
            ("outro",       10, 0.62, 0.20, 2, dict(clap=False, perc=True)),
        ],
        "two-peaks": [
            ("intro",        4, 0.34, 0.44, 0, _INTRO_FLAGS),
            ("groove-1",    16, 0.42, 0.58, 2, dict(clap=False, perc=True)),
            ("drop-1",      16, 0.74, 0.84, 3, dict(clap=True, perc=True)),
            ("breakdown-1",  8, 0.52, 0.22, 1, _NO_DRUMS),
            ("build-1",     12, 0.55, 0.80, 3, dict(clap=True, perc=True)),
            ("climax",      28, 0.86, 1.00, 4, dict(clap=True, perc=True)),
            ("outro",        8, 0.60, 0.20, 2, dict(clap=False, perc=True)),
        ],
    },
    "extended": {
        "classic": _EXTENDED,
        "two-peaks": [
            ("intro",        8, 0.30, 0.42, 0, _INTRO_FLAGS),
            ("groove-1",    24, 0.42, 0.56, 2, dict(clap=False, perc=True)),
            ("drop-1",      24, 0.72, 0.84, 3, dict(clap=True, perc=True)),
            ("breakdown-1", 12, 0.55, 0.18, 1, _NO_DRUMS),
            ("groove-2",    20, 0.46, 0.62, 2, dict(clap=False, perc=True)),
            ("build-1",     20, 0.62, 0.84, 3, dict(clap=True, perc=True)),
            ("climax",      32, 0.88, 1.00, 4, dict(clap=True, perc=True)),
            ("outro",       12, 0.60, 0.15, 2, dict(clap=False, perc=True)),
        ],
        "slow-burn": [
            ("intro",        8, 0.26, 0.38, 0, _INTRO_FLAGS),
            ("groove-1",    32, 0.38, 0.52, 2, dict(clap=False, perc=True)),
            ("build-1",     32, 0.52, 0.70, 3, dict(clap=True, perc=True)),
            ("build-2",     28, 0.70, 0.86, 3, dict(clap=True, perc=True)),
            ("climax",      40, 0.88, 1.00, 4, dict(clap=True, perc=True)),
            ("outro",       12, 0.60, 0.15, 2, dict(clap=False, perc=True)),
        ],
    },
    "long": {"classic": _LONG},
}
VARIANT_WEIGHTS = {"classic": 1.0, "early-drop": 1.0, "slow-burn": 0.8,
                   "two-peaks": 1.0, "punch": 1.0}

# How the piece opens. Each one has the album's drums or a groove audible from the
# first downbeat. "drone" is the old opening, kept only on request.
INTRO_STYLES = {
    # name: (weight, intro bars, energy start, energy end)
    "cold":    (1.0, 4, 0.48, 0.52),   # the album's drums alone, dry, full range
    "kit":     (0.8, 8, 0.34, 0.46),   # synth kick + hats from bar 1, album joins
    "filter":  (1.0, 8, 0.30, 0.46),   # album loop opening from a 500 Hz lowpass
    "roll":    (0.8, 4, 0.44, 0.52),   # album loop, beat-repeat roll into the drop
    "texture": (0.7, 8, 0.32, 0.42),   # the album's melodic stem with a radio-thin loop
    "drone":   (0.0, 8, 0.03, 0.12),   # the old way: drone alone
}

# How the piece lands.
ENDINGS = {
    "fade":      0.6,    # kit peels away, then a fade
    "button":    1.0,    # full to the end, one final hit on the downbeat
    "echo-out":  1.0,    # the last beat thrown into a tempo-synced echo
    "tape-stop": 0.6,    # the whole mix slows to a halt
    "solo":      0.8,    # the synth drops out; the album's drums play alone to the end
}


def role(name):
    return (name or "").split("-")[0]


def form_variants(form):
    return VARIANTS.get(form or "long", VARIANTS["long"])
# Which form suits a given duration. Chosen in seconds, not bars, because what a
# listener can follow is a function of time, not of bar count.
FORM_THRESHOLDS = ((165.0, "sketch"), (290.0, "single"), (430.0, "extended"))

SECTIONS = _LONG        # back-compat for anything still referring to the default


def budget_bars(n_ideas, exposure=None, mean_layers=None):
    """Bars needed to give `n_ideas` distinct ideas one clear statement each.

    bars = ideas x exposure / layers — with several loops sounding at once, the
    timeline presents more than one idea per bar, so the wall-clock need is divided
    by the average layer count. Clamped at both ends: too short and the form has no
    room, too long and we're back to restating everything three times, which is what
    the fixed nine minutes was doing.
    """
    exposure = config.EXPOSURE_BARS if exposure is None else float(exposure)
    layers = config.MEAN_LAYERS if mean_layers is None else float(mean_layers)
    bars = (max(1, int(n_ideas)) * exposure) / max(0.5, layers)
    seconds = min(config.AUTO_MAX_SECONDS,
                  max(config.AUTO_MIN_SECONDS, bars * config.SEC_PER_BAR))
    bars = int(round(seconds / config.SEC_PER_BAR / 4.0) * 4)   # phrase-aligned
    return max(8, bars)


def bars_for_minutes(minutes):
    """Bars for an explicit duration — nearest whole bar, NOT phrase-aligned.

    Auto lengths get rounded to 4-bar phrases, but an explicit request has to be
    exact: 9:00 at 120 BPM is 270 bars, and 270 is not a multiple of 4, so
    phrase-aligning turned `--length long` into 9:04.
    """
    return max(8, int(round(float(minutes) * 60.0 / config.SEC_PER_BAR)))


def resolve_length(pool=None, mode=None, bars=None, minutes=None, exposure=None):
    """Work out (total_bars, form, n_ideas) from whatever the caller specified.

    Precedence: explicit --bars, then --minutes, then a named form, then auto.
    """
    from . import loops as loopmod
    mode = (mode or config.LENGTH_MODE or "auto").lower()
    ideas = None
    if bars:
        total = int(bars)
    elif minutes:
        total = bars_for_minutes(minutes)
    elif mode in FORMS:
        return bars_for_minutes(FORMS[mode][1]), mode, None
    else:
        ideas = loopmod.count_distinct_ideas(pool or [])
        total = budget_bars(ideas, exposure=exposure)
    return total, choose_form(total * config.SEC_PER_BAR), ideas


def choose_form(seconds):
    """Pick the form whose section count suits this duration."""
    for limit, name in FORM_THRESHOLDS:
        if seconds < limit:
            return name
    return "long"


def form_sections(form, variant=None):
    if variant and variant != "classic":
        v = form_variants(form).get(variant)
        if v:
            return v
    return FORMS.get(form or "long", FORMS["long"])[0]


def _section_bars(total_bars, form=None, variant=None):
    """Scale a form to the target length, keeping the total exact.

    Largest-remainder allocation with a 1-bar floor: a naive round-then-fix pushes
    the whole rounding error into one section, which goes negative as soon as the
    target is shorter than the template.

    Allocation is in whole 4-bar PHRASES when the piece is long enough (the odd bars
    go to the outro): at 73 bars the old per-bar allocation gave sections of 4, 5,
    12, 14, 6, 21 and 10 bars, so most transitions landed off the phrase grid and
    read as stumbles rather than changes.
    """
    sections = form_sections(form, variant)
    tmpl = [s[1] for s in sections]
    tmpl_total = sum(tmpl)
    if total_bars == tmpl_total:
        return list(tmpl)
    n = len(tmpl)
    unit = 4 if total_bars >= 8 * n else (2 if total_bars >= 4 * n else 1)
    units, spare = divmod(total_bars, unit)
    raw = [t * units / tmpl_total for t in tmpl]
    out = [max(1, int(math.floor(r))) for r in raw]
    remaining = units - sum(out)
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] - math.floor(raw[i])))
    i = 0
    while remaining > 0:                       # hand out spare units, biggest fraction first
        out[order[i % len(order)]] += 1
        remaining -= 1
        i += 1
    while remaining < 0:                       # over-allocated: shave the longest
        j = max(range(len(out)), key=lambda k: out[k])
        if out[j] <= 1:
            break
        out[j] -= 1
        remaining += 1
    out = [u * unit for u in out]
    out[-1] += spare
    return out


def _fit_intro(alloc, sections, want):
    """Give the intro exactly the length its style asks for, trading bars with the
    next section (which keeps at least 4)."""
    if not alloc or role(sections[0][0]) != "intro" or len(alloc) < 2 or not want:
        return alloc
    out = list(alloc)
    delta = want - out[0]
    if out[1] - delta < 4:
        delta = out[1] - 4
    out[0] += delta
    out[1] -= delta
    return out if out[0] >= 1 else list(alloc)


def _build_bars(total_bars, form=None, variant=None, intro="drone", ending="fade"):
    sections_t = form_sections(form, variant)
    alloc = _section_bars(total_bars, form, variant)
    style = INTRO_STYLES.get(intro, INTRO_STYLES["drone"])
    alloc = _fit_intro(alloc, sections_t, style[1])
    names = [s[0] for s in sections_t]
    bars, sections = [], []
    i = 0
    for (name, _b, e0, e1, lanes, flags), nb in zip(sections_t, alloc):
        r = role(name)
        if r == "intro" and intro != "drone":
            e0, e1 = style[2], style[3]
        if r == "outro":
            # a button / echo / tape-stop ending lands at full tilt, so the outro
            # holds up rather than draining away
            if ending in ("button", "tape-stop"):
                e0, e1 = max(e0, 0.70), max(e1, 0.62)
            elif ending == "echo-out":
                e0, e1 = max(e0, 0.62), max(e1, 0.45)
        sections.append({"name": name, "start_bar": i, "bars": nb,
                         "energy_start": e0, "energy_end": e1, "lanes": lanes})
        for j in range(nb):
            frac = j / max(1, nb - 1)
            e = e0 + (e1 - e0) * frac
            f = dict(flags)
            if r == "intro":
                f.update(_intro_flags(intro, j, nb))
            if r == "breakdown" and j >= nb - 4:
                f["kick"] = True                 # kick creeps back before the drop
            if name == "pulse" and j < 4:
                f["sub"] = False
            if name == "groove-1" and "pulse" not in names and j < 2:
                f["kick"] = True          # no pulse section: the kick lands here
            if r == "outro":
                f.update(_outro_flags(ending, frac))
            bars.append(BarSpec(index=i, section=name, energy=round(e, 4), **f))
            i += 1
    return bars, sections


def _intro_flags(style, j, nb):
    """Which synth voices play in intro bar j (of nb) for this intro style."""
    off = dict(kick=False, hats=False, sub=False, clap=False, perc=False)
    half = j >= nb // 2
    if style == "kit":
        return dict(off, kick=True, hats=True, sub=half)
    if style == "filter":
        return dict(off, kick=True, sub=half)
    if style == "roll":
        return dict(off, kick=half, hats=half)
    if style == "texture":
        return dict(off, hats=half)
    return off                                    # cold / drone: nothing synthesized


def _outro_flags(ending, frac):
    if ending in ("button", "tape-stop"):
        return {}                                 # everything plays to the end
    if ending == "echo-out":
        return {"clap": False} if frac > 0.5 else {}
    if ending == "solo":
        # the synth thins out, then leaves the album's drums alone for the coda
        return (dict(kick=False, hats=False, sub=False, clap=False, perc=False)
                if frac > 0.6 else {"clap": False})
    out = {}
    if frac > 0.55:
        out.update(kick=False, hats=False)        # peel the drums off at the end
    if frac > 0.8:
        out["sub"] = False
    return out


# roles that a riser/impact lifts into, with the riser length in bars
_LIFTS = {"drop": 4, "climax": 4, "groove": 2, "build": 2}


def _fx_events(sections, bars):
    """Risers into the big sections, impacts on their downbeats."""
    fx = []
    for k, s in enumerate(sections):
        r, start = role(s["name"]), s["start_bar"]
        if k == 0 or r not in _LIFTS:
            continue
        prev = role(sections[k - 1]["name"])
        if r in ("groove", "build") and prev not in ("breakdown", "intro"):
            continue                       # only lift out of a breakdown or the intro
        rb = _LIFTS[r]
        if start - rb >= 0:
            fx.append({"kind": "riser", "bar": start - rb, "bars": rb,
                       "gain": 0.9 if r in ("drop", "climax") else 0.7})
        fx.append({"kind": "impact", "bar": start,
                   "gain": 0.9 if r in ("drop", "climax") else 0.6})
    for s in sections:
        if role(s["name"]) == "outro":
            fx.append({"kind": "impact", "bar": s["start_bar"], "gain": 0.6})
    return sorted(fx, key=lambda e: e["bar"])


def _weighted(rng, table):
    """Pick a key from {name: weight} (or {name: (weight, ...)})."""
    names = sorted(table)
    w = np.array([float(table[n][0] if isinstance(table[n], tuple) else table[n])
                  for n in names])
    if w.sum() <= 0:
        return names[0]
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def roll_shape(seed, form, intro=None, ending=None, variant=None):
    """This run's variant, intro style and ending, from their own seeded stream.

    A separate stream so these choices don't shift every loop pick (and so forcing
    one of them, e.g. --intro cold, leaves the rest of a seed's piece intact).
    """
    rng = np.random.default_rng([int(seed), 101])
    vs = form_variants(form)
    v = variant or config.FORCE_VARIANT
    if v not in vs:
        v = _weighted(rng, {k: VARIANT_WEIGHTS.get(k, 1.0) for k in vs})
    else:
        _weighted(rng, {k: 1.0 for k in vs})      # keep the stream aligned
    i = intro or config.FORCE_INTRO
    rolled_i = _weighted(rng, INTRO_STYLES)
    i = i if i in INTRO_STYLES else rolled_i
    e = ending or config.FORCE_ENDING
    rolled_e = _weighted(rng, ENDINGS)
    e = e if e in ENDINGS else rolled_e
    return v, i, e


# ---------------------------------------------------------------- loop selection

def _lane_active_bar(section, lane):
    """Lanes fade in across a section, so density grows inside it too."""
    if section["lanes"] <= 0:
        return None
    if lane >= section["lanes"]:
        return None
    # 0.75 compresses the fade-in so the last section reaches full density well
    # before it ends, instead of only in its final few bars.
    frac = 0.75 * lane / (section["lanes"] + 0.6)
    return section["start_bar"] + int(round(section["bars"] * frac))


def _targets(energy):
    """What kind of loop suits this energy level."""
    return {
        "density": 1.0 + 7.0 * energy,        # onsets/sec
        "centroid": 900.0 + 5200.0 * energy,  # Hz
        "bars": 1.0 if energy < 0.5 else 2.0,
    }


def loop_lpf_hz(energy):
    """Loop lowpass for an energy level: ~4 kHz at rest, fully open by 0.7.

    It used to start at 1.5 kHz and open only at the very top of the curve, so for
    the first half of every piece the album's drums came through a resonant lowpass
    at 2-5 kHz — measured, the loop bus's centroid sat at 290-370 Hz in the opening
    sections of a Fela render. That is most of "the drums sound muddy". Dark,
    filtered drums are now a deliberate moment (the filter intro, the sweep delight),
    not the default state.
    """
    lo, hi = config.LOOP_LPF_MIN_HZ, config.LOOP_LPF_MAX_HZ
    t = min(1.0, max(0.0, energy) / config.LOOP_LPF_OPEN_ENERGY)
    return round(lo * ((hi / lo) ** t), 1)


def loop_reverb_wet(energy):
    """A little room when sparse, dry when busy — never a wash."""
    return round(0.03 + (config.LOOP_REVERB_MAX - 0.03) * (1.0 - energy) ** 2, 3)


LEAD_LANE = 80             # the featured loop (intro / coda) has a lane of its own


def _pick_lead(loops, rng, avoid=()):
    """The loop to feature on its own: the album's drums at their most themselves.

    Favours loops that loop well, are a bar or two long, are busy enough to carry a
    groove alone, are bright (cymbals and snares are what make a kit recognisable),
    and came from a passage where the drums were prominent in the original mix.
    """
    pool = [l for l in loops if l["id"] not in avoid and l.get("out_bars", 1) >= 1.0]
    pool = pool or [l for l in loops if l["id"] not in avoid] or list(loops)
    if not pool:
        return None

    def score(l):
        dens = min(8.0, l.get("onset_density") or 0.0) / 8.0
        bright = math.log(max(400.0, l.get("centroid_hz") or 400.0) / 1500.0)
        raw = l.get("dbfs_raw")
        prom = 0.0 if raw is None else min(1.0, max(0.0, (raw + 40.0) / 25.0))
        return (1.2 * l.get("loopability", 0.5) + 0.6 * dens + 0.25 * bright
                + 0.3 * prom + float(rng.normal(0, 0.1)))
    ranked = sorted(pool, key=lambda l: -score(l))
    return ranked[int(rng.integers(0, min(6, len(ranked))))]


def _lead_event(loop, bar, end_bar, energy, rng, **kw):
    lb = max(0.25, loop["out_bars"])
    span = max(lb, math.floor((end_bar - bar) / lb) * lb)
    ev = dict(bar=bar, bars=span, lane=LEAD_LANE, loop_id=loop["id"],
              track_no=loop["track_no"], track_name=loop["track_name"],
              wav=loop["wav"], gain_db=0.0, lpf_hz=config.LOOP_LPF_MAX_HZ,
              pan=0.0, reverb_wet=0.0, reverse=False, fade_beats=0.1,
              energy=round(energy, 3), texture=loop.get("texture", ""), role="lead")
    ev.update(kw)
    return LoopEvent(**ev)


# ---------------------------------------------------------------- fills

FILL_KINDS = {       # name: weight at a section change
    "roll": 1.0,           # last beat(s) of the loop bus beat-repeated
    "snare-roll": 0.8,     # synth backbeat voice rolling in 16ths
    "reverse": 0.5,        # last beat of the loop bus played backwards
    "gate": 0.5,           # last half-bar chopped in 16ths
    "kick-drop": 0.6,      # synth kick drops out for the last beat or two
}


def _plan_fills(sections, bars, rng, kit):
    """Mark phrase ends. Dance music tells you where you are by what happens on the
    last beat of every 8 bars; the old renders had nothing there at all, so a new
    section simply arrived."""
    fills = []
    has_backbeat = bool(kit and kit.get("backbeat") != "none")
    has_kick = bool(kit and kit.get("groove") != "none")
    table = {k: w for k, w in FILL_KINDS.items()
             if (k != "snare-roll" or has_backbeat) and (k != "kick-drop" or has_kick)}
    for k, s in enumerate(sections):
        r = role(s["name"])
        start, end = s["start_bar"], s["start_bar"] + s["bars"]
        nxt = role(sections[k + 1]["name"]) if k + 1 < len(sections) else None
        # into a section change: almost always
        if nxt and nxt not in ("outro", "breakdown") and r not in ("intro", "breakdown") \
                and end - 1 >= 0 and rng.random() < 0.85:
            kind = _weighted(rng, table)
            beats = 2.0 if kind in ("roll", "snare-roll", "gate") and rng.random() < 0.5 \
                else 1.0
            if kind == "snare-roll":
                beats = 4.0 if nxt in ("climax", "drop") else 2.0
            fills.append({"bar": end - 1, "beat": 4.0 - beats, "beats": beats,
                          "kind": kind})
        # inside a section: smaller marks at 8-bar phrase ends
        if r in ("intro", "breakdown", "outro"):
            continue
        for b in range(start + 7, end - 1, 8):
            e = bars[b].energy
            if rng.random() < 0.15 + 0.35 * e:
                kind = _weighted(rng, {k: w for k, w in table.items()
                                       if k != "snare-roll"})
                fills.append({"bar": b, "beat": 3.0, "beats": 1.0, "kind": kind})
    return sorted(fills, key=lambda f: (f["bar"], f["beat"]))


def _score_loop(loop, tgt, usage, last_track, rng, mean_usage=0.0):
    d = abs(loop["onset_density"] - tgt["density"]) / 8.0
    c = abs(math.log((loop["centroid_hz"] or 200.0) + 1e-6) - math.log(tgt["centroid"]))
    b = abs(loop["out_bars"] - tgt["bars"]) * 0.25
    s = 1.6 * loop["loopability"] - 1.0 * d - 0.6 * c - b
    # Spread the album: score against how used this song is RELATIVE TO THE MEAN, so
    # under-used songs get a bonus and over-used ones a penalty. Dividing by the
    # track count (the first attempt) made this vanish on long albums — a 22-track
    # album got a 0.016 nudge and four songs never played at all.
    s -= 0.22 * (usage.get(loop["track_no"], 0) - mean_usage)
    if loop["track_no"] == last_track:
        s -= 0.8                                                     # don't repeat a song back-to-back
    return s + float(rng.normal(0, 0.12))


TEXTURE_LANE = 90          # its own lane: one texture at a time, never two


def transpose_to(loop_key, piece_key):
    """Smallest semitone move from a loop's key to the piece's key, in [-6, +6]."""
    from .analyze import NOTE_SEMITONE
    if not loop_key or not piece_key:
        return None
    a = NOTE_SEMITONE.get(loop_key)
    b = NOTE_SEMITONE.get(piece_key)
    if a is None or b is None:
        return None
    d = (b - a) % 12
    return float(d - 12 if d > 6 else d)


def texture_is_safe(loop, piece_key, piece_scale):
    """Can this texture loop be made consonant with the piece? -> (ok, semitones).

    Guarantee 1: transpose the loop's root onto the piece's root, so it agrees with
    the drone by construction. Reject shifts beyond TEXTURE_MAX_SHIFT — past that the
    pitch shifter is doing more damage than the loop is worth.

    Guarantee 2: if the loop's key is clearly stated, its MODE must match the piece's
    too. Rooting a major loop on a minor piece still puts a major third against a
    minor one. A loop with a weak key reading has no functional third to clash, so it
    passes as pure texture.
    """
    st = transpose_to(loop.get("loop_key"), piece_key)
    if st is None:
        return False, 0.0
    if abs(st) > config.TEXTURE_MAX_SHIFT:
        return False, st
    strength = loop.get("loop_key_strength") or 0.0
    if strength >= config.TEXTURE_MODE_STRENGTH:
        lscale = (loop.get("loop_scale") or "").lower()
        pscale = (piece_scale or "minor").lower()
        if lscale and lscale[:3] != pscale[:3]:
            return False, st
    return True, st


def _schedule_texture(plan, pool, events, rng, piece_key, piece_scale,
                      enforce_rule=True):
    """Lay in the texture layer: sparse, long, one at a time.

    Texture events join the same overlap bookkeeping as drum loops, so the
    no-two-loops-from-the-same-song rule covers them too.

    Breakdowns always try to carry one, a few dB forward: with the synth drums out,
    that is where the album's own horns and keys can be heard as themselves.
    """
    if not pool or not config.TEXTURE_ENABLED:
        return []
    safe = []
    for l in pool:
        ok, st = texture_is_safe(l, piece_key, piece_scale)
        if ok:
            safe.append((l, st))
    if not safe:
        return []

    out, last_track = [], None
    for section in plan.sections:
        r = role(section["name"])
        if r == "intro" and plan.intro != "texture":
            continue
        feature = r in ("breakdown", "intro")
        bar, end = section["start_bar"], section["start_bar"] + section["bars"]
        while bar < end:
            e = plan.bars[min(bar, len(plan.bars) - 1)].energy
            if not feature and rng.random() < 0.45:     # deliberately sparse
                bar += 4
                continue
            want = min(int(rng.choice([4, 8, 8, 16])), end - bar)
            if feature:
                want = end - bar                # hold the whole feature section
            if want < 2:
                break
            if enforce_rule:
                blocked = _overlapping_tracks(events + out, bar, bar + want,
                                              TEXTURE_LANE)
                blocked_ids = set()
            else:
                blocked = set()
                blocked_ids = _overlapping_loop_ids(events + out, bar, bar + want,
                                                    TEXTURE_LANE)
            cands = [(l, st) for l, st in safe
                     if l["track_no"] not in blocked and l["id"] not in blocked_ids
                     and l["track_no"] != last_track]
            if not cands:
                bar += want
                continue
            # prefer loopable, long, and least-transposed material
            cands.sort(key=lambda ls: -(1.4 * ls[0]["loopability"]
                                        - 0.10 * abs(ls[1])
                                        + 0.15 * ls[0]["out_bars"]
                                        + float(rng.normal(0, 0.12))))
            loop, st = cands[int(rng.integers(0, min(6, len(cands))))]
            lb = max(1.0, loop["out_bars"])
            span = max(lb, math.floor(want / lb) * lb)
            if bar + span > end:
                span = math.floor((end - bar) / lb) * lb
                if span < lb:
                    break
            clash = (loop["track_no"] in _overlapping_tracks(
                         events + out, bar, bar + span, TEXTURE_LANE)
                     if enforce_rule else
                     loop["id"] in _overlapping_loop_ids(
                         events + out, bar, bar + span, TEXTURE_LANE))
            if clash:
                bar += int(math.ceil(span))
                continue
            # dub throw: long, tempo-synced, ringing on for several bars
            d_beats, d_reps = 0.0, 0
            if rng.random() < config.TEXTURE_DELAY_PROB:
                d_beats = float(rng.choice(config.TEXTURE_DELAY_BEATS))
                tail_bars = int(rng.integers(config.TEXTURE_DELAY_BARS[0],
                                             config.TEXTURE_DELAY_BARS[1] + 1))
                d_reps = int(max(3, min(24, round(tail_bars * BEATS_PER_BAR
                                                  / d_beats))))
            lo = config.TEXTURE_LPF_MIN_HZ
            out.append(LoopEvent(
                bar=bar, bars=span, lane=TEXTURE_LANE, loop_id=loop["id"],
                delay_beats=d_beats, delay_repeats=d_reps,
                track_no=loop["track_no"], track_name=loop["track_name"],
                wav=loop["wav"], kind="texture", semitones=round(st, 2),
                gain_db=round(-3.0 + (config.TEXTURE_FEATURE_DB if feature else 0.0)
                              + float(rng.normal(0, 0.8)), 2),
                lpf_hz=round(min(config.TEXTURE_TOP_HZ,
                                 lo * ((config.TEXTURE_TOP_HZ / lo) ** e)), 1),
                pan=round(float(np.clip(rng.normal(0, 0.35), -0.65, 0.65)), 3),
                reverb_wet=round(0.35 + 0.35 * (1.0 - e), 3),
                reverse=bool(rng.random() < 0.25),
                fade_beats=2.0, energy=round(e, 3),
                texture=loop.get("texture", "pad")))
            last_track = loop["track_no"]
            bar += int(math.ceil(span))
    return out


def _overlapping_tracks(events, bar, end_bar, lane):
    return {e.track_no for e in events
            if e.lane != lane and e.bar < end_bar and bar < e.end_bar}


def _overlapping_loop_ids(events, bar, end_bar, lane):
    """Loops already sounding across this range, on any lane including this one.

    Used when the same-song rule is relaxed: two different loops from one song is
    fine musically, but the SAME loop against itself is just a phase-shifted copy of
    itself, which combs rather than layers.
    """
    return {e.loop_id for e in events if e.bar < end_bar and bar < e.end_bar}


def _pick_loop(loops, tgt, blocked_tracks, usage, last_track, rng, last_loop_id=None,
               blocked_ids=()):
    pool = [l for l in loops if l["track_no"] not in blocked_tracks
            and l["id"] != last_loop_id and l["id"] not in blocked_ids]
    if not pool:
        return None
    mean_usage = sum(usage.values()) / max(1, len(usage))
    scored = sorted(pool, key=lambda l: -_score_loop(l, tgt, usage, last_track, rng,
                                                     mean_usage))
    # sample from the top of the ranking so runs don't come out identical
    k = min(len(scored), 8)
    return scored[int(rng.integers(0, k))]


def build_plan(loops, key=None, key_scale=None, total_bars=None, seed=None,
               chords=None, form=None, ideas=None, texture_pool=None,
               variant=None, intro=None, ending=None):
    """Compose the full arrangement from a pool of retimed loops."""
    from . import fx, techno
    # resolved here, not as a default argument: the tempo (and so the bar count for
    # nine minutes) can be set at runtime by --bpm
    total_bars = config.TOTAL_BARS if total_bars is None else int(total_bars)
    form = form or choose_form(total_bars * config.SEC_PER_BAR)
    seed = int(seed if seed is not None else np.random.default_rng().integers(1, 10 ** 9))
    rng = np.random.default_rng(seed)

    variant, intro, ending = roll_shape(seed, form, intro=intro, ending=ending,
                                        variant=variant)
    if not loops and intro in ("cold", "roll", "filter", "texture"):
        intro = "kit"                       # nothing to feature: open on the kit
    if not texture_pool and intro == "texture":
        intro = "filter"
    if not loops and ending == "solo":
        ending = "button"
    from . import loops as loopmod
    kit = techno.kit_design(np.random.default_rng([seed, 202]),
                            album_low_share=loopmod.pool_low_share(loops) if loops else None)

    bars, sections = _build_bars(total_bars, form, variant, intro, ending)
    plan = Plan(total_bars=total_bars, bars=bars, sections=sections,
                fx_events=_fx_events(sections, bars), key=key, key_scale=key_scale,
                seed=seed, chords=config.CHORDS if chords is None else bool(chords),
                delights=fx.roll_delights(rng, sections), form=form, ideas=ideas,
                variant=variant, intro=intro, ending=ending, kit=kit)
    plan.bass = techno.bass_design(rng, key_scale, chords=plan.chords)
    plan.fills = _plan_fills(sections, bars, np.random.default_rng([seed, 303]), kit)
    if not loops:
        return plan

    n_songs = len({l["track_no"] for l in loops})
    enforce_rule = n_songs >= config.MIN_SONGS_FOR_RULE
    plan.same_song_rule = enforce_rule
    usage = {l["track_no"]: 0 for l in loops}
    events = []

    # --- the featured loop: the album's own drums, alone or nearly so, opening the
    # piece (and, for a solo ending, closing it). It keeps playing a few bars past the
    # intro, so the kit lands UNDER the album rather than replacing it.
    lrng = np.random.default_rng([seed, 404])
    intro_s = sections[0] if role(sections[0]["name"]) == "intro" else None
    if intro_s and intro in ("cold", "filter", "roll", "texture", "kit"):
        lead = _pick_lead(loops, lrng)
        if lead:
            i_end = intro_s["start_bar"] + intro_s["bars"]
            start = intro_s["start_bar"] + (intro_s["bars"] // 2 if intro == "kit" else 0)
            nxt = sections[1] if len(sections) > 1 else None
            carry = min(4, nxt["bars"] // 2) if nxt else 0
            kw = {}
            if intro == "filter":
                kw = dict(sweep_from_hz=500.0)
            elif intro == "texture":
                kw = dict(band="radio", gain_db=-2.0)
            e0 = bars[min(start, total_bars - 1)].energy
            events.append(_lead_event(lead, start, i_end + carry, e0, lrng, **kw))
            usage[lead["track_no"]] += 1
            plan.lead = {"loop_id": lead["id"], "track_no": lead["track_no"],
                         "track_name": lead["track_name"]}
            if intro == "roll" and i_end >= 1:
                # the intro's last two beats beat-repeat into the drop
                plan.fills = [f for f in plan.fills if f["bar"] != i_end - 1]
                plan.fills.append({"bar": i_end - 1, "beat": 2.0, "beats": 2.0,
                                   "kind": "roll"})
                plan.fills.sort(key=lambda f: (f["bar"], f["beat"]))
    coda_start = None
    if ending == "solo":
        out_s = sections[-1]
        coda_start = next((b.index for b in bars
                           if b.section == out_s["name"] and not b.kick), None)
        if coda_start is not None and coda_start < total_bars:
            lead = _pick_lead(loops, lrng)
            if lead:
                events.append(_lead_event(lead, coda_start, total_bars,
                                          bars[coda_start].energy, lrng))
                usage[lead["track_no"]] += 1

    for section in sections:
        for lane in range(config.MAX_LAYERS):
            start = _lane_active_bar(section, lane)
            if start is None:
                continue
            sec_end = section["start_bar"] + section["bars"]
            if coda_start is not None and section is sections[-1]:
                sec_end = min(sec_end, coda_start)   # the coda belongs to the lead
            bar = start
            last_track, last_loop_id = None, None
            while bar < sec_end:
                e = bars[min(bar, len(bars) - 1)].energy
                # rests: common when sparse, rare at full tilt
                if rng.random() < (0.32 - 0.26 * e) and bar > start:
                    bar += int(rng.integers(1, 3)) * 2
                    last_track = None
                    continue
                tgt = _targets(e)
                span_choices = [2, 4, 4, 8] if e > 0.45 else [4, 8, 8, 16]
                want = min(int(rng.choice(span_choices)), sec_end - bar)
                if want < 1:
                    break

                # Pick a loop, then quantize the span to a whole number of its
                # repeats -- which can make the event LONGER than the range we
                # checked for same-song clashes. So re-check against the final
                # range and re-pick if the growth introduced a clash; otherwise the
                # no-same-song rule could be violated by the tail of a grown event.
                loop, span = None, 0.0
                check_span = want
                for _attempt in range(4):
                    if enforce_rule:
                        blocked = _overlapping_tracks(events, bar, bar + check_span, lane)
                        blocked_ids = ()
                    else:
                        blocked = set()
                        blocked_ids = _overlapping_loop_ids(events, bar,
                                                            bar + check_span, lane)
                    cand = _pick_loop(loops, tgt, blocked, usage, last_track, rng,
                                      last_loop_id, blocked_ids=blocked_ids)
                    if cand is None:                  # every other song is sounding
                        break
                    lb = max(0.25, cand["out_bars"])
                    span = max(lb, math.floor(want / lb) * lb)
                    if bar + span > sec_end:
                        span = math.floor((sec_end - bar) / lb) * lb
                    if span < lb:
                        cand = None
                        break
                    if enforce_rule:
                        clash = _overlapping_tracks(events, bar, bar + span, lane)
                        ok_now = cand["track_no"] not in clash
                    else:
                        ok_now = cand["id"] not in _overlapping_loop_ids(
                            events, bar, bar + span, lane)
                    if ok_now:
                        loop = cand
                        break
                    check_span = max(check_span, span)   # widen and try again
                if loop is None:
                    bar += max(1, int(math.ceil(want)))
                    continue
                deep = lane * 2.2
                ev = LoopEvent(
                    bar=bar, bars=span, lane=lane, loop_id=loop["id"],
                    track_no=loop["track_no"], track_name=loop["track_name"],
                    wav=loop["wav"],
                    # energy is NOT baked in here — the renderer applies one smooth
                    # macro envelope from the same curve, so events can't stack up
                    # into a double-counted, lumpy build.
                    gain_db=round(-4.0 - deep + float(rng.normal(0, 0.8)), 2),
                    lpf_hz=loop_lpf_hz(e),
                    pan=round(float(np.clip((0.0 if lane == 0 else
                                             (-1) ** lane * (0.18 + 0.12 * lane))
                                            + rng.normal(0, 0.05), -0.6, 0.6)), 3),
                    # was 0.06 + 0.44*(1-e), i.e. 37% wet at mid energy — smeared
                    # through the whole first half of every piece
                    reverb_wet=loop_reverb_wet(e),
                    reverse=bool(e < 0.35 and rng.random() < 0.22),
                    # 1-2 beats was a half to a full SECOND of fade on every
                    # event — each loop was ramped in rather than struck
                    fade_beats=0.25 if e > 0.4 else 0.5,
                    energy=round(e, 3), texture=loop["texture"])
                events.append(ev)
                usage[loop["track_no"]] += 1
                last_track, last_loop_id = loop["track_no"], loop["id"]
                bar += int(math.ceil(span))
    events += _schedule_texture(plan, texture_pool or [], events, rng,
                                key, key_scale, enforce_rule=enforce_rule)
    plan.loop_events = sorted(events, key=lambda x: (x.bar, x.lane))
    return plan


# ---------------------------------------------------------------- checks / report

def check_self_overlaps(plan):
    """Pairs where the SAME loop overlaps itself — never allowed, rule or no rule."""
    bad = []
    evs = plan.loop_events
    for i, a in enumerate(evs):
        for b in evs[i + 1:]:
            if b.bar >= a.end_bar:
                continue
            if a.loop_id == b.loop_id and a.bar < b.end_bar and b.bar < a.end_bar:
                bad.append((a.loop_id, a.bar, b.bar))
    return bad


def check_overlaps(plan):
    """Simultaneous loops from the same song — empty when the rule is relaxed."""
    if not getattr(plan, "same_song_rule", True):
        return []
    bad = []
    evs = plan.loop_events
    for i, a in enumerate(evs):
        for b in evs[i + 1:]:
            if b.bar >= a.end_bar:
                continue
            if a.group and a.group == b.group:
                continue          # one segment's own stems: that IS the song
            if a.bar < b.end_bar and b.bar < a.end_bar and a.track_no == b.track_no:
                bad.append((a.loop_id, b.loop_id, a.bar, b.bar))
    return bad


def concurrency_profile(plan):
    """Loops sounding per bar — the numeric version of the build."""
    prof = [0] * plan.total_bars
    for e in plan.loop_events:
        for b in range(e.bar, min(plan.total_bars, int(math.ceil(e.end_bar)))):
            prof[b] += 1
    return prof


def report(plan, meta=None):
    lines = []
    a = meta.get("artist") if meta else None
    al = meta.get("album") if meta else None
    if a:
        lines.append(f"distillery — {a} — {al}")
    mins = plan.total_bars * config.SEC_PER_BAR / 60
    lines.append(f"{plan.total_bars} bars @ {config.TARGET_BPM:g} BPM = "
                 f"{int(mins)}:{round((mins % 1) * 60):02d} "
                 f"({plan.total_bars * config.SEC_PER_BAR:.1f}s)   "
                 f"form '{plan.form}' ({len(plan.sections)} sections)"
                 + (f"   {plan.ideas} distinct ideas" if plan.ideas else "") + "   "
                 + ("" if getattr(plan, "style", "techno") == "source" else
                    f"key {plan.key} {plan.key_scale}   "
                    f"{'chords' if plan.chords else 'drone (no chords)'}   ")
                 + f"seed {plan.seed}")
    if plan.bass:
        b = plan.bass
        lines.append(f"bass: {b['pattern']} pattern, degrees {b['degrees']}, "
                     f"drive {b['drive']:g}, lpf {b['lpf_hz']:g} Hz"
                     + (f", glide {b['glide_ms']:g}ms" if b['glide_ms'] else "")
                     + (", octave up" if b['octave'] == 0 else ""))
    if getattr(plan, "style", "techno") == "source":
        lines.append(f"style: source (the album itself, no synthesized bed)   "
                     f"intro {plan.intro}   ending {plan.ending}")
        lines.append("running order:")
        for s in plan.sections:
            masks = " ".join(p["mask"] for p in s.get("phrases", []))
            lines.append(f"  {s['name']:<8} bars {s['start_bar']:>3}-"
                         f"{s['start_bar'] + s['bars'] - 1:<4} e {s['energy_start']:.2f}  "
                         f"{s['track_name'][:30]:<30}  {s['script']:<11} [{masks}]")
    lines.append(f"shape: {plan.form}/{plan.variant}   intro {plan.intro}"
                 + (f" (featuring {plan.lead['track_name'][:30]})" if plan.lead else "")
                 + f"   ending {plan.ending}")
    if plan.kit:
        k = plan.kit
        lines.append(f"kit: {k['groove']} groove, {k['hats']} hats, "
                     f"{k['backbeat']} backbeat, swing {k['swing']:g}, "
                     f"kick {k['kick']['f_start']:g}->{k['kick']['f_end']:g} Hz "
                     f"decay {k['kick']['amp_tau'] * 1000:.0f} ms, "
                     f"bed {k['bed_db']:+g} dB")
    if plan.fills:
        from collections import Counter
        c = Counter(f["kind"] for f in plan.fills)
        lines.append(f"fills: {len(plan.fills)} ("
                     + ", ".join(f"{n} {k}" for k, n in sorted(c.items())) + ")")
    if plan.delights:
        lines.append("delights: " + ", ".join(
            f"{d['name']}@{d['bar']}" for d in plan.delights))
    prof = concurrency_profile(plan)
    lines.append("")
    lines.append(f"{'section':<13}{'bars':>10}  {'energy':<12}{'layers':<8}loops")
    for s in plan.sections:
        s0, s1 = s["start_bar"], s["start_bar"] + s["bars"]
        evs = [e for e in plan.loop_events if s0 <= e.bar < s1]
        peak = max(prof[s0:s1]) if s1 <= len(prof) else 0
        lines.append(f"{s['name']:<13}{f'{s0}-{s1 - 1}':>10}  "
                     f"{s['energy_start']:.2f}->{s['energy_end']:.2f}  "
                     f"{f'{peak} max':<8}{len(evs)}")
    lines.append("")
    tracks = {}
    for e in plan.loop_events:
        tracks.setdefault(e.track_no, []).append(e)
    lines.append("songs used:")
    for tn in sorted(tracks):
        evs = tracks[tn]
        bars = sum(e.bars for e in evs)
        lines.append(f"  {tn:02d} {evs[0].track_name[:44]:<44} "
                     f"{len(evs):>3} events  {bars:>5.1f} bars")
    lines.append("")
    lines.append("same-song rule: " + ("enforced" if plan.same_song_rule else
                 f"RELAXED (album has under {config.MIN_SONGS_FOR_RULE} songs; "
                 "a loop still never overlaps itself)"))
    lines.append(f"loop events: {len(plan.loop_events)}   "
                 f"max concurrent: {max(prof) if prof else 0}   "
                 f"same-song overlaps: {len(check_overlaps(plan))}")
    lines.append("")
    lines.append("timeline (bar: layers)")
    row = ""
    for b in range(0, plan.total_bars, 2):
        row += str(min(9, prof[b]))
        if len(row) >= 60:
            lines.append(f"  {row}")
            row = ""
    if row:
        lines.append(f"  {row}")
    return "\n".join(lines)


def plan_to_json(plan):
    d = {"total_bars": plan.total_bars, "seed": plan.seed, "key": plan.key,
         "key_scale": plan.key_scale, "bpm": config.TARGET_BPM,
         "chords": plan.chords, "delights": plan.delights,
         "same_song_rule": plan.same_song_rule,
         "form": plan.form, "ideas": plan.ideas, "bass": plan.bass,
         "variant": plan.variant, "intro": plan.intro, "ending": plan.ending,
         "kit": plan.kit, "fills": plan.fills, "lead": plan.lead,
         "style": getattr(plan, "style", "techno"),
         "features": getattr(plan, "features", None),
         "sections": plan.sections, "fx_events": plan.fx_events,
         "bars": [asdict(b) for b in plan.bars],
         "loop_events": [asdict(e) for e in plan.loop_events]}
    return json.dumps(d, indent=2)
