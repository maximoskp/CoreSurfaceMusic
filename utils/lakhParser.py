import re
from bisect import bisect_right
import mir_eval.chord
import symusic
from collections import defaultdict, Counter
import math
from utils.tokenizer import REMIPlusTokenizer
from utils.tokenizer import ROOTS, QUALITIES

def normalize_chord(raw_chord: str, use_chord_symbols: bool = True) -> str | list[str]:
    """Normalize a chord as a symbol or as root and pitch-class tokens."""
    no_chord = "Chord_N" if use_chord_symbols else ["Chord"]
    if not raw_chord or raw_chord.strip() in {"N", "None", "X"}:
        return no_chord
    
    # Slash basses and parenthetical extensions are not separate tokenizer qualities.
    base = raw_chord.split("/")[0].split("(")[0].strip()
    match = re.match(r"^([A-G][#b]?)(?::?(.*))?$", base)
    if not match:
        return no_chord
    root = match.group(1)
    if root not in ROOTS:
        return no_chord

    quality = (match.group(2) or "").lower().replace(" ", "")
    aliases = {
        "": "maj", "major": "maj", "m": "min", "minor": "min",
        "6": "maj6", "major6": "maj6", "m6": "min6", "minor6": "min6",
        "dom7": "7", "dominant7": "7", "major7": "maj7", "m7": "min7", "minor7": "min7",
        "mmaj7": "minmaj7", "mm7": "minmaj7", "minmajor7": "minmaj7",
        "diminished": "dim", "diminished7": "dim7", "o7": "dim7",
        "half-diminished": "hdim7", "half-diminished7": "hdim7", "m7b5": "hdim7", "min7b5": "hdim7",
        "augmented": "aug", "+": "aug", "+7": "aug7", "7#5": "aug7",
        "sus": "sus4", "7sus": "sus4", "7sus4": "sus4", "7sus2": "sus2",
        "major9": "maj9", "m9": "min9", "minor9": "min9", "dom9": "9", "dominant9": "9",
        "m11": "min11", "minor11": "min11", "dom11": "11", "dominant11": "11",
        "major13": "maj13", "m13": "min13", "minor13": "min13", "dom13": "13", "dominant13": "13",
    }
    clean_q = aliases.get(quality, quality)
    # if clean_q not in QUALITIES:
    #     return "Chord_N"

    if use_chord_symbols:
        return f"Chord_{root}:{clean_q}"

    if clean_q == "aug7":
        root_pc, augmented_bitmap, _ = mir_eval.chord.encode(
            f"{root}:aug(b7)", reduce_extended_chords=True
        )
        semitone_bitmap = augmented_bitmap
    else:
        root_pc, semitone_bitmap, _ = mir_eval.chord.encode(
            f"{root}:{clean_q}", reduce_extended_chords=True
        )
    chord_pcs = sorted(
        (root_pc + interval) % 12
        for interval, included in enumerate(semitone_bitmap)
        if included
    )
    return ["Chord", f"Root_{root_pc}", *(f"Chord_PC_{pc}" for pc in chord_pcs)]
# end normalize_chord

# 3. Convert Seconds -> MIDI Ticks using symusic's Tempo Map
def seconds_to_ticks(score: symusic.Score, timestamps_sec: list[float]) -> list[int]:
    """Converts wall-clock seconds to exact MIDI ticks accounting for all tempo changes."""
    tpq = score.ticks_per_quarter
    tempos = sorted(score.tempos, key=lambda t: t.time)

    # Build cumulative (sec_start, tick_start, us_per_quarter) segments
    segments = []
    cur_sec = 0.0
    cur_tick = 0
    cur_mspq = 500_000.0  # Default MIDI tempo = 120 BPM (500,000 us/quarter)

    if not tempos or tempos[0].time > 0:
        segments.append((0.0, 0, cur_mspq))

    for t in tempos:
        if t.time > cur_tick:
            dt_ticks = t.time - cur_tick
            cur_sec += (dt_ticks / tpq) * (cur_mspq / 1_000_000.0)
            cur_tick = t.time
        cur_mspq = float(t.mspq)
        segments.append((cur_sec, cur_tick, cur_mspq))

    seg_secs = [s[0] for s in segments]
    ticks_out = []
    for sec in timestamps_sec:
        sec = max(0.0, float(sec))
        idx = max(0, bisect_right(seg_secs, sec) - 1)
        s_sec, s_tick, mspq = segments[idx]
        elapsed_sec = sec - s_sec
        tick = s_tick + round((elapsed_sec * 1_000_000.0 / mspq) * tpq)
        ticks_out.append(int(tick))

    return ticks_out
# end seconds_to_ticks

# 4. Map Ticks -> (Bar Index, Beat Position) Grid
def map_ticks_to_bar_positions(
    score: symusic.Score, ticks: list[int], beat_res: int = 8
) -> list[tuple[int, int]]:
    """Maps MIDI ticks to (bar_idx, quantized_position_in_bar)."""
    tpq = score.ticks_per_quarter
    max_tick = max([score.end()] + ticks) + tpq * 8
    time_sigs = sorted(score.time_signatures, key=lambda ts: ts.time)

    # Build list of (bar_start_tick, bar_end_tick, ticks_per_beat)
    bars = []
    cur_tick = 0
    ts_idx = 0
    num, den = (4, 4)

    while cur_tick <= max_tick:
        while ts_idx < len(time_sigs) and time_sigs[ts_idx].time <= cur_tick:
            num, den = time_sigs[ts_idx].numerator, time_sigs[ts_idx].denominator
            ts_idx += 1

        ticks_per_beat = tpq * (4.0 / den)
        bar_len_ticks = round(num * ticks_per_beat)
        if bar_len_ticks <= 0:
            bar_len_ticks = tpq * 4

        bars.append((cur_tick, cur_tick + bar_len_ticks, ticks_per_beat, num))
        cur_tick += bar_len_ticks

    bar_starts = [b[0] for b in bars]
    mapped = []
    for tick in ticks:
        b_idx = max(0, bisect_right(bar_starts, tick) - 1)
        b_start, _, ticks_per_beat, num = bars[b_idx]
        pos = round(((tick - b_start) / ticks_per_beat) * beat_res)
        max_pos = num * beat_res - 1
        pos = min(max(0, pos), max_pos)
        mapped.append((b_idx, pos))

    return mapped
# end map_ticks_to_bar_positions


SANITIZER_CONFIG = {
    "enabled": True,

    # Approximate note-event budget per bar.
    # This is an intervention threshold, NOT the final token limit.
    "max_notes_per_track_bar": 64,

    # How much to reduce the busiest track at each iteration.
    "thinning_fraction": 0.25,

    # Do not repeatedly thin indefinitely.
    "max_thinning_iterations": 4,

    # If thinning is insufficient, remove tracks.
    "enable_track_removal": True,

    # Never remove the last remaining track.
    "min_remaining_tracks": 1,

    # Final validation is performed separately.
}

def get_track_bar_notes(score, beat_res=12):
    """
    Return:
        {track_index: {bar_index: [note_index, ...]}}
    """

    result = {}

    for track_idx, track in enumerate(score.tracks):

        note_times = [int(note.time) for note in track.notes]

        if not note_times:
            result[track_idx] = {}
            continue

        mapped = map_ticks_to_bar_positions(
            score,
            note_times,
            beat_res=beat_res,
        )

        bars = defaultdict(list)

        for note_idx, (bar_idx, _) in enumerate(mapped):
            bars[bar_idx].append(note_idx)

        result[track_idx] = dict(bars)

    return result
# end get_track_bar_notes

def get_bar_density(track_bar_notes):
    """Calculate total MIDI note events in each bar."""

    density = defaultdict(int)

    for track_bars in track_bar_notes.values():
        for bar_idx, note_indices in track_bars.items():
            density[bar_idx] += len(note_indices)

    return dict(density)
# end get_bar_density


def thin_track_in_bar(
    track,
    note_indices,
    fraction=0.25,
):
    """
    Remove a fraction of notes from one track in one bar.

    Selection is deterministic and distributed over time.
    Original note attributes are preserved.
    """

    if len(note_indices) <= 1:
        return 0

    notes = list(track.notes)

    # Sort by onset, pitch and duration.
    ordered = sorted(
        note_indices,
        key=lambda i: (
            notes[i].time,
            notes[i].pitch,
            notes[i].duration,
        ),
    )

    remove_count = max(
        1,
        math.floor(len(ordered) * fraction),
    )

    # Select approximately evenly distributed indices.
    remove_positions = {
        round(i * (len(ordered) - 1) / max(1, remove_count - 1))
        for i in range(remove_count)
    }

    # Avoid removing every event.
    remove_positions.discard(len(ordered) - 1)

    selected = {
        ordered[pos]
        for pos in remove_positions
    }

    # Build multiplicity-aware event keys. This avoids relying
    # on Python object identity for symusic's C++-backed objects.
    remove_keys = Counter(
        (
            notes[i].time,
            notes[i].duration,
            notes[i].pitch,
            notes[i].velocity,
        )
        for i in selected
    )

    def keep_note(note):
        key = (
            note.time,
            note.duration,
            note.pitch,
            note.velocity,
        )

        if remove_keys[key] > 0:
            remove_keys[key] -= 1
            return False

        return True

    removed = len(selected)
    track.notes.filter(keep_note, inplace=True)

    return removed
# end thin_track_in_bar


def sanitize_score(
    score,
    config=None,
    beat_res=12,
):
    """
    Iteratively simplify a MIDI score.

    Returns:
        sanitized_score
        report
    """

    cfg = {
        **SANITIZER_CONFIG,
        **(config or {}),
    }

    if not cfg["enabled"]:
        return score, {"changed": False}

    # Work on a deep copy. Never damage the original.
    score = score.copy(deep=True)

    report = {
        "changed": False,
        "removed_notes": 0,
        "removed_tracks": [],
        "thinning_iterations": 0,
        "initial_tracks": len(score.tracks),
    }

    max_events = cfg["max_notes_per_track_bar"]

    # -------------------------------------------------
    # Phase 1: Iterative local note thinning
    # -------------------------------------------------

    for iteration in range(
        cfg["max_thinning_iterations"]
    ):

        track_bars = get_track_bar_notes(
            score,
            beat_res=beat_res,
        )

        density = get_bar_density(track_bars)

        overloaded = {
            bar_idx: count
            for bar_idx, count in density.items()
            if count > max_events
        }

        if not overloaded:
            break

        changed_this_iteration = False

        # Process the most overloaded bars first.
        for bar_idx, _ in sorted(
            overloaded.items(),
            key=lambda item: item[1],
            reverse=True,
        ):

            # Earlier thinning mutates Track.notes, so indices computed
            # before that mutation are no longer valid.
            track_bars = get_track_bar_notes(
                score,
                beat_res=beat_res,
            )
            density = get_bar_density(track_bars)
            if density.get(bar_idx, 0) <= max_events:
                continue

            candidates = []

            for track_idx, bars in track_bars.items():
                count = len(bars.get(bar_idx, []))

                if count:
                    candidates.append((count, track_idx))

            candidates.sort(reverse=True)

            # Thin the busiest tracks first.
            for count, track_idx in candidates:

                if count <= 1:
                    continue

                removed = thin_track_in_bar(
                    score.tracks[track_idx],
                    track_bars[track_idx][bar_idx],
                    fraction=cfg["thinning_fraction"],
                )

                if removed:
                    report["removed_notes"] += removed
                    report["changed"] = True
                    changed_this_iteration = True

                    # Re-evaluate the bar after this intervention.
                    break

        report["thinning_iterations"] = iteration + 1

        if not changed_this_iteration:
            break

    # -------------------------------------------------
    # Phase 2: Remove entire tracks if still necessary
    # -------------------------------------------------

    if cfg["enable_track_removal"]:

        while True:

            track_bars = get_track_bar_notes(
                score,
                beat_res=beat_res,
            )

            density = get_bar_density(track_bars)

            overloaded_bars = {
                bar_idx
                for bar_idx, count in density.items()
                if count > max_events
            }

            if not overloaded_bars:
                break

            if (
                len(score.tracks)
                <= cfg["min_remaining_tracks"]
            ):
                break

            # Calculate each track's contribution to
            # the remaining overloaded bars.
            contributions = {}

            for track_idx, bars in track_bars.items():

                contributions[track_idx] = sum(
                    len(bars.get(bar_idx, []))
                    for bar_idx in overloaded_bars
                )

            if not contributions:
                break

            worst_track_idx = max(
                contributions,
                key=contributions.get,
            )

            if contributions[worst_track_idx] == 0:
                break

            track = score.tracks[worst_track_idx]

            report["removed_tracks"].append({
                "index": worst_track_idx,
                "name": track.name,
                "program": track.program,
                "is_drum": track.is_drum,
                "notes": track.note_num(),
            })

            score.tracks.pop(worst_track_idx)

            report["changed"] = True

    # -------------------------------------------------
    # Phase 3: Final MIDI-level assessment
    # -------------------------------------------------

    final_track_bars = get_track_bar_notes(
        score,
        beat_res=beat_res,
    )

    final_density = get_bar_density(final_track_bars)

    remaining = {
        bar_idx: count
        for bar_idx, count in final_density.items()
        if count > max_events
    }

    report["final_overloaded_bars"] = remaining
    report["final_tracks"] = len(score.tracks)
    report["accepted_by_midi_density"] = not remaining

    return score, report
# end sanitize_score

# 5. Main Pipeline: Tokenize Piece -> Split Bars -> Inject Chords
def process_lakh_midicaps_row(row: dict, tokenizer: REMIPlusTokenizer, beat_res: int = 8) -> dict:
    """
    Takes a row from `korigamik/lakh-midicaps-dedup` and returns:
      - 'caption': str (global description for the start of the piece)
      - 'bars': list[list[int]] (REMI+ token IDs per bar with Core, Chords, and Surface sections)
      - 'bars_str': list[list[str]] (human-readable token strings for inspection)
    """
    # Load MIDI bytes from Hugging Face dataset row
    midi_bytes = row["midi"]["bytes"] if isinstance(row["midi"], dict) else row["midi"]
    score = symusic.Score.from_midi(midi_bytes)

    # Step A: Sanitize MIDI before tokenization.
    score, sanitizer_report = sanitize_score(
        score,
        beat_res=beat_res,
    )

    # Reject pieces that remain excessively dense.
    if not sanitizer_report["accepted_by_midi_density"]:
        raise ValueError(
            "Piece remains too dense after sanitization: "
            f"{sanitizer_report['final_overloaded_bars']}"
        )

    # Step B: Tokenize sanitized piece.
    # Step B.1: Tokenize entire piece first (preserves cross-bar durations & state)
    tok_seq = tokenizer(score)
    # Handle single-stream TokSequence or list of TokSequence
    flat_ids = tok_seq.ids if hasattr(tok_seq, "ids") else tok_seq[0].ids
    bar_token_id = tokenizer["Bar_None"]

    # Step B.2: Split flat token stream into bar slices
    bars = []
    current_bar = []
    for tid in flat_ids:
        if tid == bar_token_id and current_bar:
            bars.append(current_bar)
            current_bar = [tid]
        else:
            current_bar.append(tid)
    if current_bar:
        bars.append(current_bar)

    # Step C: Convert annotated chord timestamps -> ticks -> (bar_idx, pos)
    use_chord_symbols = "Chord" not in tokenizer.vocab
    raw_chords = row.get("all_chords", [])
    timestamps = row.get("all_chords_timestamps", [])
    chord_ticks = seconds_to_ticks(score, timestamps)
    bar_positions = map_ticks_to_bar_positions(score, chord_ticks, beat_res=beat_res)

    # Group chords by bar index (deduplicating identical consecutive chords in the same bar)
    chords_by_bar: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    last_chord: str | list[str] | None = None
    for raw_c, (b_idx, pos) in zip(raw_chords, bar_positions):
        if b_idx >= len(bars):
            continue
        norm_c = normalize_chord(raw_c, use_chord_symbols=use_chord_symbols)
        if norm_c == last_chord and pos != 0:
            continue
        last_chord = norm_c
        chord_tokens = [norm_c] if isinstance(norm_c, str) else norm_c
        chord_tids = tuple(tokenizer[token] for token in chord_tokens)
        chords_by_bar.setdefault(b_idx, []).append((pos, chord_tids))

    id_to_tok = {v: k for k, v in tokenizer.vocab.items()}
    current_tempo_tid = None
    previous_chord_tids = None
    for b_idx, bar_ids in enumerate(bars):
        named_tokens = [(tid, id_to_tok[tid]) for tid in bar_ids if id_to_tok[tid] != "Bar_None"]
        time_sig_ids = [tid for tid, name in named_tokens if name.startswith("TimeSig_")]
        program_ids = []
        seen_programs = set()
        surface_ids = []
        bar_tempo_tid = current_tempo_tid
        current_pos = 0

        for tid, name in named_tokens:
            if name.startswith("Position_"):
                current_pos = int(name.split("_")[1])
            elif name.startswith("Program_") and tid not in seen_programs:
                seen_programs.add(tid)
                program_ids.append(tid)
            elif name.startswith("Tempo_"):
                current_tempo_tid = tid
                if current_pos == 0:
                    bar_tempo_tid = tid
                    continue
                surface_ids.append(tid)
                continue

            # Retain Program_* events in Surface so notes keep their instrument associations.
            if not name.startswith("TimeSig_"):
                surface_ids.append(tid)

        chord_events = sorted(chords_by_bar.get(b_idx, []), key=lambda event: event[0])
        if previous_chord_tids is not None and (not chord_events or chord_events[0][0] > 0):
            chord_events.insert(0, (0, previous_chord_tids))

        chord_ids = []
        for pos, chord_tids in chord_events:
            position_tid = tokenizer.vocab.get(f"Position_{pos}")
            if position_tid is not None:
                chord_ids.extend((position_tid, *chord_tids))
        if chord_events:
            previous_chord_tids = chord_events[-1][1]

        core_ids = [tokenizer.vocab["Core"], *time_sig_ids]
        if bar_tempo_tid is not None:
            core_ids.append(bar_tempo_tid)
        core_ids.extend((tokenizer.vocab["Instruments"], *program_ids, tokenizer.vocab["Chords"]))
        bars[b_idx] = [*core_ids, *chord_ids, tokenizer.vocab["Surface"], *surface_ids]

    bars_str = [[id_to_tok[tid] for tid in b] for b in bars]
    return {
        "caption": row["caption"],
        "bars": bars,
        "bars_str": bars_str,
    }
# end process_lakh_midicaps_row