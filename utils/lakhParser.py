import re
from bisect import bisect_right
import mir_eval.chord
import symusic
from utils.tokenizer import REMIPlusTokenizer

# 1. Normalize raw MidiCaps chord labels into a clean vocabulary
ROOTS = ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"]
# Chord qualities registered in symbol mode; aug7 maps to mir_eval's aug(b7) form.
QUALITIES = ["maj", "min", "aug", "dim", "sus4", "sus2", "7", "maj7", "min7", "minmaj7", "maj6", "min6", "dim7", "hdim7", "aug7", "maj9", "min9", "9", "min11", "11", "maj13", "min13", "13", "1", "5"]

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

    # Step A: Tokenize entire piece first (preserves cross-bar durations & state)
    tok_seq = tokenizer(score)
    # Handle single-stream TokSequence or list of TokSequence
    flat_ids = tok_seq.ids if hasattr(tok_seq, "ids") else tok_seq[0].ids
    bar_token_id = tokenizer["Bar_None"]

    # Step B: Split flat token stream into bar slices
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