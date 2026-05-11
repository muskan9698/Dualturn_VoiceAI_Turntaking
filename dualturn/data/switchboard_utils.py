"""
Switchboard transcript utilities: Word dataclass, parsing, and labeling.

Shared between the dual-task dataset and evaluation code.
Extracted from the word-level evaluation module for reuse.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

FRAME_RATE = 12.5  # Mimi codec frame rate (Hz)

TRANSCRIPT_DIR = REPO_ROOT / "data" / "switchboard" / "transcripts"

# Standard backchannel phrases (from Wang et al. / TurnGPT).
# Matched against entire isolated utterances (1-2 real words).
BACKCHANNEL_PHRASES = {
    "yeah", "uh-huh", "um-hum", "right", "oh", "okay", "huh", "um",
    "yes", "uh", "really", "sure", "true", "wow", "exactly", "absolutely",
    "oh yeah", "oh really", "oh okay", "that's right", "is that right",
    "i see", "i know", "me too", "oh no", "no kidding", "oh my",
}

# Tokens to skip entirely (not real words).
_SKIP_PATTERN = re.compile(
    r"^\[silence\]$|^\[noise\]$|^\[laughter\]$|^\[vocalized-noise\]$"
)


# ===================================================================
# Data structures
# ===================================================================

@dataclass
class Word:
    """A single word from a Switchboard transcript."""
    text: str  # cleaned word text
    raw_text: str  # original text from file
    start: float  # seconds
    end: float  # seconds
    channel: int  # 0 = A, 1 = B
    utt_id: str  # utterance segment ID
    mimi_frame: int = 0  # mapped Mimi frame index

    # Label assigned during labeling step
    label: Optional[str] = None  # "C" (continuing), "B" (backchannel), "T" (turn-taking)


@dataclass
class Utterance:
    """A group of consecutive words from the same utterance segment."""
    utt_id: str
    channel: int
    words: List[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def start(self) -> float:
        return self.words[0].start if self.words else 0.0

    @property
    def end(self) -> float:
        return self.words[-1].end if self.words else 0.0

    @property
    def n_words(self) -> int:
        return len(self.words)


# ===================================================================
# Parsing
# ===================================================================

def _clean_word(raw: str) -> Optional[str]:
    """
    Clean a word token from the transcript. Returns None if should be skipped.

    Handles:
    - [silence], [noise], [laughter] -> skip
    - [laughter-word] -> extract "word"
    - partial[s]- -> extract "partial" (word fragment)
    - Regular words -> lowercase
    """
    if _SKIP_PATTERN.match(raw):
        return None

    # [laughter-word] -> extract the word part
    m = re.match(r"^\[laughter-(.+)\]$", raw)
    if m:
        return m.group(1).lower()

    # [vocalized-noise] or other bracket-only tokens
    if raw.startswith("[") and raw.endswith("]"):
        return None

    # Partial words like an[y]- or i[t]- -> extract the visible part
    cleaned = re.sub(r"\[.+?\]", "", raw)
    cleaned = cleaned.rstrip("-").strip()
    if not cleaned:
        return None

    return cleaned.lower()


def _parse_word_file(path: Path, channel: int) -> List[Word]:
    """Parse a Switchboard *-word.text file into Word objects."""
    words = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            utt_id = parts[0]
            try:
                start = float(parts[1])
                end = float(parts[2])
            except ValueError:
                continue
            raw_text = " ".join(parts[3:])
            cleaned = _clean_word(raw_text)
            if cleaned is None:
                continue

            words.append(Word(
                text=cleaned,
                raw_text=raw_text,
                start=start,
                end=end,
                channel=channel,
                utt_id=utt_id,
                mimi_frame=int(end * FRAME_RATE),
            ))
    return words


def _find_transcript_dir(session_id: str) -> Optional[Path]:
    """
    Find the transcript directory for a given session ID like 'sw02001'.

    Transcripts are at: data/switchboard/transcripts/{subdir}/{num}/
    e.g., sw02001 -> transcripts/20/2001/
    The subdir is the first two digits of the session number (2001 -> 20).
    """
    num = int(session_id.replace("sw", ""))
    subdir = str(num // 100)  # 2001 -> 20, 4940 -> 49
    sess_dir = TRANSCRIPT_DIR / subdir / str(num)
    if sess_dir.exists():
        return sess_dir
    return None


def load_session_words(session_id: str) -> Tuple[List[Word], List[Utterance]]:
    """
    Load and parse word-level transcripts for a Switchboard session.

    Args:
        session_id: e.g., "sw02001"

    Returns:
        (all_words, utterances) where all_words is sorted by end time
        and utterances are grouped by utterance ID.
    """
    sess_dir = _find_transcript_dir(session_id)
    if sess_dir is None:
        raise FileNotFoundError(f"No transcript directory for {session_id}")

    num = int(session_id.replace("sw", ""))

    # Find word files for A and B channels
    words_a_file = sess_dir / f"sw{num}A-ms98-a-word.text"
    words_b_file = sess_dir / f"sw{num}B-ms98-a-word.text"

    all_words = []
    if words_a_file.exists():
        all_words.extend(_parse_word_file(words_a_file, channel=0))
    if words_b_file.exists():
        all_words.extend(_parse_word_file(words_b_file, channel=1))

    # Sort by end time
    all_words.sort(key=lambda w: (w.end, w.start))

    # Group into utterances
    utt_map: Dict[str, Utterance] = {}
    for w in all_words:
        key = (w.utt_id, w.channel)
        if key not in utt_map:
            utt_map[key] = Utterance(utt_id=w.utt_id, channel=w.channel)
        utt_map[key].words.append(w)

    utterances = sorted(utt_map.values(), key=lambda u: u.start)

    return all_words, utterances


# ===================================================================
# Labeling
# ===================================================================

def label_words(
    all_words: List[Word],
    utterances: List[Utterance],
) -> List[Word]:
    """
    Assign Turn-taking / Backchannel / Continuing labels to each word.

    Labeling rules (matching TurnGPT / Wang et al.):

    1. **Backchannel (B):** An utterance is a BC if:
       - It has 1-2 real words.
       - Its text matches one of the standard BC phrases.
       - All words in the utterance get label "B".

    2. **Turn-taking (T):** The last word of an utterance where the
       *next* utterance from a different speaker starts within a
       reasonable gap (< 5s). This is the transition-relevant point.

    3. **Continuing (C):** All other words.

    Args:
        all_words: List of Word objects (sorted by end time).
        utterances: List of Utterance objects (sorted by start time).

    Returns:
        all_words with .label set on each word.
    """
    # Step 1: Mark backchannel utterances
    bc_utt_ids = set()
    for utt in utterances:
        if utt.n_words <= 2:
            utt_text = utt.text.lower().strip()
            if utt_text in BACKCHANNEL_PHRASES:
                bc_utt_ids.add((utt.utt_id, utt.channel))

    # Step 2: Find turn-taking words (last word before speaker change)
    # Build a list of non-BC utterances per channel, sorted by time
    non_bc_utts = [u for u in utterances if (u.utt_id, u.channel) not in bc_utt_ids]

    turn_taking_words = set()  # (word index in all_words)
    max_gap_s = 5.0  # max gap to consider as a turn transition

    for i in range(len(non_bc_utts) - 1):
        curr_utt = non_bc_utts[i]
        next_utt = non_bc_utts[i + 1]

        # Speaker change?
        if curr_utt.channel != next_utt.channel:
            gap = next_utt.start - curr_utt.end
            if 0 <= gap < max_gap_s:
                # Last word of current utterance = turn-taking point
                if curr_utt.words:
                    last_word = curr_utt.words[-1]
                    turn_taking_words.add(id(last_word))

    # Step 3: Assign labels
    for w in all_words:
        if (w.utt_id, w.channel) in bc_utt_ids:
            w.label = "B"
        elif id(w) in turn_taking_words:
            w.label = "T"
        else:
            w.label = "C"

    return all_words
