#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys
import unicodedata
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache

# Optional: vendored operators catalog (for better Arabic stripping/normalization)
try:
    from vendor.fvafk.operators_catalog import _strip_diacritics as _strip_diacritics_all  # type: ignore
    from vendor.fvafk.operators_catalog import OperatorsCatalog  # type: ignore
except Exception:
    _strip_diacritics_all = None
    OperatorsCatalog = None  # type: ignore

VENDORED_TOOLS_OPERATORS_PRONOUNS_CSV = Path(__file__).resolve().parent / "data" / "tools_operators_pronouns.csv"
VENDORED_OPERATORS_CSV = Path(__file__).resolve().parent / "data" / "operators_catalog_split.csv"

@lru_cache(maxsize=1)
def get_vendored_operators_catalog():
    if OperatorsCatalog is None:
        return None
    return OperatorsCatalog(csv_path=VENDORED_OPERATORS_CSV)

# -------------------------
# Tuning knobs (precision vs recall)
# -------------------------
# Higher values => fewer prefix/suffix splits => fewer EXTRA rows (higher precision).
# Note: We also gate ambiguous single-letter prefixes by stem-attestation (below).
SPLIT_MIN_PROB = 0.97
# Require enough evidence before we trust an affix for splitting.
SPLIT_MIN_SUPPORT = 50

# Ambiguous single-letter prefixes: only split them if the remainder can reach an attested stem.
AMBIGUOUS_PREFIXES_REQUIRE_STEM = {"و", "ف", "ب", "ك", "ل"}

# --- HARD FILTER: keep only real Arabic clitics/inflectional affixes ---
# (undoable via --affix-filter)
REAL_PREFIXES = {"و", "ف", "ب", "ك", "ل", "س", "ال", "أ", "ي", "ت", "ن"}
REAL_SUFFIXES = {
    "ه",
    "ها",
    "هم",
    "هن",
    "هما",
    "كما",
    "كم",
    "كن",
    "نا",
    "ي",
    "ك",
    # common inflectional endings / markers used in MASAQ segmentation
    "ون",
    "ين",
    "ان",
    "ات",
    "ة",
    "ت",
    "ا",
    "وا",
    "ن",
    "نَ",
    "نْ",
    "(null)",
    "None",
}

# Words for which marker-conditioned canonical templates are harmful (very frequent and multi-function).
# For these, we prefer the global (most-common) template instead.
SKIP_MARKER_TEMPLATES_FOR = {"من", "ما", "إن", "أن"}

def looks_like_definite_noun(token: str) -> bool:
    s = normalize_for_sync(token)
    return s.startswith("ال") or s.startswith("ٱل")

def looks_like_verb(token: str) -> bool:
    s = normalize_for_sync(token)
    if not s:
        return False
    # crude: common imperfect/prefix letters + some common verb plural/2nd endings
    if s[0] in {"ي", "ت", "أ", "ن"}:
        return True
    if s.endswith(("وا", "ن", "ت")) and len(s) >= 3:
        return True
    return False

def _iter_segments(segs):
    """
    Yield normalized (sno|None, seg, tag, typ) from either:
      - (seg, tag, typ)
      - (sno, seg, tag, typ)
    """
    for item in segs or []:
        if item is None:
            continue
        if len(item) == 4:
            sno, seg, tag, typ = item
            yield sno, seg, tag, typ
        else:
            seg, tag, typ = item
            yield None, seg, tag, typ

def has_case_suffix_segment(segs) -> bool:
    for _sno, seg, tag, typ in _iter_segments(segs):
        if typ == "Suffix" and tag and str(tag).startswith("CASE_") and normalize_segment(seg) == "(null)":
            return True
    return False

def has_other_i3rab_none(segs) -> bool:
    for _sno, seg, tag, typ in _iter_segments(segs):
        if typ == "Other_i3rab" and str(seg).strip() == "None":
            return True
    return False

def has_non_case_suffix(segs) -> bool:
    for _sno, seg, tag, typ in _iter_segments(segs):
        if typ != "Suffix":
            continue
        t = "" if tag is None else str(tag)
        s = "" if seg is None else str(seg)
        if t.startswith("CASE_"):
            continue
        if normalize_segment(s) == "(null)":
            continue
        return True
    return False

def has_verbish_stem(segs) -> bool:
    VERB_STEM_TAGS = {"IV", "PV", "CV", "IV_PASS", "PV_PASS"}
    for _sno, _seg, tag, typ in _iter_segments(segs):
        if typ == "Stem" and ("" if tag is None else str(tag)) in VERB_STEM_TAGS:
            return True
    return False

def maybe_append_other_i3rab_none(word: str, segs, case_marker: str):
    """
    MASAQ often adds Other_i3rab filler rows ("None"/"None"/Other_i3rab) when a case marker exists
    but there's no explicit (null) CASE_* suffix segment. This is a rule-based approximation.
    """
    if not case_marker:
        return segs
    if not segs:
        return segs
    if has_case_suffix_segment(segs):
        return segs
    if has_other_i3rab_none(segs):
        return segs

    # avoid pure single-segment particles (e.g., من/ما/إن/أن) to reduce noise
    items = list(_iter_segments(segs))
    if len(items) == 1 and items[0][3] == "Stem":
        return segs

    # Tight gate: only add for words that already show "extra morphology"
    # (e.g., conjugational suffixes/possessives), otherwise this explodes EXTRA rows.
    if not (has_non_case_suffix(segs) or has_verbish_stem(segs)):
        return segs

    # pick next Segment_No: if segs carry explicit sno, append max+1; else len+1
    explicit_snos = [sno for sno, _seg, _tag, _typ in items if isinstance(sno, int)]
    next_sno = (max(explicit_snos) + 1) if explicit_snos else (len(items) + 1)

    out = list(segs)
    out.append((next_sno, "None", "None", "Other_i3rab"))
    return out

def _nounish_tag(tag: str) -> bool:
    t = "" if tag is None else str(tag)
    return (
        t.startswith("NOUN")
        or t.startswith("ADJ")
        or t in {"GERUND", "NOUN_ABSTRACT", "NOUN_CONCRETE", "NOUN_PROP_FOREIGN"}
    )

def case_suffix_tag(word: str, marker_name: str) -> str:
    """
    Generate a MASAQ-style CASE_* suffix tag for a synthetic (null) segment.
    Conservative heuristic:
      - DEF if starts with ال/ٱل
      - INDEF if tanwin present
      - otherwise DEF (MASAQ often uses DEF tags broadly; we avoid over-modeling here)
    """
    if not marker_name:
        return ""
    wd = strip_diacritics(word)
    definite = wd.startswith("ال") or wd.startswith("ٱل")
    has_tanwin = any(ch in (word or "") for ch in (TANWIN_FATH, TANWIN_DAMM, TANWIN_KASR))

    defness = "INDEF" if has_tanwin else "DEF"
    if marker_name == "FATHA":
        return f"CASE_{defness}_ACC"
    if marker_name == "KASRA":
        return f"CASE_{defness}_GEN"
    if marker_name == "DHAMMA":
        return f"CASE_{defness}_NOM"
    return ""

def maybe_append_case_suffix_null(word: str, segs):
    """
    Optionally append a synthetic (null) CASE_* suffix segment.
    Gate aggressively to avoid EXTRA rows:
      - require a clear case marker (KASRA/DHAMMA/FATHA or tanwin)
      - require last segment is a nounish/adjectival Stem
      - do not add if any suffix segment already exists
    """
    if not segs:
        return segs
    marker = last_case_marker(word)
    tag_case = case_suffix_tag(word, marker)
    if not tag_case:
        return segs

    items = list(_iter_segments(segs))
    # no existing suffix rows
    if any(typ == "Suffix" for _sno, _seg, _tag, typ in items):
        return segs
    # last segment must be nounish/adjective-like stem
    last_sno, last_seg, last_tag, last_typ = items[-1]
    if last_typ != "Stem" or not _nounish_tag(last_tag):
        return segs

    explicit_snos = [sno for sno, _seg, _tag, _typ in items if isinstance(sno, int)]
    next_sno = (max(explicit_snos) + 1) if explicit_snos else (len(items) + 1)
    out = list(segs)
    out.append((next_sno, "(null)", tag_case, "Suffix"))
    return out

def _max_segment_no(segs) -> int:
    m = 0
    for sno, _seg, _tag, _typ in _iter_segments(segs):
        if isinstance(sno, int):
            m = max(m, sno)
    return m

def apply_rigid_i3rab_from_masaq(wd: str, marker: str, segs, rigid_case_suffix_by_wd_marker: dict, rigid_other_i3rab_count_by_wd_marker: dict):
    """
    Apply *rigid* i3rab emission rules learned from MASAQ, only when MASAQ is 100% consistent for (wd, marker).
    No probabilities / thresholds: either a rule exists for that key or it doesn't.
    """
    if not segs:
        return segs
    k = (wd, marker)
    out = list(segs)

    # Case suffix (null)
    if k in rigid_case_suffix_by_wd_marker and not has_case_suffix_segment(out):
        seg, tag, typ = rigid_case_suffix_by_wd_marker[k]
        next_sno = _max_segment_no(out) + 1 if _max_segment_no(out) else (len(list(_iter_segments(out))) + 1)
        out.append((next_sno, seg, tag, typ))

    # Other_i3rab(None) filler rows
    if k in rigid_other_i3rab_count_by_wd_marker and not has_other_i3rab_none(out):
        n = int(rigid_other_i3rab_count_by_wd_marker[k])
        base = _max_segment_no(out) if _max_segment_no(out) else len(list(_iter_segments(out)))
        for i in range(n):
            out.append((base + i + 1, "None", "None", "Other_i3rab"))

    return out

# -------------------------
# Constants / diacritics
# -------------------------
AR_DIACRITICS = {
    "\u064b","\u064c","\u064d","\u064e","\u064f","\u0650","\u0651","\u0652",
    "\u0670","\u0653","\u0654","\u0655"
}
FATHA = "\u064e"
DAMMA = "\u064f"
KASRA = "\u0650"
SUKUN = "\u0652"
TANWIN_FATH = "\u064b"
TANWIN_DAMM = "\u064c"
TANWIN_KASR = "\u064d"

HEADERS = [
    "ID","Sura_No","Verse_No","Word_No","Segment_No",
    "Word","Without_Diacritics","Segmented_Word",
    "Morph_Tag","Morph_Type","Punctuation_Mark","Invariable_Declinable",
    "Syntactic_Role","Possessive_Construct","Case_Mood","Case_Mood_Marker",
    "Phrase","Phrasal_Function","Gloss"
]

def is_mark(ch: str) -> bool:
    return unicodedata.combining(ch) != 0 and ch in AR_DIACRITICS

def strip_diacritics(s: str) -> str:
    return "".join(ch for ch in s if not is_mark(ch))

def normalize_for_sync(token: str) -> str:
    """
    Normalization rules for ayah-local token synchronization.
    Important: dagger alif (U+0670) is treated as a diacritic and removed by strip_diacritics().
    """
    t = token or ""
    # Prefer broader stripping if vendored catalog is available (removes all combining marks + tatweel)
    if _strip_diacritics_all is not None:
        return _strip_diacritics_all(t)
    return strip_diacritics(t)

QURAN_STOP_SIGNS = set("ۚۖۗۙۘۛۜ۞۩")

def split_quran_punct(token: str) -> tuple[str, str]:
    """
    Split Quranic stop signs from the beginning/end of a token.
    Returns: (clean_token, punct_string)
    """
    if not token:
        return token, ""
    punct: list[str] = []

    while token and token[0] in QURAN_STOP_SIGNS:
        punct.append(token[0])
        token = token[1:]
    while token and token[-1] in QURAN_STOP_SIGNS:
        punct.append(token[-1])
        token = token[:-1]

    return token, "".join(punct)

BASMALA_BARE = ["بسم", "الله", "الرحمن", "الرحيم"]

def maybe_drop_basmala_tokens(sura: int, ayah: int, tokens: list[str], masaq_words: list[str]) -> list[str]:
    """
    If Quran tokens include basmala at ayah 1 for sura != 1 but MASAQ ayah wordlist doesn't,
    drop the basmala tokens to reduce alignment shift.
    """
    if sura == 1 or ayah != 1:
        return tokens
    if len(tokens) < 4:
        return tokens
    t0 = [strip_diacritics(t) for t in tokens[:4]]
    m0 = [strip_diacritics(w) for w in (masaq_words[:4] if masaq_words else [])]
    if t0 == BASMALA_BARE and (not m0 or m0 != BASMALA_BARE):
        return tokens[4:]
    return tokens

def load_relative_pronouns_from_arabic_data(csv_path: Path = VENDORED_TOOLS_OPERATORS_PRONOUNS_CSV) -> set[str]:
    """
    Load a conservative set of relative pronouns (اسم موصول) from the vendored arabic-data export.
    We intentionally exclude ambiguous items like: من/ما/أي/ذا/ذو.
    """
    rels: set[str] = set()
    if not csv_path.exists():
        return rels
    with csv_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if (row.get("types") or "").strip() != "اسم موصول":
                continue
            base = (row.get("tool_base") or "").strip()
            if not base:
                continue
            if base in {"من", "ما", "أي", "ذا", "ذو"}:
                continue
            rels.add(base)
    return rels

def load_tool_bases_by_type_from_arabic_data(
    type_name: str,
    csv_path: Path = VENDORED_TOOLS_OPERATORS_PRONOUNS_CSV,
    exclude: set[str] | None = None,
) -> set[str]:
    """
    Load tool_base items of a given `types` from the vendored arabic-data export.
    """
    exclude = exclude or set()
    out: set[str] = set()
    if not csv_path.exists():
        return out
    with csv_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if (row.get("types") or "").strip() != type_name:
                continue
            base = (row.get("tool_base") or "").strip()
            if not base or base in exclude:
                continue
            out.add(base)
    return out

def filter_special_bases_strict(bases: set[str], wd_template_counter) -> tuple[set[str], set[str]]:
    """
    Keep only bases that are maximally consistent in MASAQ:
      - exactly 1 observed template for that wd
      - template is exactly one segment: (wd, *, Stem)
    Returns: (kept, dropped)
    """
    kept: set[str] = set()
    dropped: set[str] = set()
    for wd in bases:
        cnt = wd_template_counter.get(wd)
        if not cnt:
            dropped.add(wd)
            continue
        if len(cnt) != 1:
            dropped.add(wd)
            continue
        (templ, _n) = next(iter(cnt.items()))
        if not (isinstance(templ, tuple) and len(templ) == 1):
            dropped.add(wd)
            continue
        seg, _tag, typ = templ[0]
        if typ != "Stem":
            dropped.add(wd)
            continue
        if strip_diacritics(seg) != wd:
            dropped.add(wd)
            continue
        kept.add(wd)
    return kept, dropped

def split_by_stripped_length(token: str, first_len: int) -> tuple[str, str]:
    """
    Split `token` into (a,b) such that strip_diacritics(a) has length `first_len`.
    Keeps diacritics attached to their base letters as much as possible.
    """
    if first_len <= 0:
        return ("", token)
    if not token:
        return ("", "")
    count = 0
    cut = None
    for idx, ch in enumerate(token):
        if not is_mark(ch):
            count += 1
            if count == first_len:
                cut = idx + 1
                break
    if cut is None:
        return (token, "")
    return (token[:cut], token[cut:])

def align_tokens_window(
    quran_tokens: list[str],
    masaq_words: list[str],
    window: int = 2,
    punct_marks: list[str] | None = None,
):
    """
    Align Quran tokens to MASAQ word boundaries within the same ayah using join/split up to `window`.
    Returns: (aligned_tokens (len==len(masaq_words)), aligned_punct_marks (same len), stats Counter)
    """
    stats = Counter()
    if not masaq_words:
        stats["no_masaq"] += 1
        if punct_marks is None:
            punct_marks = [""] * len(quran_tokens)
        return quran_tokens, punct_marks, stats

    if window < 2:
        window = 2

    q = quran_tokens
    m = masaq_words
    pm = punct_marks if punct_marks is not None else [""] * len(quran_tokens)
    aligned: list[str] = []
    aligned_pm: list[str] = []
    i = 0
    j = 0

    while j < len(m) and i < len(q):
        q1 = q[i]
        m1 = m[j]
        if normalize_for_sync(q1) == normalize_for_sync(m1):
            aligned.append(q1)
            aligned_pm.append(pm[i] if i < len(pm) else "")
            stats["match"] += 1
            i += 1
            j += 1
            continue

        # Quran split: q[i..i+k] concatenated == m[j]
        joined = None
        for k in range(2, window + 1):
            if i + (k - 1) >= len(q):
                break
            cand = "".join(q[i : i + k])
            if normalize_for_sync(cand) == normalize_for_sync(m1):
                joined = (k, cand)
                break
        if joined is not None:
            k, cand = joined
            aligned.append(cand)
            aligned_pm.append("".join(pm[i : i + k]) if i + k <= len(pm) else (pm[i] if i < len(pm) else ""))
            stats[f"quran_split_joined_{k}"] += 1
            i += k
            j += 1
            continue

        # Quran join: q[i] == m[j..j+k] concatenated -> split Quran token into k parts by MASAQ boundary lengths
        split_done = False
        for k in range(2, window + 1):
            if j + (k - 1) >= len(m):
                break
            mcat = "".join(m[j : j + k])
            if normalize_for_sync(q1) != normalize_for_sync(mcat):
                continue

            # split q1 into k pieces with stripped-length boundaries
            token = q1
            parts: list[str] = []
            ok = True
            for t in range(k - 1):
                need = len(normalize_for_sync(m[j + t]))
                a, token = split_by_stripped_length(token, need)
                if not a:
                    ok = False
                    break
                parts.append(a)
            parts.append(token)

            if ok and len(parts) == k:
                aligned.extend(parts)
                aligned_pm.append(pm[i] if i < len(pm) else "")
                for _ in range(k - 1):
                    aligned_pm.append("")
                stats[f"quran_join_split_{k}"] += 1
                i += 1
                j += k
                split_done = True
                break
        if split_done:
            continue

        # fallback: keep token, advance both
        aligned.append(q1)
        aligned_pm.append(pm[i] if i < len(pm) else "")
        stats["fallback"] += 1
        i += 1
        j += 1

    # If MASAQ still has words left, pad with empty tokens to preserve Word_No alignment.
    while j < len(m):
        aligned.append("")
        aligned_pm.append("")
        stats["pad_empty_quran"] += 1
        j += 1

    # If Quran tokens still remain, we can't represent them without adding extra Word_No;
    # keep stats only (they will otherwise create pred-only word positions).
    if i < len(q):
        stats["extra_quran_tokens_unaligned"] += (len(q) - i)

    return aligned, aligned_pm, stats

def normalize_segment(seg: str) -> str:
    """
    MASAQ sometimes contains ASCII artifacts in Segmented_Word (e.g. Iسم, Lا, W, B).
    Normalize them conservatively so canonical templates match the reference rows.

    Important: MASAQ uses BOTH:
      - "(null)" : real placeholder used for case-suffix rows
      - "None"   : filler placeholder used in Other_i3rab rows
    These must NOT be conflated.
    """
    if seg is None:
        return ""
    seg = str(seg).strip()
    if seg == "None":
        return "None"
    if seg == "(null)":
        return "(null)"
    # Map common ASCII artifacts to Arabic letters
    # I->ا, L->ل, W->و, B->ب, M->م
    return seg.translate(str.maketrans({"I": "ا", "L": "ل", "W": "و", "B": "ب", "M": "م"}))

def last_case_marker(word: str) -> str:
    for ch in reversed(word):
        if ch in (KASRA, DAMMA, FATHA, SUKUN, TANWIN_FATH, TANWIN_DAMM, TANWIN_KASR):
            if ch in (KASRA, TANWIN_KASR): return "KASRA"
            if ch in (DAMMA, TANWIN_DAMM): return "DHAMMA"
            if ch in (FATHA, TANWIN_FATH): return "FATHA"
            if ch == SUKUN: return "SUKUN"
    return ""

def case_from_marker(marker: str) -> str:
    if marker == "KASRA": return "GENITIVE"
    if marker == "DHAMMA": return "NOMINATIVE"
    if marker == "FATHA": return "ACCUSATIVE"
    if marker == "SUKUN": return "INVARIABLE"
    return ""

# -------------------------
# MASAQ loader (robust headers)
# -------------------------
def normalize_header(h):
    return (h or "").strip().replace("\ufeff", "")

def load_masaq(masaq_csv: str, wd_key_mode: str = "column"):
    segment_stats = defaultdict(Counter)
    prefix_set = set()
    suffix_set = set()
    stem_lexicon = set()
    stem_tag_by_wd = defaultdict(Counter)  # wd -> Counter(Morph_Tag) for Stem segments
    wd_template_counter = defaultdict(Counter)  # wd -> Counter(template)
    # (sura, ayah, word_no) -> list of (seg_no, wd, seg, tag, typ, marker)
    occ = defaultdict(list)
    # (sura, ayah, word_no) -> Word (unique per word_no; ignore Segment_No)
    words_by_ayah_wordno = {}
    # Rigid i3rab emission patterns (no probabilities): learned only where MASAQ is 100% consistent
    rigid_case_suffix_by_wd_marker = {}      # (wd, marker) -> (seg, tag, typ)  e.g. ("(null)","CASE_DEF_GEN","Suffix")
    rigid_other_i3rab_count_by_wd_marker = {}  # (wd, marker) -> int count of Other_i3rab(None) rows

    with open(masaq_csv, "r", encoding="utf-8-sig", errors="ignore") as f:
        reader = csv.DictReader(f)
        field_map = {normalize_header(h): h for h in reader.fieldnames}

        def col(name):
            if name not in field_map:
                raise KeyError(f"Missing column '{name}'. Found: {list(field_map.keys())}")
            return field_map[name]

        for row in reader:
            sura = row[col("Sura_No")]
            ayah = row[col("Verse_No")]
            wno = row[col("Word_No")]
            sno = int(row[col("Segment_No")])

            word = row[col("Word")]
            marker = last_case_marker(word)
            seg = normalize_segment(row[col("Segmented_Word")])
            tag = row[col("Morph_Tag")]
            typ = row[col("Morph_Type")]
            if wd_key_mode == "word":
                wd = strip_diacritics(word)
            else:
                wd = row.get(col("Without_Diacritics"), "") if "Without_Diacritics" in field_map else ""
                wd = wd.strip() if wd else strip_diacritics(word)

            # store the MASAQ surface word once per Word_No (Segment_No ignored)
            words_by_ayah_wordno.setdefault((sura, ayah, wno), word)

            segment_stats[(seg, typ)][tag] += 1
            if typ == "Prefix":
                prefix_set.add(seg)
            elif typ == "Suffix":
                suffix_set.add(seg)
            elif typ == "Stem":
                # store stems in stripped-diacritics form to match quran tokens
                stem_lexicon.add(strip_diacritics(seg))
                stem_tag_by_wd[wd][tag] += 1

            occ[(sura, ayah, wno)].append((sno, wd, seg, tag, typ, marker))

    # ---- learn rigid (100% consistent) i3rab patterns per (wd, marker) ----
    # We only keep a rule if MASAQ is consistent across all occurrences for that key.
    case_tag_seen = defaultdict(set)   # (wd,marker) -> set(tag or "")
    other_count_seen = defaultdict(set)  # (wd,marker) -> set(int)

    for _key, items in occ.items():
        items = sorted(items, key=lambda x: x[0])
        wd = items[0][1]
        marker = items[0][5]
        k = (wd, marker)

        case_tags = []
        other_cnt = 0
        for sno, _wd, seg, tag, typ, _marker in items:
            if typ == "Suffix" and normalize_segment(seg) == "(null)" and tag and str(tag).startswith("CASE_"):
                case_tags.append(str(tag).strip())
            if typ == "Other_i3rab" and str(seg).strip() == "None":
                other_cnt += 1

        if len(case_tags) == 1:
            case_tag_seen[k].add(case_tags[0])
        else:
            # none, or multiple inconsistent case rows -> treat as "no rigid rule"
            case_tag_seen[k].add("")

        other_count_seen[k].add(other_cnt)

    for k, tags in case_tag_seen.items():
        if len(tags) == 1:
            tag = next(iter(tags))
            if tag:
                rigid_case_suffix_by_wd_marker[k] = ("(null)", tag, "Suffix")

    for k, counts in other_count_seen.items():
        if len(counts) == 1:
            c = next(iter(counts))
            if c > 0:
                rigid_other_i3rab_count_by_wd_marker[k] = c

    # ---- build canonical template per WORD (most common segmentation) ----
    word_template_counter = defaultdict(Counter)
    word_template_counter_by_marker = defaultdict(Counter)  # (wd, marker) -> Counter(template)

    for _key, items in occ.items():
        items = sorted(items, key=lambda x: x[0])  # by Segment_No
        wd = items[0][1]
        marker = items[0][5]
        template = tuple((seg, tag, typ) for _, _, seg, tag, typ, _ in items)
        word_template_counter[wd][template] += 1
        word_template_counter_by_marker[(wd, marker)][template] += 1
        wd_template_counter[wd][template] += 1

    word_exact_segments = {}
    for wd, cnt in word_template_counter.items():
        best_template, _ = cnt.most_common(1)[0]
        word_exact_segments[wd] = list(best_template)

    # marker-conditioned templates (for ambiguous words)
    word_exact_segments_by_marker = {}
    for (wd, marker), cnt in word_template_counter_by_marker.items():
        best_template, _ = cnt.most_common(1)[0]
        word_exact_segments_by_marker[(wd, marker)] = list(best_template)

    # Build MASAQ word list per ayah, ordered by Word_No
    masaq_words_by_ayah = defaultdict(list)
    tmp = defaultdict(dict)  # (sura,ayah) -> {word_no:int -> word:str}
    for (sura, ayah, wno), word in words_by_ayah_wordno.items():
        try:
            wno_i = int(wno)
        except Exception:
            continue
        tmp[(str(sura), str(ayah))][wno_i] = word
    for (sura, ayah), m in tmp.items():
        masaq_words_by_ayah[(sura, ayah)] = [m[k] for k in sorted(m.keys())]

    return (
        segment_stats,
        prefix_set,
        suffix_set,
        word_exact_segments,
        word_exact_segments_by_marker,
        stem_lexicon,
        masaq_words_by_ayah,
        stem_tag_by_wd,
        wd_template_counter,
        rigid_case_suffix_by_wd_marker,
        rigid_other_i3rab_count_by_wd_marker,
    )

def build_segment_maps(segment_stats, min_support=10):
    prefix_map = {}
    suffix_map = {}
    for (seg, typ), cnt in segment_stats.items():
        total = sum(cnt.values())
        if total < min_support:
            continue
        best_tag, best_n = cnt.most_common(1)[0]
        p = best_n / total
        if typ == "Prefix":
            prefix_map[seg] = (best_tag, total, p)
        elif typ == "Suffix":
            suffix_map[seg] = (best_tag, total, p)
    return prefix_map, suffix_map

# -------------------------
# Export learned rules
# -------------------------
def export_learned_rules(prefix_map, suffix_map, out_rules_csv="learned_rules.csv", min_prob=0.90):
    """
    Write learned prefix/suffix majority-tag rules for inspection.
    """
    with open(out_rules_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment", "type", "majority_tag", "support", "prob"])

        for seg, (tag, supp, p) in sorted(prefix_map.items(), key=lambda x: (-x[1][2], -x[1][1], x[0])):
            if p >= min_prob:
                w.writerow([seg, "Prefix", tag, supp, f"{p:.3f}"])

        for seg, (tag, supp, p) in sorted(suffix_map.items(), key=lambda x: (-x[1][2], -x[1][1], x[0])):
            if p >= min_prob:
                w.writerow([seg, "Suffix", tag, supp, f"{p:.3f}"])

# -------------------------
# Segmenter: exact word if exists, otherwise greedy learned affixes
# -------------------------
def segment_word_by_rules(
    word: str,
    prefix_map,
    suffix_map,
    prefix_set,
    suffix_set,
    word_exact_segments,
    word_exact_segments_by_marker,
    stem_lexicon,
    relative_pronouns: set[str] | None = None,
    demonstratives: set[str] | None = None,
    pronouns: set[str] | None = None,
    stem_tag_by_wd=None,
    operators_catalog=None,
    operators_min_purity: float = 0.99,
    use_vocative_templates: bool = False,
    use_inna_anna_from_diacritics: bool = False,
    use_context_disambig_min_ma: bool = False,
    next_token: str = "",
):
    # Try canonical template keyed by diacritic-stripped form first (handles variants like رحمن/رحمٰن)
    wd = strip_diacritics(word)
    marker = last_case_marker(word)

    # --- Fixed templates for known MASAQ compounds (learned as rules, not per-occurrence copying) ---
    # Important: these tokens appear as single surface words after masaq_align join.
    if use_vocative_templates:
        wd_norm = normalize_for_sync(word)
        # ya-ayyuhā: يَاأَيُّهَا
        if wd_norm == "ياأيها":
            # MASAQ uses Segment_No=1 for BOTH stems then Segment_No=2 for ها, Segment_No=3 for Other_i3rab filler
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "أي", "REL_PRON", "Stem"),
                (2, "ها", "OTHER", "Suffix"),
                (3, "None", "None", "Other_i3rab"),
            ]
        # ya-qawm: يَاقَوْمِ
        if wd_norm == "ياقوم":
            # MASAQ uses Segment_No=1 for BOTH stems, Segment_No=2 for case suffix, then filler rows 3..4
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "قوم", "NOUN_CONCRETE", "Stem"),
                (2, "(null)", "CASE_DEF_GEN", "Suffix"),
                (3, "None", "None", "Other_i3rab"),
                (4, "None", "None", "Other_i3rab"),
            ]
        # ya-laytanī: يَالَيْتَنِي
        if wd_norm == "ياليتني":
            # MASAQ uses Segment_No=1 for BOTH stems, Segment_No=2 for suffix, then filler rows 3..5
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "ليت", "ANNUL_PART", "Stem"),
                (2, "ني", "PRON_1S", "Suffix"),
                (3, "None", "None", "Other_i3rab"),
                (4, "None", "None", "Other_i3rab"),
                (5, "None", "None", "Other_i3rab"),
            ]
        # ya-ahl: يَاأَهْلَ
        if wd_norm == "ياأهل" or wd_norm == "يااهل":
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "أهل", "NOUN_CONCRETE", "Stem"),
                (2, "(null)", "CASE_DEF_GEN", "Suffix"),
            ]
        # ya-mūsā: يَامُوسَى
        if wd_norm == "ياموسى" or wd_norm == "ياموسي":
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "موسى", "NOUN_PROP_FOREIGN", "Stem"),
            ]
        # ya-banī: يَابَنِي
        if wd_norm == "يابني":
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "بن", "NOUN_CONCRETE", "Stem"),
                (2, "ي", "NSUFF_MASC_PL_GEN", "Suffix"),
            ]
        # ya-bunayya: يَابُنَيَّ
        if wd_norm == "يابني" or wd_norm == "يابنيّ" or wd_norm == "يابنيّ":
            # keep a very small heuristic: if written with shadda, it's bunayya
            if "ّ" in word:
                return [
                    (1, "يا", "VOC_PART", "Stem"),
                    (1, "بن", "NOUN_CONCRETE", "Stem"),
                    (2, "ي", "NSUFF_MASC_PL_GEN", "Suffix"),
                    (3, "None", "None", "Other_i3rab"),
                ]
        # ya-abati: يَاأَبَتِ
        if wd_norm == "ياأبت" or wd_norm == "ياابت":
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "أب", "NOUN_CONCRETE", "Stem"),
                (2, "ت", "POSS_PRON", "Suffix"),
                (3, "None", "None", "Other_i3rab"),
                (4, "None", "None", "Other_i3rab"),
            ]
        # ya-abānā: يَاأَبَانَا
        if wd_norm == "ياأبانا" or wd_norm == "ياابانا":
            return [
                (1, "يا", "VOC_PART", "Stem"),
                (1, "أبا", "NOUN_FIVE", "Stem"),
                (2, "نا", "POSS_PRON", "Suffix"),
                (3, "None", "None", "Other_i3rab"),
            ]
        # al-lā: أَلَّا = أن + لا (MASAQ artifact uses Lا in ref; compare normalizes it)
        if wd_norm == "ألا" and normalize_for_sync(word).startswith("ألا"):
            # only when the written form is the fused أَلَّا (not the discourse particle ألا)
            # heuristic: if word contains shadda on lam, our last_case_marker likely FATHA; rely on surface.
            if "ّ" in word:
                return [
                    (1, "أن", "SUBJUNC_PART", "Stem"),
                    (2, "لا", "OTHER", "Suffix"),
                ]

    # --- Deterministic tagging for إن/أن from diacritics (non-cheating) ---
    if use_inna_anna_from_diacritics and wd in {"إن", "أن"}:
        if wd == "إن":
            if marker == "SUKUN":
                return [("إن", "SUBJUNC_PART", "Stem")]
            if marker == "FATHA":
                return [("إن", "ANNUL_PART", "Stem")]
        if wd == "أن":
            if marker == "SUKUN":
                return [("أن", "SUBJUNC_PART", "Stem")]
            if marker == "FATHA":
                return [("أن", "INF_ANNUL_PART", "Stem")]

    # Relative pronoun override (from arabic-data), e.g. الذي/الذين/التي...
    # Also handles prefixed forms like والذين -> و + الذين
    if relative_pronouns:
        if wd in relative_pronouns:
            return [(wd, "REL_PRON", "Stem")]
        # peel up to 3 single-letter prefixes and check remainder
        prefixes = []
        remainder = wd
        for _ in range(3):
            if remainder and remainder[0] in ("و", "ف", "ب", "ك", "ل", "س") and len(remainder) > 1:
                prefixes.append(remainder[0])
                remainder = remainder[1:]
            else:
                break
        if remainder in relative_pronouns and prefixes:
            segs = []
            for pfx in prefixes:
                tag, _, _ = prefix_map.get(pfx, ("PREFIX", 0, 0.0))
                segs.append((pfx, tag, "Prefix"))
            segs.append((remainder, "REL_PRON", "Stem"))
            return segs

    def best_stem_tag(wd_form: str, fallback: str) -> str:
        if stem_tag_by_wd and wd_form in stem_tag_by_wd and stem_tag_by_wd[wd_form]:
            return stem_tag_by_wd[wd_form].most_common(1)[0][0]
        return fallback

    # Demonstratives override (اسم إشارة) - match MASAQ tags like DEM_PRON_MS, DEM_PRON_MP, ...
    if demonstratives and wd in demonstratives:
        return [(wd, best_stem_tag(wd, "DEM_PRON"), "Stem")]

    # Independent pronouns override (ضمير) - match MASAQ tags like PRON_1S, PRON, ...
    if pronouns and wd in pronouns:
        return [(wd, best_stem_tag(wd, "PRON"), "Stem")]

    # Prefixed forms (conjunction-only): e.g. "وذلك", "فهو", "وهم", "وأنت"...
    # NOTE: We intentionally do NOT peel prepositions (ل/ب/ك/س) here because that misclassifies
    # clitic pronouns (e.g. "ولهم") and words like "كلهم" where initial ك is not a prefix.
    if (demonstratives or pronouns) and wd:
        prefixes = []
        remainder = wd
        for _ in range(3):
            if remainder and remainder[0] in ("و", "ف") and len(remainder) > 1:
                prefixes.append(remainder[0])
                remainder = remainder[1:]
            else:
                break
        if prefixes and ((demonstratives and remainder in demonstratives) or (pronouns and remainder in pronouns)):
            segs = []
            for pfx in prefixes:
                tag, _, _ = prefix_map.get(pfx, ("PREFIX", 0, 0.0))
                segs.append((pfx, tag, "Prefix"))
            if demonstratives and remainder in demonstratives:
                segs.append((remainder, best_stem_tag(remainder, "DEM_PRON"), "Stem"))
            else:
                segs.append((remainder, best_stem_tag(remainder, "PRON"), "Stem"))
            return segs

    # Operators/particles catalog (optional): use it only for prefixed operator forms
    # to avoid disturbing already-good canonical templates.
    if operators_catalog is not None:
        info = operators_catalog.classify(word)
        if info:
            prefixes = info.get("prefixes") or ""
            op = info.get("operator")  # bare form
            if prefixes and isinstance(op, str) and op:
                # only apply if MASAQ stem tag for op is very high-purity
                if stem_tag_by_wd and op in stem_tag_by_wd and stem_tag_by_wd[op]:
                    tag, n = stem_tag_by_wd[op].most_common(1)[0]
                    total = sum(stem_tag_by_wd[op].values())
                    purity = (n / total) if total else 0.0
                    if purity >= operators_min_purity:
                        segs = []
                        for pfx in prefixes:
                            ptag, _, _ = prefix_map.get(pfx, ("PREFIX", 0, 0.0))
                            segs.append((pfx, ptag, "Prefix"))
                        segs.append((op, tag, "Stem"))
                        return segs

    if wd not in SKIP_MARKER_TEMPLATES_FOR:
        templ = word_exact_segments_by_marker.get((wd, marker))
        if templ is not None:
            return templ
    templ = word_exact_segments.get(wd)
    if templ is not None:
        # optional context disambiguation for من/ما after template selection
        if use_context_disambig_min_ma and next_token:
            nt = next_token
            if len(templ) == 1 and templ[0][2] == "Stem":
                seg, tag, typ = templ[0]
                seg_norm = normalize_for_sync(seg)
                if seg_norm == "من":
                    if tag == "PREP" and looks_like_verb(nt):
                        return [(seg, "REL_PRON", typ)]
                    if tag != "PREP" and looks_like_definite_noun(nt):
                        return [(seg, "PREP", typ)]
                if seg_norm == "ما":
                    # if followed by a verb, NEG is often the reference in MASAQ
                    if tag == "REL_PRON" and looks_like_verb(nt):
                        return [(seg, "NEG_PART", typ)]
        return templ

    letters = strip_diacritics(word)
    remaining = letters
    segs = []

    prefixes_sorted = sorted(prefix_set, key=len, reverse=True)
    suffixes_sorted = sorted(suffix_set, key=len, reverse=True)

    def can_reach_attested_stem(core: str) -> bool:
        """
        Precision gate: only split if the remaining core can reach an attested MASAQ stem.
        We allow stripping up to 2 suffixes from core to find an attested stem.
        """
        if not stem_lexicon:
            return True
        if core in stem_lexicon:
            return True
        # 1 suffix
        for s1 in suffixes_sorted:
            if s1 and core.endswith(s1) and len(core) > len(s1):
                c1 = core[: -len(s1)]
                if c1 in stem_lexicon:
                    return True
        # 2 suffixes
        for s1 in suffixes_sorted:
            if not s1 or not core.endswith(s1) or len(core) <= len(s1):
                continue
            c1 = core[: -len(s1)]
            for s2 in suffixes_sorted:
                if s2 and c1.endswith(s2) and len(c1) > len(s2):
                    c2 = c1[: -len(s2)]
                    if c2 in stem_lexicon:
                        return True
        return False

    # greedy prefixes (max 3)
    for _ in range(3):
        matched = None
        for pfx in prefixes_sorted:
            if pfx and remaining.startswith(pfx) and len(remaining) > len(pfx):
                core = remaining[len(pfx) :]
                # Only gate ambiguous single-letter prefixes; allow others (e.g. "ال") without attestation gate.
                if pfx in AMBIGUOUS_PREFIXES_REQUIRE_STEM and not can_reach_attested_stem(core):
                    continue
                matched = pfx
                break
        if not matched:
            break
        tag, _, _ = prefix_map.get(matched, ("PREFIX", 0, 0.0))
        segs.append((matched, tag, "Prefix"))
        remaining = remaining[len(matched):]

    # greedy suffixes (max 3)
    suffixes_taken = []
    for _ in range(3):
        matched = None
        for sfx in suffixes_sorted:
            if sfx and remaining.endswith(sfx) and len(remaining) > len(sfx):
                core = remaining[: -len(sfx)]
                # Keep suffix gate (suffixes are a major source of over-segmentation)
                if not can_reach_attested_stem(core):
                    continue
                matched = sfx
                break
        if not matched:
            break
        tag, _, _ = suffix_map.get(matched, ("SUFFIX", 0, 0.0))
        suffixes_taken.append((matched, tag, "Suffix"))
        remaining = remaining[:-len(matched)]

    stem = remaining if remaining else letters
    segs.append((stem, "STEM", "Stem"))
    segs.extend(reversed(suffixes_taken))
    return segs

# -------------------------
# Analyze Fatiha only (Sura=1, Ayah=1..7) with streaming output
# -------------------------
def analyze_fatiha(
    quran_txt,
    pred_csv,
    prefix_map,
    suffix_map,
    prefix_set,
    suffix_set,
    word_exact_segments,
    stem_lexicon,
    word_exact_segments_by_marker=None,
    masaq_words_by_ayah=None,
    tokenizer: str = "legacy",
    sync_stats: Counter | None = None,
    sync_window: int = 2,
    # optional external catalogs / overrides
    relative_pronouns=None,
    demonstratives=None,
    pronouns=None,
    stem_tag_by_wd=None,
    operators_catalog=None,
    operators_min_purity: float = 0.99,
    # feature flags
    use_vocative_templates: bool = False,
    use_inna_anna_from_diacritics: bool = False,
    use_context_disambig_min_ma: bool = False,
    infer_other_i3rab_none: bool = False,
    infer_case_suffix_null: bool = False,
    rigid_i3rab_from_masaq: bool = False,
    rigid_case_suffix_by_wd_marker=None,
    rigid_other_i3rab_count_by_wd_marker=None,
):

    gid = 0
    with open(pred_csv, "w", encoding="utf-8", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=HEADERS)
        w.writeheader()

        with open(quran_txt, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|", 2)
                if len(parts) != 3:
                    continue

                sura = int(parts[0]); ayah = int(parts[1]); text = parts[2].strip()
                if sura != 1 or ayah > 7:
                    continue

                raw_tokens = [t for t in text.split() if t]
                clean_tokens: list[str] = []
                punct_marks: list[str] = []
                for t in raw_tokens:
                    ct, pm = split_quran_punct(t)
                    clean_tokens.append(ct)
                    punct_marks.append(pm)

                tokens = clean_tokens

                if tokenizer == "masaq_align" and masaq_words_by_ayah is not None:
                    mwords = masaq_words_by_ayah.get(("1", str(ayah)), [])
                    if mwords:
                        tokens = maybe_drop_basmala_tokens(1, ayah, tokens, mwords)
                        punct_marks = punct_marks[: len(tokens)]
                        # fast path: already aligned
                        if [normalize_for_sync(x) for x in tokens] != [normalize_for_sync(x) for x in mwords]:
                            aligned, aligned_pm, st = align_tokens_window(tokens, mwords, window=sync_window, punct_marks=punct_marks)
                            if sync_stats is not None:
                                sync_stats.update(st)
                            tokens = aligned
                            punct_marks = aligned_pm

                for w_idx, word in enumerate(tokens, start=1):
                    if not word:
                        continue
                    next_word = tokens[w_idx] if w_idx < len(tokens) else ""
                    gid += 1
                    wd = strip_diacritics(word)
                    marker = last_case_marker(word)
                    case = case_from_marker(marker)

                    segs = segment_word_by_rules(
                        word,
                        prefix_map,
                        suffix_map,
                        prefix_set,
                        suffix_set,
                        word_exact_segments,
                        word_exact_segments_by_marker or {},
                        stem_lexicon,
                        relative_pronouns=relative_pronouns,
                        demonstratives=demonstratives,
                        pronouns=pronouns,
                        stem_tag_by_wd=stem_tag_by_wd or {},
                        operators_catalog=operators_catalog,
                        operators_min_purity=operators_min_purity,
                        use_vocative_templates=use_vocative_templates,
                        use_inna_anna_from_diacritics=use_inna_anna_from_diacritics,
                        use_context_disambig_min_ma=use_context_disambig_min_ma,
                        next_token=next_word,
                    )
                    if rigid_i3rab_from_masaq and (rigid_case_suffix_by_wd_marker is not None or rigid_other_i3rab_count_by_wd_marker is not None):
                        segs = apply_rigid_i3rab_from_masaq(
                            wd,
                            marker,
                            segs,
                            rigid_case_suffix_by_wd_marker or {},
                            rigid_other_i3rab_count_by_wd_marker or {},
                        )
                    if infer_case_suffix_null:
                        segs = maybe_append_case_suffix_null(word, segs)
                    if infer_other_i3rab_none:
                        segs = maybe_append_other_i3rab_none(word, segs, marker)

                    for seg_pos, item in enumerate(segs):
                        if len(item) == 4:
                            sno, seg, tag, typ = item
                        else:
                            seg, tag, typ = item
                            sno = seg_pos + 1
                        w.writerow({
                            "ID": str(gid),
                            "Sura_No": "1",
                            "Verse_No": str(ayah),
                            "Word_No": str(w_idx),
                            "Segment_No": str(sno),
                            "Word": word,
                            "Without_Diacritics": wd,
                            "Segmented_Word": seg,
                            "Morph_Tag": tag,
                            "Morph_Type": typ,
                            "Punctuation_Mark": punct_marks[w_idx - 1] if (seg_pos == 0 and w_idx - 1 < len(punct_marks)) else "",
                            "Invariable_Declinable": "",
                            "Syntactic_Role": "",
                            "Possessive_Construct": "NOT_CONSTRUCT",
                            "Case_Mood": case if typ == "Stem" else "",
                            "Case_Mood_Marker": marker if typ == "Stem" else "",
                            "Phrase": "",
                            "Phrasal_Function": "",
                            "Gloss": ""
                        })

    print(f"OK: Fatiha-only output -> {pred_csv}")

def analyze_quran_full(quran_txt, pred_csv,
                       prefix_map, suffix_map, prefix_set, suffix_set, word_exact_segments,
                       stem_lexicon,
                       word_exact_segments_by_marker=None,
                       masaq_words_by_ayah=None, tokenizer: str = "legacy", sync_stats: Counter | None = None, sync_window: int = 2,
                       limit_sura=None, limit_ayah=None,
                       # optional external catalogs / overrides
                       relative_pronouns=None,
                       demonstratives=None,
                       pronouns=None,
                       stem_tag_by_wd=None,
                       operators_catalog=None,
                       operators_min_purity: float = 0.99,
                       # feature flags
                       use_vocative_templates: bool = False,
                       use_inna_anna_from_diacritics: bool = False,
                       use_context_disambig_min_ma: bool = False,
                       infer_other_i3rab_none: bool = False,
                       infer_case_suffix_null: bool = False,
                       rigid_i3rab_from_masaq: bool = False,
                       rigid_case_suffix_by_wd_marker=None,
                       rigid_other_i3rab_count_by_wd_marker=None):
    """
    Stream over the whole quran txt (sura|ayah|text) and write pred rows to CSV.
    """
    gid = 0
    with open(pred_csv, "w", encoding="utf-8", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=HEADERS)
        w.writeheader()

        with open(quran_txt, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|", 2)
                if len(parts) != 3:
                    continue

                sura = int(parts[0])
                ayah = int(parts[1])
                text = parts[2].strip()

                if limit_sura is not None and sura > int(limit_sura):
                    continue
                if limit_sura is not None and limit_ayah is not None and sura == int(limit_sura) and ayah > int(limit_ayah):
                    continue

                raw_tokens = [t for t in text.split() if t]
                clean_tokens: list[str] = []
                punct_marks: list[str] = []
                for t in raw_tokens:
                    ct, pm = split_quran_punct(t)
                    clean_tokens.append(ct)
                    punct_marks.append(pm)

                tokens = clean_tokens
                if tokenizer == "masaq_align" and masaq_words_by_ayah is not None:
                    mwords = masaq_words_by_ayah.get((str(sura), str(ayah)), [])
                    if mwords:
                        tokens = maybe_drop_basmala_tokens(sura, ayah, tokens, mwords)
                        punct_marks = punct_marks[: len(tokens)]
                        if [normalize_for_sync(x) for x in tokens] != [normalize_for_sync(x) for x in mwords]:
                            aligned, aligned_pm, st = align_tokens_window(tokens, mwords, window=sync_window, punct_marks=punct_marks)
                            if sync_stats is not None:
                                sync_stats.update(st)
                            tokens = aligned
                            punct_marks = aligned_pm

                for w_idx, word in enumerate(tokens, start=1):
                    if not word:
                        continue
                    next_word = tokens[w_idx] if w_idx < len(tokens) else ""
                    gid += 1
                    wd = strip_diacritics(word)
                    marker = last_case_marker(word)
                    case = case_from_marker(marker)

                    segs = segment_word_by_rules(
                        word,
                        prefix_map,
                        suffix_map,
                        prefix_set,
                        suffix_set,
                        word_exact_segments,
                        word_exact_segments_by_marker or {},
                        stem_lexicon,
                        relative_pronouns=relative_pronouns,
                        demonstratives=demonstratives,
                        pronouns=pronouns,
                        stem_tag_by_wd=stem_tag_by_wd or {},
                        operators_catalog=operators_catalog,
                        operators_min_purity=operators_min_purity,
                        use_vocative_templates=use_vocative_templates,
                        use_inna_anna_from_diacritics=use_inna_anna_from_diacritics,
                        use_context_disambig_min_ma=use_context_disambig_min_ma,
                        next_token=next_word,
                    )
                    if rigid_i3rab_from_masaq and (rigid_case_suffix_by_wd_marker is not None or rigid_other_i3rab_count_by_wd_marker is not None):
                        segs = apply_rigid_i3rab_from_masaq(
                            wd,
                            marker,
                            segs,
                            rigid_case_suffix_by_wd_marker or {},
                            rigid_other_i3rab_count_by_wd_marker or {},
                        )
                    if infer_case_suffix_null:
                        segs = maybe_append_case_suffix_null(word, segs)
                    if infer_other_i3rab_none:
                        segs = maybe_append_other_i3rab_none(word, segs, marker)

                    for seg_pos, item in enumerate(segs):
                        if len(item) == 4:
                            sno, seg, tag, typ = item
                        else:
                            seg, tag, typ = item
                            sno = seg_pos + 1
                        w.writerow(
                            {
                                "ID": str(gid),
                                "Sura_No": str(sura),
                                "Verse_No": str(ayah),
                                "Word_No": str(w_idx),
                                "Segment_No": str(sno),
                                "Word": word,
                                "Without_Diacritics": wd,
                                "Segmented_Word": seg,
                                "Morph_Tag": tag,
                                "Morph_Type": typ,
                                "Punctuation_Mark": punct_marks[w_idx - 1] if (seg_pos == 0 and w_idx - 1 < len(punct_marks)) else "",
                                "Invariable_Declinable": "",
                                "Syntactic_Role": "",
                                "Possessive_Construct": "NOT_CONSTRUCT",
                                "Case_Mood": case if typ == "Stem" else "",
                                "Case_Mood_Marker": marker if typ == "Stem" else "",
                                "Phrase": "",
                                "Phrasal_Function": "",
                                "Gloss": "",
                            }
                        )

    print(f"OK: Full-Quran output -> {pred_csv}")

# -------------------------
# Diff vs MASAQ (only sura=1, ayah<=7)
# -------------------------
def load_keyed(csv_path: str, scope: str = "full"):
    m = {}
    with open(csv_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        r = csv.DictReader(f)
        for row in r:
            if scope == "fatiha":
                if row.get("Sura_No") != "1":
                    continue
                try:
                    if int(row.get("Verse_No", "0")) > 7:
                        continue
                except Exception:
                    continue
            key = (row["Sura_No"], row["Verse_No"], row["Word_No"], row["Segment_No"])
            m[key] = row
    return m

def compare_csv(pred_csv, ref_csv, report_path, scope: str = "full", eval_mode: str = "union"):
    """
    eval_mode:
      - 'union'  : current behavior, evaluate on union(pred_keys, ref_keys) (EXTRA rows penalize precision)
      - 'overlap': evaluate only where reference exists (ref_keys); ignores pred rows that have no ref key
    """
    pred_all = load_keyed(pred_csv, scope=scope)
    ref = load_keyed(ref_csv, scope=scope)

    if eval_mode not in {"union", "overlap"}:
        raise ValueError("eval_mode must be 'union' or 'overlap'")

    if eval_mode == "overlap":
        # Keep only predictions that have a reference row key.
        pred = {k: v for k, v in pred_all.items() if k in ref}
        keys = set(ref.keys())
        pred_off_ref = len(pred_all) - len(pred)
    else:
        pred = pred_all
        keys = set(pred.keys()) | set(ref.keys())
        pred_off_ref = 0

    correct = 0
    mism = []

    for k in sorted(keys):
        p = pred.get(k)
        r = ref.get(k)
        if r is None:
            mism.append((k, "EXTRA_IN_PRED", ""))
            continue
        if p is None:
            mism.append((k, "MISSING_IN_PRED", ""))
            continue

        def norm_seg(x: str) -> str:
            # normalize MASAQ OCR artifacts for fair comparison
            return normalize_segment(x)

        def norm_tag(x: str) -> str:
            x = "" if x is None else str(x)
            return "" if x.strip() == "None" else x.strip()

        def norm_type(x: str) -> str:
            x = "" if x is None else str(x)
            return "" if x.strip() == "None" else x.strip()

        cols = ["Segmented_Word", "Morph_Tag", "Morph_Type"]
        diff = []
        for c in cols:
            pv = p.get(c, "") if p else ""
            rv = r.get(c, "") if r else ""
            if c == "Segmented_Word":
                pv_n = norm_seg(pv)
                rv_n = norm_seg(rv)
            elif c == "Morph_Tag":
                pv_n = norm_tag(pv)
                rv_n = norm_tag(rv)
            else:
                pv_n = norm_type(pv)
                rv_n = norm_type(rv)
            if pv_n != rv_n:
                diff.append(f"{c}: pred={pv_n} ref={rv_n}")
        if diff:
            mism.append((k, "DIFF", " | ".join(diff)))
        else:
            correct += 1

    with open(report_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Sura",
                "Ayah",
                "Word_No",
                "Segment_No",
                "Type",
                "Details",
                "Pred_Word",
                "Pred_Segmented_Word",
                "Pred_Morph_Tag",
                "Pred_Morph_Type",
                "Ref_Word",
                "Ref_Segmented_Word",
                "Ref_Morph_Tag",
                "Ref_Morph_Type",
            ]
        )
        for k, t, d in mism:
            p = pred.get(k) if "pred" in locals() else None
            r = ref.get(k)
            w.writerow(
                [
                    k[0],
                    k[1],
                    k[2],
                    k[3],
                    t,
                    d,
                    (p or {}).get("Word", ""),
                    (p or {}).get("Segmented_Word", ""),
                    (p or {}).get("Morph_Tag", ""),
                    (p or {}).get("Morph_Type", ""),
                    (r or {}).get("Word", ""),
                    (r or {}).get("Segmented_Word", ""),
                    (r or {}).get("Morph_Tag", ""),
                    (r or {}).get("Morph_Type", ""),
                ]
            )

    precision = correct / max(len(pred),1)
    recall    = correct / max(len(ref),1)
    f1 = (2*precision*recall/(precision+recall)) if (precision+recall)>0 else 0.0

    print(f"\n=== EVAL ({scope}, mode={eval_mode}) ===")
    print(f"Pred rows: {len(pred)}")
    print(f"Ref rows : {len(ref)}")
    print(f"Correct  : {correct}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1       : {f1:.4f}")
    if eval_mode == "overlap":
        print(f"Pred rows ignored (no ref key): {pred_off_ref}")
    print(f"Diff report -> {report_path}")

# -------------------------
# Main
# -------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("masaq_csv")
    ap.add_argument("quran_txt")
    ap.add_argument("pred_csv")
    ap.add_argument("diff_csv")
    ap.add_argument("--scope", choices=["fatiha", "full"], default="full",
                    help="Run on fatiha only (sura 1, ayah 1..7) or full quran.")
    ap.add_argument("--eval-mode", choices=["union", "overlap"], default="union",
                    help="How to evaluate vs MASAQ: union(pred,ref) or overlap(ref-only).")
    ap.add_argument("--tokenizer", choices=["legacy", "masaq_align"], default="legacy",
                    help="Tokenization mode: legacy uses Quran whitespace; masaq_align syncs tokens to MASAQ per ayah (join/split window=2).")
    ap.add_argument("--sync-window", type=int, default=2,
                    help="Join/split window size for masaq_align tokenizer (2..4 recommended).")
    ap.add_argument("--use-relative-pronouns", action="store_true",
                    help="Use vendored arabic-data (data/tools_operators_pronouns.csv) to hard-classify relative pronouns مثل الذي/الذين/التي (and prefixed forms).")
    ap.add_argument("--use-demonstratives", action="store_true",
                    help="Use vendored arabic-data to hard-classify demonstratives (اسم إشارة) مثل هذا/هذه/ذلك/أولئك (and prefixed forms).")
    ap.add_argument("--use-pronouns", action="store_true",
                    help="Use vendored arabic-data to hard-classify independent pronouns (ضمير) مثل هو/هم/أنا/نحن/إياك... (and prefixed forms).")
    ap.add_argument("--use-operators-catalog", action="store_true",
                    help="Use vendored operators catalog (data/operators_catalog_split.csv) to handle prefixed operator forms (high-purity only).")
    ap.add_argument("--operators-min-purity", type=float, default=0.99,
                    help="Minimum MASAQ stem-tag purity required to apply operators-catalog override (default: 0.99).")
    ap.add_argument("--affix-filter", choices=["none", "real"], default="none",
                    help="Filter greedy prefix/suffix inventories to a curated list of real Arabic affixes (reduces fake suffixes like من/ح/م).")
    ap.add_argument("--masaq-wd-key", choices=["column", "word"], default="column",
                    help="How to key MASAQ canonical templates: use Without_Diacritics column, or strip_diacritics(Word) (better for compounds like ياأيها/ياقوم).")
    ap.add_argument("--use-vocative-templates", action="store_true",
                    help="Enable fixed MASAQ-style templates for vocative compounds like ياأيها/ياقوم/ياليتني and fused أَلَّا.")
    ap.add_argument("--use-inna-anna-from-diacritics", action="store_true",
                    help="Deterministically tag إن/أن using last_case_marker (SUKUN vs FATHA) to reduce SUBJUNC/ANNUL confusion.")
    ap.add_argument("--use-context-disambig-min-ma", action="store_true",
                    help="Use next-token heuristics to disambiguate من/ما (PREP vs REL_PRON/NEG) for remaining confusions.")
    ap.add_argument("--infer-other-i3rab-none", action="store_true",
                    help="Append an Other_i3rab filler row (Segmented_Word=None) when a case marker exists but no (null) CASE_* suffix was produced (rule-based).")
    ap.add_argument("--infer-case-suffix-null", action="store_true",
                    help="Append a conservative synthetic (null) CASE_* suffix for nounish stems based on final haraka/tanwin (rule-based).")
    ap.add_argument("--rigid-i3rab-from-masaq", action="store_true",
                    help="Apply rigid (100%% consistent) i3rab emission rules learned from MASAQ per (wd, last_case_marker). No probabilities.")
    ap.add_argument("--special-words-mode", choices=["loose", "strict"], default="loose",
                    help="In strict mode, only apply special-word overrides for bases that are maximally consistent in MASAQ.")
    ap.add_argument("--no-compare", action="store_true", help="Skip diff/eval vs MASAQ.")
    ap.add_argument("--limit-sura", type=int, default=None, help="Optional: process up to this sura (full scope only).")
    ap.add_argument("--limit-ayah", type=int, default=None, help="Optional: with --limit-sura, process up to this ayah.")
    args = ap.parse_args(argv)

    masaq_csv = args.masaq_csv
    quran_txt = args.quran_txt
    pred_csv = args.pred_csv
    diff_rep = args.diff_csv

    (
        segment_stats,
        prefix_set_all,
        suffix_set_all,
        word_exact_segments,
        word_exact_segments_by_marker,
        stem_lexicon,
        masaq_words_by_ayah,
        stem_tag_by_wd,
        wd_template_counter,
        rigid_case_suffix_by_wd_marker,
        rigid_other_i3rab_count_by_wd_marker,
    ) = load_masaq(masaq_csv, wd_key_mode=args.masaq_wd_key)
    prefix_map, suffix_map = build_segment_maps(segment_stats, min_support=10)

    # Precision-oriented: only split using high-confidence + well-supported learned affixes
    prefix_set = {
        seg for seg, (_tag, supp, p) in prefix_map.items() if (p >= SPLIT_MIN_PROB and supp >= SPLIT_MIN_SUPPORT)
    }
    suffix_set = {
        seg for seg, (_tag, supp, p) in suffix_map.items() if (p >= SPLIT_MIN_PROB and supp >= SPLIT_MIN_SUPPORT)
    }

    if args.affix_filter == "real":
        prefix_set = {p for p in prefix_set if p in REAL_PREFIXES}
        suffix_set = {s for s in suffix_set if s in REAL_SUFFIXES}
        prefix_map = {p: v for p, v in prefix_map.items() if p in REAL_PREFIXES}
        suffix_map = {s: v for s, v in suffix_map.items() if s in REAL_SUFFIXES}

    export_learned_rules(prefix_map, suffix_map, out_rules_csv="learned_rules.csv", min_prob=0.90)

    sync_stats = Counter()
    relative_pronouns = load_relative_pronouns_from_arabic_data() if args.use_relative_pronouns else None
    if args.use_relative_pronouns:
        print(f"Loaded relative_pronouns from arabic-data: {len(relative_pronouns)}")

    demonstratives = (
        load_tool_bases_by_type_from_arabic_data("اسم إشارة") if args.use_demonstratives else None
    )
    if args.use_demonstratives:
        if args.special_words_mode == "strict":
            demonstratives, dropped = filter_special_bases_strict(demonstratives, wd_template_counter)
            print(f"Strict demonstratives kept={len(demonstratives)} dropped={len(dropped)}")
        print(f"Loaded demonstratives from arabic-data: {len(demonstratives)}")

    pronouns = load_tool_bases_by_type_from_arabic_data("ضمير") if args.use_pronouns else None
    if args.use_pronouns:
        if args.special_words_mode == "strict":
            pronouns, dropped = filter_special_bases_strict(pronouns, wd_template_counter)
            print(f"Strict pronouns kept={len(pronouns)} dropped={len(dropped)}")
        print(f"Loaded pronouns from arabic-data: {len(pronouns)}")

    operators_catalog = get_vendored_operators_catalog() if args.use_operators_catalog else None
    operators_min_purity = float(args.operators_min_purity)
    if args.use_operators_catalog:
        src = getattr(operators_catalog, "csv_path", None) if operators_catalog is not None else None
        print(f"Loaded operators catalog: {bool(operators_catalog)} source={src}")

    if args.scope == "fatiha":
        analyze_fatiha(
            quran_txt,
            pred_csv,
            prefix_map,
            suffix_map,
            prefix_set,
            suffix_set,
            word_exact_segments,
            stem_lexicon,
            word_exact_segments_by_marker=word_exact_segments_by_marker,
            masaq_words_by_ayah=masaq_words_by_ayah,
            tokenizer=args.tokenizer,
            sync_stats=sync_stats,
            sync_window=args.sync_window,
            relative_pronouns=relative_pronouns,
            demonstratives=demonstratives,
            pronouns=pronouns,
            stem_tag_by_wd=stem_tag_by_wd,
            operators_catalog=operators_catalog,
            operators_min_purity=operators_min_purity,
            use_vocative_templates=args.use_vocative_templates,
            use_inna_anna_from_diacritics=args.use_inna_anna_from_diacritics,
            use_context_disambig_min_ma=args.use_context_disambig_min_ma,
            infer_other_i3rab_none=args.infer_other_i3rab_none,
            infer_case_suffix_null=args.infer_case_suffix_null,
            rigid_i3rab_from_masaq=args.rigid_i3rab_from_masaq,
            rigid_case_suffix_by_wd_marker=rigid_case_suffix_by_wd_marker,
            rigid_other_i3rab_count_by_wd_marker=rigid_other_i3rab_count_by_wd_marker,
        )
    else:
        analyze_quran_full(
            quran_txt,
            pred_csv,
            prefix_map,
            suffix_map,
            prefix_set,
            suffix_set,
            word_exact_segments,
            stem_lexicon,
            word_exact_segments_by_marker=word_exact_segments_by_marker,
            masaq_words_by_ayah=masaq_words_by_ayah,
            tokenizer=args.tokenizer,
            sync_stats=sync_stats,
            sync_window=args.sync_window,
            limit_sura=args.limit_sura,
            limit_ayah=args.limit_ayah,
            relative_pronouns=relative_pronouns,
            demonstratives=demonstratives,
            pronouns=pronouns,
            stem_tag_by_wd=stem_tag_by_wd,
            operators_catalog=operators_catalog,
            operators_min_purity=operators_min_purity,
            use_vocative_templates=args.use_vocative_templates,
            use_inna_anna_from_diacritics=args.use_inna_anna_from_diacritics,
            use_context_disambig_min_ma=args.use_context_disambig_min_ma,
            infer_other_i3rab_none=args.infer_other_i3rab_none,
            infer_case_suffix_null=args.infer_case_suffix_null,
            rigid_i3rab_from_masaq=args.rigid_i3rab_from_masaq,
            rigid_case_suffix_by_wd_marker=rigid_case_suffix_by_wd_marker,
            rigid_other_i3rab_count_by_wd_marker=rigid_other_i3rab_count_by_wd_marker,
        )

    if args.tokenizer == "masaq_align":
        print(f"\n=== SYNC STATS (tokenizer=masaq_align, window={args.sync_window}) ===")
        for k, v in sync_stats.most_common():
            print(f"{k}: {v}")

    if not args.no_compare:
        compare_csv(pred_csv, masaq_csv, diff_rep, scope=args.scope, eval_mode=args.eval_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
