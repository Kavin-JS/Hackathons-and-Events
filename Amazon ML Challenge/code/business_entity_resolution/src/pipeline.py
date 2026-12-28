"""
Optimized and robust entity resolution pipeline using vectorized pandas joins.

Key speed & memory optimizations:
  - Fast single-pass regex normalization with ASCII fast-paths
  - Fast stream reading for TSV and ground truth (seconds instead of minutes)
  - Selective candidate filtering during S2/S3 streaming based on S1 blocking keys
  - Vectorized pandas merge blocking without row-by-row DataFrame iterrows overhead
  - Multi-rule evidence-ranked blocking with country-independent exact keys
  - Stronger compact/token-order/name/address features
  - Fine-grained threshold tuning for entity-level Macro F0.5
  - Full CLI support (--train-sample, --val-frac, --max-cands, --max-tok1)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT       = Path(__file__).resolve().parents[3]
DATA_TRAIN = ROOT / "student_resource" / "dataset" / "train"
DATA_TEST  = ROOT / "student_resource" / "dataset" / "test"
OUTPUT_DIR = ROOT / "output"
SCRATCH    = ROOT / "data" / "_pipeline_scratch"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import macro_f05, tune_threshold

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Hyperparameters ───────────────────────────────────────────────────────────
TRAIN_SAMPLE  = 200_000
VAL_FRAC      = 0.15
MAX_CANDS     = 100     # larger candidate budget to improve blocking recall
MAX_TOK1      = 15
STREAM_CHUNK  = 100_000
FEAT_BATCH    = 25_000
SEED          = 42
S1_TEST_BATCH = 10_000

FEATURE_NAMES = [
    "name_tok_jac", "name_c3_jac", "name_c4_jac", "name_lcp",
    "name_exact", "name_len_r", "name_first_eq", "name_last_eq",
    "name_compact_eq", "name_token_sort_jac",
    "addr_tok_jac", "addr_c3_jac", "addr_exact",
    "addr_num_jac", "addr_len_r", "addr_compact_eq",
    "country_eq", "both_exact",
]

# ═════════════════════════════════════════════════════════════════════════════
# Fast single-pass normalization
# ═════════════════════════════════════════════════════════════════════════════

_LEGAL_DICT = {
    "incorporated": "inc", "corporation": "corp", "corporations": "corp",
    "limited liability company": "llc", "limited liability partnership": "llp",
    "private limited": "pvt ltd", "private ltd": "pvt ltd", "private": "pvt",
    "limited": "ltd", "company": "co", "brothers": "bros", "and": "&",
    "enterprises": "ent", "enterprise": "ent", "trading": "trdg",
    "international": "intl", "national": "natl", "associates": "assoc",
    "services": "svcs", "solutions": "soln", "industries": "ind",
    "group": "grp", "management": "mgmt",
}
_LEGAL_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_LEGAL_DICT.keys(), key=len, reverse=True)) + r")\b",
    re.I,
)

_ADDR_DICT = {
    "street": "st", "road": "rd", "avenue": "ave", "boulevard": "blvd",
    "drive": "dr", "court": "ct", "circle": "cir", "lane": "ln",
    "place": "pl", "suite": "ste", "apartment": "apt", "building": "bldg",
    "north": "n", "south": "s", "east": "e", "west": "w",
    "northeast": "ne", "northwest": "nw", "southeast": "se", "southwest": "sw",
    "highway": "hwy", "freeway": "fwy", "parkway": "pkwy", "nagar": "ngr",
    "colony": "col", "sector": "sec",
}
_ADDR_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_ADDR_DICT.keys(), key=len, reverse=True)) + r")\b",
    re.I,
)
_PUNC = re.compile(r"[^\w\s&]")


def _to_ascii(t: str) -> str:
    n = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
    return n if n.strip() else t


def _clean_norm_name(s: str) -> str:
    if not s:
        return ""
    if not s.isascii():
        s = _to_ascii(s)
    t = _PUNC.sub(" ", s.lower())
    t = _LEGAL_RE.sub(lambda m: _LEGAL_DICT[m.group(0).lower()], t)
    return " ".join(t.split())


def _clean_norm_addr(s: str) -> str:
    if not s:
        return ""
    if not s.isascii():
        s = _to_ascii(s)
    t = _PUNC.sub(" ", s.lower())
    t = _ADDR_RE.sub(lambda m: _ADDR_DICT[m.group(0).lower()], t)
    return " ".join(t.split())


def vec_norm_name(series: pd.Series) -> pd.Series:
    vals = series.fillna("").astype(str).tolist()
    return pd.Series([_clean_norm_name(x) for x in vals], index=series.index)


def vec_norm_addr(series: pd.Series) -> pd.Series:
    vals = series.fillna("").astype(str).tolist()
    return pd.Series([_clean_norm_addr(x) for x in vals], index=series.index)


def tok1(s: str) -> str:
    toks = s.split()
    return toks[0] if toks else ""


def tok2(s: str) -> str:
    toks = s.split()
    return " ".join(toks[:2]) if len(toks) >= 2 else ""


def compact(s: str) -> str:
    """Alphanumeric-only representation, useful when spacing/punctuation differs."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def char_ngrams(s: str, n: int) -> str:
    """Stable first/last character blocking key; avoids huge fuzzy joins."""
    if len(s) < n:
        return ""
    return s[:n]


def token_sort(s: str) -> str:
    return " ".join(sorted(s.split()))


def add_block_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["name_compact"] = df["norm_name"].map(compact)
    df["addr_compact"] = df["norm_addr"].map(compact)
    df["name_c3"] = df["norm_name"].map(lambda x: char_ngrams(x, 3))
    df["name_c4"] = df["norm_name"].map(lambda x: char_ngrams(x, 4))
    df["name_sorted"] = df["norm_name"].map(token_sort)
    df["addr_c4"] = df["norm_addr"].map(lambda x: char_ngrams(x, 4))
    df["addr_num"] = df["norm_addr"].map(lambda x: (re.findall(r"\d+", x) or [""])[0])
    return df


# ═════════════════════════════════════════════════════════════════════════════
# Vectorized Blocking via Pandas Merges
# ═════════════════════════════════════════════════════════════════════════════

def block_by_join(
    s1: pd.DataFrame,
    s23: pd.DataFrame,
    max_cands: int = MAX_CANDS,
    max_tok1: int = MAX_TOK1,
) -> Dict[str, Set[str]]:
    """
    Multi-pass blocking with evidence accumulation.

    Unlike the previous first-match-wins logic, every blocking rule contributes
    evidence before the final candidate cap is applied. This reduces the chance
    that a true match is discarded simply because an earlier broad blocking rule
    filled the candidate budget.
    """
    if "name_compact" not in s1.columns:
        s1 = add_block_key_columns(s1)
    if "name_compact" not in s23.columns:
        s23 = add_block_key_columns(s23)

    cands: Dict[str, Set[str]] = {eid: set() for eid in s1["entity_id"]}
    evidence: Dict[str, Dict[str, int]] = {eid: {} for eid in s1["entity_id"]}

    def merge_pass(cols: List[str], bonus: int, country: bool = True,
                   row_cap: Optional[int] = None) -> None:
        a = s1[s1[cols[0]] != ""]
        b = s23[s23[cols[0]] != ""]
        if a.empty or b.empty:
            return
        keys = list(cols)
        if not country:
            keys = [cols[0]]
            # Country-independent joins are powerful but can explode on generic
            # names/addresses. Only join reasonably selective keys.
            a_counts = a[keys[0]].value_counts()
            b_counts = b[keys[0]].value_counts()
            safe = set(a_counts[a_counts <= 200].index) & set(b_counts[b_counts <= 200].index)
            if not safe:
                return
            a = a[a[keys[0]].isin(safe)]
            b = b[b[keys[0]].isin(safe)]
            if a.empty or b.empty:
                return
        m = pd.merge(
            a[["entity_id"] + keys],
            b[["entity_id"] + keys],
            on=keys,
            suffixes=("_1", "_23"),
        )
        counts: Dict[str, int] = {}
        for sid, cid in zip(m["entity_id_1"], m["entity_id_23"]):
            if row_cap is not None:
                n = counts.get(sid, 0)
                if n >= row_cap and cid not in evidence[sid]:
                    continue
                counts[sid] = n + (0 if cid in evidence[sid] else 1)
            d = evidence[sid]
            d[cid] = d.get(cid, 0) + bonus

    # Strong, highly selective keys first.
    merge_pass(["norm_name", "country"], 8, True)
    merge_pass(["norm_addr", "country"], 6, True)
    merge_pass(["name_compact", "country"], 7, True)
    merge_pass(["addr_compact", "country"], 5, True)
    merge_pass(["addr_num", "country"], 2, True, row_cap=max(15, max_cands // 2))
    merge_pass(["name_sorted", "country"], 5, True)
    merge_pass(["addr_num", "country"], 2, True, row_cap=max(15, max_cands // 2))
    merge_pass(["tok2_name", "country"], 4, True)
    merge_pass(["name_c4", "country"], 3, True, row_cap=max(30, max_cands * 2))
    merge_pass(["name_c3", "country"], 2, True, row_cap=max(40, max_cands * 3))

    # Country-independent exact/near-exact keys catch missing or inconsistent
    # country labels without opening broad all-pairs joins.
    merge_pass(["norm_name"], 7, False)
    merge_pass(["name_compact"], 6, False)
    merge_pass(["name_sorted"], 5, False)
    merge_pass(["norm_addr"], 5, False)
    merge_pass(["addr_compact"], 4, False)

    # Token-first blocking is intentionally capped because common first names
    # can create very large joins.
    sparse = s1[s1["tok1_name"] != ""]
    b = s23[s23["tok1_name"] != ""]
    if not sparse.empty and not b.empty:
        m = pd.merge(
            sparse[["entity_id", "tok1_name", "country"]],
            b[["entity_id", "tok1_name", "country"]],
            on=["tok1_name", "country"],
            suffixes=("_1", "_23"),
        )
        counts: Dict[str, int] = {}
        for sid, cid in zip(m["entity_id_1"], m["entity_id_23"]):
            n = counts.get(sid, 0)
            if n >= max_tok1:
                continue
            d = evidence[sid]
            if cid not in d:
                d[cid] = 1
                counts[sid] = n + 1

    # Rank by independent blocking evidence, then deterministic ID.
    for sid, scores in evidence.items():
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        cands[sid] = {cid for cid, _ in ranked[:max_cands]}

    return cands


# ═════════════════════════════════════════════════════════════════════════════
# Feature engineering
# ═════════════════════════════════════════════════════════════════════════════

def _jac(a: frozenset, b: frozenset) -> float:
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return len(a & b) / len(a | b)


def _tok_jac(a: str, b: str) -> float:
    return _jac(frozenset(a.split()), frozenset(b.split()))


def _char_jac(a: str, b: str, n: int) -> float:
    if len(a) < n or len(b) < n: return 0.0
    sa = frozenset(a[i:i+n] for i in range(len(a)-n+1))
    sb = frozenset(b[i:i+n] for i in range(len(b)-n+1))
    return _jac(sa, sb)


def _lcp(a: str, b: str) -> float:
    if not a or not b: return 0.0
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]: i += 1
    return i / max(len(a), len(b))


def featurize(nn1: str, na1: str, c1: str, on1: str, oa1: str,
              nn2: str, na2: str, c2: str, on2: str, oa2: str) -> List[float]:
    """Pairwise features emphasizing entity-name and address consistency."""
    t1 = nn1.split()
    t2 = nn2.split()
    ne = float(nn1 == nn2 and bool(nn1))
    ae = float(na1 == na2 and bool(na1))
    compact_n1, compact_n2 = compact(nn1), compact(nn2)
    compact_a1, compact_a2 = compact(na1), compact(na2)
    sorted_n1, sorted_n2 = token_sort(nn1), token_sort(nn2)
    return [
        _tok_jac(nn1, nn2),
        _char_jac(nn1, nn2, 3),
        _char_jac(nn1, nn2, 4),
        _lcp(nn1, nn2),
        ne,
        (min(len(nn1), len(nn2)) / max(len(nn1), len(nn2))) if nn1 and nn2 else 0.0,
        float(bool(t1) and bool(t2) and t1[0] == t2[0]),
        float(bool(t1) and bool(t2) and t1[-1] == t2[-1]),
        float(bool(compact_n1) and compact_n1 == compact_n2),
        _tok_jac(sorted_n1, sorted_n2),
        _tok_jac(na1, na2),
        _char_jac(na1, na2, 3),
        ae,
        _jac(frozenset(re.findall(r"\d+", oa1)), frozenset(re.findall(r"\d+", oa2))),
        (min(len(na1), len(na2)) / max(len(na1), len(na2))) if na1 and na2 else 0.0,
        float(bool(compact_a1) and compact_a1 == compact_a2),
        float(c1 == c2 and bool(c1) and bool(c2)),
        float(ne and ae),
    ]


RecordLookup = Dict[str, Tuple]  # eid → (norm_name, norm_addr, country, orig_name, orig_addr)


def df_to_lookup(df: pd.DataFrame) -> RecordLookup:
    """Fast conversion of DataFrame to lookup dict without iterrows."""
    return {
        eid: (norm_n, norm_a, cty, b_name, b_addr)
        for eid, norm_n, norm_a, cty, b_name, b_addr in zip(
            df["entity_id"], df["norm_name"], df["norm_addr"],
            df["country"], df["business_name"], df["business_address"]
        )
    }


def compute_features(
    pairs: List[Tuple[str, str]],
    lk1: RecordLookup,
    lk23: RecordLookup,
) -> np.ndarray:
    rows = []
    for s1_id, s23_id in pairs:
        r1 = lk1.get(s1_id)
        r23 = lk23.get(s23_id)
        if r1 is None or r23 is None:
            rows.append([0.0] * len(FEATURE_NAMES))
        else:
            rows.append(featurize(*r1, *r23))
    return np.array(rows, dtype=np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def load_gt(path: Path) -> Dict[str, Set[str]]:
    """Fast ground truth loader using standard file streaming."""
    gt_map: Dict[str, Set[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        for i, line in enumerate(f):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            s1_id = parts[0]
            ids = parts[1] if len(parts) > 1 else ""
            gt_map[s1_id] = set(ids.split(",")) if ids else set()
            if (i + 1) % 500_000 == 0:
                log.info("  Loaded %d GT records...", i + 1)
    log.info("  Total ground truth S1 records: %d", len(gt_map))
    return gt_map


def recall_at_k(cands: Dict[str, Set[str]], gt: Dict[str, Set[str]]) -> float:
    total = hit = 0
    for s1_id, actual in gt.items():
        if not actual: continue
        total += len(actual)
        hit   += len(actual & cands.get(s1_id, set()))
    return hit / max(total, 1)


# ═════════════════════════════════════════════════════════════════════════════
# Checkpoint / resume helpers (used by the batched test-inference stage)
# ═════════════════════════════════════════════════════════════════════════════

def _count_data_rows(path: Path) -> int:
    """Fast newline-count of a TSV's data rows (excludes header). Pure I/O,
    no parsing — safe/cheap to run once even on multi-million-row files."""
    n_newlines = 0
    last_byte = b""
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            n_newlines += buf.count(b"\n")
            last_byte = buf[-1:]
    if last_byte and last_byte != b"\n":
        n_newlines += 1  # final line has content but no trailing newline
    return max(n_newlines - 1, 0)  # subtract the header line


def _write_checkpoint_atomic(path: Path, state: dict) -> None:
    """Write a JSON checkpoint atomically (tmp file + fsync + os.replace) so a
    crash mid-write never leaves a corrupt or half-written checkpoint on disk."""
    tmp_path = path.parent / (path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _load_checkpoint(path: Path) -> Optional[dict]:
    """Load a checkpoint JSON if present and readable; returns None (and logs
    a warning) if it is missing or corrupt, so callers always restart cleanly."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        log.warning("  Checkpoint file at %s is unreadable/corrupt — ignoring it "
                     "and restarting the test stage from scratch.", path)
        return None



def _update_evidence_from_merge(
    evidence: Dict[str, Dict[str, int]],
    m: pd.DataFrame,
    bonus: int,
    row_cap: Optional[int],
) -> None:
    """Update candidate evidence from one bounded merge result."""
    if m.empty:
        return
    counts: Dict[str, int] = {}
    for sid, cid in zip(m["entity_id_1"].tolist(), m["entity_id_23"].tolist()):
        d = evidence.get(sid)
        if d is None:
            continue
        if row_cap is not None:
            n = counts.get(sid, 0)
            if n >= row_cap and cid not in d:
                continue
            if cid not in d:
                counts[sid] = n + 1
        d[cid] = d.get(cid, 0) + bonus


def _stream_block_one_set(
    s1: pd.DataFrame,
    paths: List[Path],
    max_cands: int,
    max_tok1: int,
    label: str,
) -> Dict[str, Set[str]]:
    """Memory-safe blocking: stream S2/S3 and never materialize the 7M+ row pool.

    Each source chunk is merged against S1 using bounded/selective blocking keys.
    Broad character-prefix joins are frequency-limited before the merge, which
    prevents pandas from creating multi-GB Cartesian intermediates.
    """
    if "name_compact" not in s1.columns:
        s1 = add_block_key_columns(s1)

    evidence: Dict[str, Dict[str, int]] = {eid: {} for eid in s1["entity_id"]}

    # Keep the strong exact rules unrestricted. Bound broader rules by key
    # frequency on BOTH sides before merging.
    rules = [
        (["norm_name", "country"], 10, None, 1000),
        (["norm_addr", "country"], 8, None, 1000),
        (["name_compact", "country"], 8, None, 1000),
        (["addr_compact", "country"], 6, None, 1000),
        (["name_sorted", "country"], 5, 50, 100),
        (["tok2_name", "country"], 4, max_tok1, 80),
        (["addr_num", "country"], 2, max(15, max_cands // 2), 60),
        (["name_c4", "country"], 3, max(30, max_cands * 2), 50),
        (["name_c3", "country"], 2, max(40, max_cands * 3), 40),
    ]

    # Country-independent exact rules are only used for values that are not
    # common; this catches country-label corruption without broad joins.
    no_country_rules = [
        (["norm_name"], 7, None, 100),
        (["name_compact"], 6, None, 100),
        (["name_sorted"], 5, 50, 60),
        (["norm_addr"], 5, None, 100),
        (["addr_compact"], 4, None, 100),
    ]

    def run_rule(chunk: pd.DataFrame, cols: List[str], bonus: int,
                 row_cap: Optional[int], freq_cap: int, country: bool) -> None:
        key = cols[0]
        if country:
            a = s1[s1[key] != ""][ ["entity_id"] + cols ]
            b = chunk[chunk[key] != ""][ ["entity_id"] + cols ]
            if a.empty or b.empty:
                return
            # Prevent many-to-many explosions for broad keys. Exact rules get a
            # high cap; fuzzy prefix rules get a tighter cap.
            key_counts_a = a.groupby(cols, sort=False).size().rename("_na").reset_index()
            key_counts_b = b.groupby(cols, sort=False).size().rename("_nb").reset_index()
            safe = key_counts_a.merge(key_counts_b, on=cols, how="inner")
            safe = safe[(safe["_na"] <= freq_cap) & (safe["_nb"] <= freq_cap)]
            if safe.empty:
                return
            a = a.merge(safe[cols], on=cols, how="inner")
            b = b.merge(safe[cols], on=cols, how="inner")
            m = pd.merge(a, b, on=cols, suffixes=("_1", "_23"))
            _update_evidence_from_merge(evidence, m, bonus, row_cap)
        else:
            a = s1[s1[key] != ""][ ["entity_id", key] ]
            b = chunk[chunk[key] != ""][ ["entity_id", key] ]
            if a.empty or b.empty:
                return
            ca = a[key].value_counts()
            cb = b[key].value_counts()
            safe = set(ca[ca <= freq_cap].index) & set(cb[cb <= freq_cap].index)
            if not safe:
                return
            a = a[a[key].isin(safe)]
            b = b[b[key].isin(safe)]
            m = pd.merge(a, b, on=[key], suffixes=("_1", "_23"))
            _update_evidence_from_merge(evidence, m, bonus, row_cap)

    total_chunks = 0
    t0 = time.time()
    for path in paths:
        log.info("  [%s] streaming %s for memory-safe blocking", label, path.name)
        for chunk in pd.read_csv(path, sep="\t", dtype=str, chunksize=STREAM_CHUNK):
            total_chunks += 1
            chunk = chunk.fillna("")
            chunk["norm_name"] = vec_norm_name(chunk["business_name"])
            chunk["norm_addr"] = vec_norm_addr(chunk["business_address"])
            chunk["tok1_name"] = chunk["norm_name"].apply(tok1)
            chunk["tok2_name"] = chunk["norm_name"].apply(tok2)
            chunk = add_block_key_columns(chunk)

            for cols, bonus, row_cap, freq_cap in rules:
                run_rule(chunk, cols, bonus, row_cap, freq_cap, True)
            for cols, bonus, row_cap, freq_cap in no_country_rules:
                run_rule(chunk, cols, bonus, row_cap, freq_cap, False)
            del chunk
            if total_chunks % 3 == 0:
                log.info("    [%s] %d chunks processed (%.1fs)", label, total_chunks, time.time() - t0)
            gc.collect()

    cands: Dict[str, Set[str]] = {}
    for sid, scores in evidence.items():
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        cands[sid] = {cid for cid, _ in ranked[:max_cands]}
    total = sum(len(v) for v in cands.values())
    log.info("  [%s] memory-safe blocking complete: %d entities, %d candidate pairs", label, len(cands), total)
    return cands

# ═════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    train_sample: int = TRAIN_SAMPLE,
    val_frac: float = VAL_FRAC,
    max_cands: int = MAX_CANDS,
    max_tok1: int = MAX_TOK1,
):
    OUTPUT_DIR.mkdir(exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)

    # ── 1. Load GT ─────────────────────────────────────────────────────────
    log.info("=== 1/7: Loading ground truth ===")
    t0 = time.time()
    gt_map = load_gt(DATA_TRAIN / "train_ground_truth.tsv")
    all_s1_ids = list(gt_map.keys())
    log.info("  Loaded %d S1 entities in %.1fs", len(all_s1_ids), time.time() - t0)

    # ── 2. Sample Train / Val S1 ───────────────────────────────────────────
    log.info("=== 2/7: Sampling S1 entities ===")
    sample_n  = min(train_sample, len(all_s1_ids))
    sampled   = set(random.sample(all_s1_ids, sample_n))
    val_n     = int(sample_n * val_frac)
    val_ids   = set(random.sample(sorted(sampled), val_n))
    tr_ids    = sampled - val_ids
    log.info("  Sample size: %d total (%d train, %d val)", sample_n, len(tr_ids), len(val_ids))

    # ── 3. Load & preprocess sample S1 ─────────────────────────────────────
    log.info("=== 3/7: Loading and preprocessing sample S1 ===")
    t0 = time.time()
    tr_s1_chunks = []
    chunk_idx = 0
    for chunk in pd.read_csv(DATA_TRAIN / "train_source1.tsv", sep="\t", dtype=str, chunksize=STREAM_CHUNK):
        chunk = chunk.fillna("")
        sub = chunk[chunk["entity_id"].isin(sampled)].copy()
        if not sub.empty:
            sub["norm_name"] = vec_norm_name(sub["business_name"])
            sub["norm_addr"] = vec_norm_addr(sub["business_address"])
            sub["tok1_name"] = sub["norm_name"].apply(tok1)
            sub["tok2_name"] = sub["norm_name"].apply(tok2)
            tr_s1_chunks.append(sub[["entity_id", "country", "business_name", "business_address",
                                     "norm_name", "norm_addr", "tok1_name", "tok2_name"]])
        chunk_idx += 1
        if chunk_idx % 3 == 0:
            log.info("  Processed %d train_source1 chunks...", chunk_idx)

    sample_s1 = pd.concat(tr_s1_chunks, ignore_index=True)
    del tr_s1_chunks
    gc.collect()
    log.info("  Preprocessed %d sample S1 records in %.1fs", len(sample_s1), time.time() - t0)

    tr_s1  = sample_s1[sample_s1["entity_id"].isin(tr_ids)].reset_index(drop=True)
    val_s1 = sample_s1[sample_s1["entity_id"].isin(val_ids)].reset_index(drop=True)

    # Collect blocking keys for fast filtering of train S2/S3
    sample_s1 = add_block_key_columns(sample_s1)
    s1_countries = set(sample_s1["country"])
    s1_names     = set(sample_s1["norm_name"]) - {""}
    s1_name_compact = set(sample_s1["name_compact"]) - {""}
    s1_name_sorted = set(sample_s1["name_sorted"]) - {""}
    s1_name_c3    = set(sample_s1["name_c3"]) - {""}
    s1_name_c4    = set(sample_s1["name_c4"]) - {""}
    s1_tok2      = set(sample_s1["tok2_name"]) - {""}
    s1_tok1      = set(sample_s1["tok1_name"]) - {""}
    s1_addrs     = set(sample_s1["norm_addr"]) - {""}
    s1_addr_compact = set(sample_s1["addr_compact"]) - {""}
    s1_pos_ids   = {cid for s1_id in sampled for cid in gt_map.get(s1_id, set())}
    del sample_s1
    gc.collect()

    # ── 4/5. Memory-safe train/validation blocking ───────────────────────
    # Do NOT build a multi-million-row tr_s23 DataFrame. On an 8 GB machine
    # that leaves too little headroom for pandas merge intermediates and caused
    # the OS to SIGKILL Python. Instead S2/S3 are streamed directly into the
    # blocking stage, then only the final candidate IDs are loaded for features.
    log.info("=== 4/7: Memory-safe streaming train S2/S3 ===")
    train_paths = [DATA_TRAIN / "train_source2.tsv", DATA_TRAIN / "train_source3.tsv"]
    t0 = time.time()
    combined_s1 = pd.concat([tr_s1, val_s1], ignore_index=True)
    all_cands = _stream_block_one_set(combined_s1, train_paths, max_cands, max_tok1, "TRAIN+VAL")
    del combined_s1
    gc.collect()
    tr_cands = {sid: all_cands.get(sid, set()) for sid in tr_s1["entity_id"]}
    val_cands = {sid: all_cands.get(sid, set()) for sid in val_s1["entity_id"]}
    del all_cands
    tr_gt  = {k: gt_map[k] for k in tr_ids  if k in gt_map}
    val_gt = {k: gt_map[k] for k in val_ids if k in gt_map}
    tr_rec  = recall_at_k(tr_cands,  tr_gt)
    val_rec = recall_at_k(val_cands, val_gt)
    log.info("=== 5/7: Blocking train and validation sets ===")
    log.info("  Train blocking recall @ %d: %.4f", max_cands, tr_rec)
    log.info("  Val   blocking recall @ %d: %.4f", max_cands, val_rec)
    log.info("  Memory-safe blocking elapsed: %.1fs", time.time() - t0)

    # ── 6. Feature computation & Model training ───────────────────────────
    log.info("=== 6/7: Feature extraction and model training ===")
    s1_lk: RecordLookup = df_to_lookup(pd.concat([tr_s1, val_s1], ignore_index=True))

    needed_s23: Set[str] = set()
    for v in tr_cands.values():  needed_s23.update(v)
    for v in val_cands.values(): needed_s23.update(v)
    for s1_id in sampled:        needed_s23.update(gt_map.get(s1_id, set()))

    # Reload only the S2/S3 records actually needed by the candidate sets.
    # This keeps the feature lookup small instead of retaining the full 7M+
    # row candidate pool in RAM.
    s23_lk: RecordLookup = {}
    needed_n = len(needed_s23)
    log.info("  Reloading only %d required S2/S3 records for feature lookup...", needed_n)
    for path in train_paths:
        for chunk in pd.read_csv(path, sep="\t", dtype=str, chunksize=STREAM_CHUNK):
            chunk = chunk.fillna("")
            sub = chunk[chunk["entity_id"].isin(needed_s23)]
            if sub.empty:
                continue
            nn = vec_norm_name(sub["business_name"])
            na = vec_norm_addr(sub["business_address"])
            for eid, norm_n, norm_a, cty, b_name, b_addr in zip(
                sub["entity_id"].tolist(), nn.tolist(), na.tolist(),
                sub["country"].tolist(), sub["business_name"].tolist(),
                sub["business_address"].tolist()
            ):
                s23_lk[eid] = (norm_n, norm_a, cty, b_name, b_addr)
            del sub, nn, na, chunk
            gc.collect()
    del needed_s23
    gc.collect()
    log.info("  Loaded %d / %d required S2/S3 records", len(s23_lk), needed_n)

    tr_pairs: List[Tuple] = []
    tr_labels: List[int]  = []
    for s1_id, cset in tr_cands.items():
        pos = gt_map.get(s1_id, set())
        for cid in cset:
            tr_pairs.append((s1_id, cid))
            tr_labels.append(1 if cid in pos else 0)
        for pos_id in pos:
            if pos_id not in cset and pos_id in s23_lk:
                tr_pairs.append((s1_id, pos_id))
                tr_labels.append(1)

    y_tr = np.array(tr_labels, dtype=np.int32)
    log.info("  Generated %d training pairs (%d positive, %.1f%%)",
             len(y_tr), y_tr.sum(), 100 * y_tr.sum() / max(len(y_tr), 1))

    log.info("  Computing training features...")
    X_tr_parts = []
    for start in range(0, len(tr_pairs), FEAT_BATCH):
        X_tr_parts.append(compute_features(tr_pairs[start:start+FEAT_BATCH], s1_lk, s23_lk))
    X_tr = np.vstack(X_tr_parts)
    del X_tr_parts, tr_pairs, tr_labels
    gc.collect()

    log.info("  Training HistGradientBoostingClassifier...")
    clf = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.05, max_depth=8, min_samples_leaf=15,
        class_weight="balanced", random_state=SEED, n_iter_no_change=30,
        validation_fraction=0.05,
    )
    clf.fit(X_tr, y_tr)
    log.info("  Classifier fitted (%d trees)", clf.n_iter_)
    del X_tr, y_tr
    gc.collect()

    # Threshold tuning
    log.info("  Tuning decision threshold on validation set...")
    val_pairs = [(s1_id, cid) for s1_id, cset in val_cands.items() for cid in cset]
    X_val_parts = []
    for start in range(0, len(val_pairs), FEAT_BATCH):
        X_val_parts.append(compute_features(val_pairs[start:start+FEAT_BATCH], s1_lk, s23_lk))
    X_val = np.vstack(X_val_parts) if X_val_parts else np.zeros((0, len(FEATURE_NAMES)))
    del X_val_parts

    val_sc = clf.predict_proba(X_val)[:, 1] if len(X_val) else np.array([])
    del X_val

    best_t = tune_threshold(val_pairs, val_sc, val_gt)

    pred_map: Dict[str, Set[str]] = {}
    for (s1_id, cid), sc in zip(val_pairs, val_sc):
        if sc >= best_t:
            pred_map.setdefault(s1_id, set()).add(cid)
    for s1_id in val_ids:
        pred_map.setdefault(s1_id, set())
    val_f05 = macro_f05(pred_map, val_gt)
    log.info("  Optimal threshold: %.3f (Validation Macro F0.5 = %.4f)", best_t, val_f05)

    del val_pairs, val_sc, pred_map, s1_lk, s23_lk, tr_s1, val_s1, tr_cands, val_cands, gt_map
    gc.collect()

    # ── 7. Preprocess Test, Score, and Output (batched / streaming, resumable) ─
    #
    # Memory-safety strategy: test Source 1 (~1.7M rows) is streamed and
    # processed in outer batches of S1_TEST_BATCH entities. For each S1
    # batch we build blocking keys scoped to just that batch, stream
    # test_source2.tsv / test_source3.tsv (STREAM_CHUNK rows at a time) and
    # keep only the S2/S3 rows that could plausibly match this batch. This
    # avoids ever materializing the full filtered S2/S3 DataFrame or a
    # single all-pairs candidate list. Candidate generation, feature
    # computation, scoring, and output writing all happen per batch (and
    # per FEAT_BATCH sub-batch within scoring), with results streamed
    # directly to disk so nothing about the full test set is retained
    # across batches.
    #
    # Crash/resume strategy: after every fully-completed batch, both output
    # files are flushed + fsync'd and a checkpoint JSON (byte offsets +
    # cumulative counters) is written atomically (tmp file + os.replace).
    # On restart, the checkpoint's offsets are used to truncate both output
    # files back to the last confirmed-good state (discarding any
    # partially-written batch), and processing resumes at the next
    # unprocessed S1 row — so a shutdown mid-batch causes only that one
    # batch to be safely rerun, a fully-completed batch is never redone,
    # and no row is ever duplicated in the outputs.
    log.info("=== 7/7: Scoring test set and generating submissions (batched, resumable) ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    matching_path   = OUTPUT_DIR / "matching_results.tsv"
    cand_path       = OUTPUT_DIR / "candidate_pairs.tsv"
    checkpoint_path = SCRATCH / "test_stage_checkpoint.json"

    s23_cols = ["entity_id", "country", "business_name", "business_address",
                "norm_name", "norm_addr", "tok1_name", "tok2_name"]

    total_test_s1_rows = _count_data_rows(DATA_TEST / "test_source1.tsv")
    log.info("  Total test S1 rows to process: %d", total_test_s1_rows)

    ckpt = _load_checkpoint(checkpoint_path)
    resume_valid = (
        ckpt is not None
        and ckpt.get("s1_test_batch") == S1_TEST_BATCH
        and ckpt.get("max_cands") == max_cands
        and ckpt.get("max_tok1") == max_tok1
        and ckpt.get("total_test_s1_rows") == total_test_s1_rows
    )
    if ckpt is not None and not resume_valid:
        log.warning("  Checkpoint found but run parameters/input differ from it — "
                     "restarting the test stage from scratch (old checkpoint discarded).")

    if resume_valid and ckpt.get("completed"):
        batch_num        = ckpt["batch_num"]
        total_s1         = ckpt["rows_completed"]
        total_matched    = ckpt["total_matched"]
        total_cand_pairs = ckpt["total_cand_pairs"]
        log.info("  Test stage already fully completed in a previous run "
                 "(%d / %d rows) — skipping recomputation.", total_s1, total_test_s1_rows)

    else:
        if resume_valid and ckpt.get("rows_completed", 0) > 0:
            batch_num        = ckpt["batch_num"]
            rows_completed   = ckpt["rows_completed"]
            total_matched    = ckpt["total_matched"]
            total_cand_pairs = ckpt["total_cand_pairs"]
            elapsed_before   = ckpt.get("elapsed_seconds", 0.0)
            matching_offset  = ckpt["matching_offset"]
            cand_offset      = ckpt["cand_offset"]
            log.info("  Resuming test stage after batch %d — %d / %d S1 rows already "
                     "completed (%.1f%%).", batch_num, rows_completed, total_test_s1_rows,
                     100 * rows_completed / max(total_test_s1_rows, 1))
            mf = open(matching_path, "r+", encoding="utf-8", newline="")
            cf = open(cand_path, "r+", encoding="utf-8", newline="")
            # Discard any bytes written after the last confirmed checkpoint: this
            # safely rewinds a batch that was interrupted mid-write, without
            # touching any fully-completed prior batch's rows.
            mf.seek(matching_offset)
            mf.truncate()
            cf.seek(cand_offset)
            cf.truncate()
        else:
            batch_num        = 0
            rows_completed   = 0
            total_matched    = 0
            total_cand_pairs = 0
            elapsed_before   = 0.0
            mf = open(matching_path, "w", encoding="utf-8", newline="")
            cf = open(cand_path, "w", encoding="utf-8", newline="")
            mf.write("source1_entity_id\tmatched_entity_ids\n")
            cf.write("source1_entity_id\tcandidate_entity_ids\n")
            mf.flush(); os.fsync(mf.fileno())
            cf.flush(); os.fsync(cf.fileno())
            matching_offset = mf.tell()
            cand_offset     = cf.tell()
            _write_checkpoint_atomic(checkpoint_path, {
                "s1_test_batch": S1_TEST_BATCH, "max_cands": max_cands, "max_tok1": max_tok1,
                "total_test_s1_rows": total_test_s1_rows,
                "batch_num": 0, "rows_completed": 0,
                "total_matched": 0, "total_cand_pairs": 0,
                "elapsed_seconds": 0.0,
                "matching_offset": matching_offset, "cand_offset": cand_offset,
                "completed": False,
            })

        total_s1 = rows_completed
        t_start  = time.time() - elapsed_before

        read_kwargs = dict(sep="\t", dtype=str, chunksize=S1_TEST_BATCH)
        if rows_completed > 0:
            # Skip S1 data rows already processed in prior runs. Row 0 is the
            # header (kept); rows 1..rows_completed are the already-done ones.
            read_kwargs["skiprows"] = range(1, rows_completed + 1)

        try:
            for s1_chunk in pd.read_csv(DATA_TEST / "test_source1.tsv", **read_kwargs):
                batch_num += 1
                t_batch = time.time()

                s1_chunk = s1_chunk.fillna("")
                s1_chunk["norm_name"] = vec_norm_name(s1_chunk["business_name"])
                s1_chunk["norm_addr"] = vec_norm_addr(s1_chunk["business_address"])
                s1_chunk["tok1_name"] = s1_chunk["norm_name"].apply(tok1)
                s1_chunk["tok2_name"] = s1_chunk["norm_name"].apply(tok2)
                s1_chunk = add_block_key_columns(s1_chunk)
                s1_batch = s1_chunk[[
                    "entity_id", "country", "business_name", "business_address",
                    "norm_name", "norm_addr", "tok1_name", "tok2_name",
                    "name_compact", "name_c3", "name_c4", "name_sorted",
                    "addr_compact", "addr_num"
                ]].reset_index(drop=True)
                del s1_chunk

                batch_ids_ordered = s1_batch["entity_id"].tolist()
                batch_rows_n = len(batch_ids_ordered)
                log.info("  [batch %d] test S1 rows: %d (cumulative %d / %d)",
                         batch_num, batch_rows_n, total_s1 + batch_rows_n, total_test_s1_rows)

                # Blocking keys scoped to this S1 batch only.
                b_countries = set(s1_batch["country"])
                b_names     = set(s1_batch["norm_name"]) - {""}
                b_name_compact = set(s1_batch["name_compact"]) - {""}
                b_name_sorted = set(s1_batch["name_sorted"]) - {""}
                b_name_c3    = set(s1_batch["name_c3"]) - {""}
                b_name_c4    = set(s1_batch["name_c4"]) - {""}
                b_tok2      = set(s1_batch["tok2_name"]) - {""}
                b_tok1      = set(s1_batch["tok1_name"]) - {""}
                b_addrs     = set(s1_batch["norm_addr"]) - {""}
                b_addr_compact = set(s1_batch["addr_compact"]) - {""}

                # Stream S2/S3, keeping only rows relevant to this batch.
                s23_parts = []
                for path in [DATA_TEST / "test_source2.tsv", DATA_TEST / "test_source3.tsv"]:
                    c_num = 0
                    for chunk in pd.read_csv(path, sep="\t", dtype=str, chunksize=STREAM_CHUNK):
                        chunk = chunk.fillna("")
                        chunk = chunk.copy()
                        chunk["norm_name"] = vec_norm_name(chunk["business_name"])
                        chunk["norm_addr"] = vec_norm_addr(chunk["business_address"])
                        chunk["tok1_name"] = chunk["norm_name"].apply(tok1)
                        chunk["tok2_name"] = chunk["norm_name"].apply(tok2)
                        chunk = add_block_key_columns(chunk)

                        same_country = chunk["country"].isin(b_countries)
                        strong_global = (
                            chunk["norm_name"].isin(b_names)
                            | chunk["name_compact"].isin(b_name_compact)
                            | chunk["name_sorted"].isin(b_name_sorted)
                            | chunk["norm_addr"].isin(b_addrs)
                            | chunk["addr_compact"].isin(b_addr_compact)
                        )
                        weak_country = (
                            chunk["name_c4"].isin(b_name_c4)
                            | chunk["name_c3"].isin(b_name_c3)
                            | chunk["tok2_name"].isin(b_tok2)
                            | chunk["tok1_name"].isin(b_tok1)
                        )
                        keep_mask = strong_global | (same_country & weak_country)
                        filtered = chunk[keep_mask]
                        if not filtered.empty:
                            s23_parts.append(filtered[s23_cols])
                        c_num += 1
                        del chunk
                        if c_num % 10 == 0:
                            log.info("    [batch %d] %s: chunk %d streamed...", batch_num, path.name, c_num)

                batch_s23 = pd.concat(s23_parts, ignore_index=True) if s23_parts else pd.DataFrame(columns=s23_cols)
                del s23_parts, b_countries, b_names, b_name_compact, b_name_sorted
                del b_name_c3, b_name_c4, b_tok2, b_tok1, b_addrs, b_addr_compact
                gc.collect()
                log.info("  [batch %d] candidate pool rows: %d (~%.1f MB)",
                         batch_num, len(batch_s23), batch_s23.memory_usage(deep=True).sum() / 1e6)

                # Blocking (reuses the existing vectorized join logic, scoped to this batch).
                batch_cands = block_by_join(s1_batch, batch_s23, max_cands, max_tok1)
                n_with_cands = sum(1 for v in batch_cands.values() if v)
                log.info("  [batch %d] %d / %d S1 entities have candidates",
                         batch_num, n_with_cands, batch_rows_n)

                # Compact lookups for this batch only.
                s1_lk_b: RecordLookup = df_to_lookup(s1_batch)
                del s1_batch
                gc.collect()

                needed_b: Set[str] = set()
                for v in batch_cands.values():
                    needed_b.update(v)
                sub_s23_b = batch_s23[batch_s23["entity_id"].isin(needed_b)]
                s23_lk_b: RecordLookup = {
                    eid: (norm_n, norm_a, cty, b_name, b_addr)
                    for eid, norm_n, norm_a, cty, b_name, b_addr in zip(
                        sub_s23_b["entity_id"], sub_s23_b["norm_name"], sub_s23_b["norm_addr"],
                        sub_s23_b["country"], sub_s23_b["business_name"], sub_s23_b["business_address"]
                    )
                }
                del batch_s23, sub_s23_b, needed_b
                gc.collect()

                # Candidate pairs for this batch (never accumulated across batches).
                pairs_b = [(s1_id, cid) for s1_id, cset in batch_cands.items() for cid in cset]
                batch_pairs_n = len(pairs_b)
                log.info("  [batch %d] scoring %d candidate pairs...", batch_num, batch_pairs_n)

                match_map_b: Dict[str, Set[str]] = {}
                for start in range(0, len(pairs_b), FEAT_BATCH):
                    sub_pairs = pairs_b[start:start + FEAT_BATCH]
                    X_b = compute_features(sub_pairs, s1_lk_b, s23_lk_b)
                    sc_b = clf.predict_proba(X_b)[:, 1] if len(X_b) else np.array([])
                    for (s1_id, cid), sc in zip(sub_pairs, sc_b):
                        if sc >= best_t:
                            match_map_b.setdefault(s1_id, set()).add(cid)
                    del X_b, sc_b, sub_pairs
                    if start > 0 and (start % (FEAT_BATCH * 10) == 0 or start + FEAT_BATCH >= len(pairs_b)):
                        log.info("    [batch %d] scored %d / %d pairs", batch_num,
                                 min(start + FEAT_BATCH, len(pairs_b)), len(pairs_b))

                del pairs_b, s1_lk_b, s23_lk_b
                gc.collect()

                # Stream results for this batch straight to disk, preserving S1 file order.
                for s1_id in batch_ids_ordered:
                    matched = sorted(match_map_b.get(s1_id, set()))
                    cset    = sorted(batch_cands.get(s1_id, set()))
                    mf.write(f"{s1_id}\t{','.join(matched)}\n")
                    cf.write(f"{s1_id}\t{','.join(cset)}\n")

                # Crash-safe flush: force this batch's rows to durable storage
                # BEFORE the checkpoint is advanced, so the checkpoint never
                # claims more progress than what is actually on disk.
                mf.flush(); os.fsync(mf.fileno())
                cf.flush(); os.fsync(cf.fileno())
                matching_offset = mf.tell()
                cand_offset     = cf.tell()

                batch_matched = sum(1 for v in match_map_b.values() if v)
                total_matched    += batch_matched
                total_cand_pairs += batch_pairs_n
                total_s1         += batch_rows_n
                rows_completed    = total_s1

                del batch_cands, match_map_b, batch_ids_ordered
                gc.collect()

                elapsed_total = time.time() - t_start
                progress_pct  = 100 * total_s1 / max(total_test_s1_rows, 1)

                # Checkpoint is written LAST, only after both output files are
                # confirmed durable — this is what makes a completed batch
                # permanent and an interrupted one safe to discard and rerun.
                _write_checkpoint_atomic(checkpoint_path, {
                    "s1_test_batch": S1_TEST_BATCH, "max_cands": max_cands, "max_tok1": max_tok1,
                    "total_test_s1_rows": total_test_s1_rows,
                    "batch_num": batch_num, "rows_completed": rows_completed,
                    "total_matched": total_matched, "total_cand_pairs": total_cand_pairs,
                    "elapsed_seconds": elapsed_total,
                    "matching_offset": matching_offset, "cand_offset": cand_offset,
                    "completed": False,
                })

                log.info(
                    "  [batch %d] S1 rows %d | cumulative %d / %d | matches %d (cum %d) | "
                    "candidate pairs %d (cum %d) | batch time %.1fs | total time %.1fs",
                    batch_num, batch_rows_n, total_s1, total_test_s1_rows,
                    batch_matched, total_matched, batch_pairs_n, total_cand_pairs,
                    time.time() - t_batch, elapsed_total,
                )
                log.info("  Progress: %.1f%%", progress_pct)
        finally:
            mf.close()
            cf.close()

        if total_s1 >= total_test_s1_rows:
            _write_checkpoint_atomic(checkpoint_path, {
                "s1_test_batch": S1_TEST_BATCH, "max_cands": max_cands, "max_tok1": max_tok1,
                "total_test_s1_rows": total_test_s1_rows,
                "batch_num": batch_num, "rows_completed": total_s1,
                "total_matched": total_matched, "total_cand_pairs": total_cand_pairs,
                "elapsed_seconds": time.time() - t_start,
                "matching_offset": matching_offset, "cand_offset": cand_offset,
                "completed": True,
            })

    n_singleton = total_s1 - total_matched

    log.info("=" * 60)
    log.info("PIPELINE SUMMARY:")
    log.info("  Train blocking recall: %.4f", tr_rec)
    log.info("  Val   blocking recall: %.4f", val_rec)
    log.info("  Val Macro F0.5:        %.4f (threshold = %.3f)", val_f05, best_t)
    log.info("  Test S1 batches:       %d (batch size = %d)", batch_num, S1_TEST_BATCH)
    log.info("  Test candidate pairs:  %d", total_cand_pairs)
    log.info("  Test S1 with matches:  %d / %d (%.1f%%)", total_matched, total_s1,
             100 * total_matched / max(total_s1, 1))
    log.info("  Test singletons (0 m): %d", n_singleton)
    log.info("  Output saved to:")
    log.info("    %s", matching_path)
    log.info("    %s", cand_path)
    log.info("=" * 60)
    return val_f05, best_t, tr_rec, val_rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Business Entity Resolution Pipeline")
    parser.add_argument(
        "--train-sample",
        type=int,
        default=TRAIN_SAMPLE,
        help=f"Number of S1 train entities to sample (default: {TRAIN_SAMPLE:,})",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=VAL_FRAC,
        help=f"Fraction of sampled S1 used for validation (default: {VAL_FRAC})",
    )
    parser.add_argument(
        "--max-cands",
        type=int,
        default=MAX_CANDS,
        help=f"Maximum candidates per S1 entity (default: {MAX_CANDS})",
    )
    parser.add_argument(
        "--max-tok1",
        type=int,
        default=MAX_TOK1,
        help=f"Maximum single-token candidates (default: {MAX_TOK1})",
    )
    args = parser.parse_args()

    run_pipeline(
        train_sample=args.train_sample,
        val_frac=args.val_frac,
        max_cands=args.max_cands,
        max_tok1=args.max_tok1,
    )