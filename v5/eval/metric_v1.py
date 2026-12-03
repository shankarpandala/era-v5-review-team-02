"""metric_v1 bits per byte on the corpus-v1 VALIDATION split, per lane (the lead 30 Nov; definition accepted in principle in #971).  [v5prod/v5/eval/metric_v1.py]
New file. Definition (#971): bytes as stored before the tokenizer normalizer (n_raw_bytes of docs.parquet; the stored text stays NFC), pooled bits over pooled bytes; a lane's
score pools its documents; the overall score pools all lanes.
Scoring choices made here (to be checked against Team 9's #971 code when it lands): every document is scored on its own, with one EOS (130822) in front as context (corpus-v1 has
no BOS: in a packed stream the previous document's EOS plays that role), so each of its n_tokens tokens, its final EOS included, is predicted exactly once. A document longer
than the window is cut into consecutive windows of `window` targets; a window's context is the window itself (no carry across windows).
score_fn(inp [n, L] int64, tgt [n, L] int64, valid [n, L] bool) -> nats per position [n, L] (float64); `valid` marks the positions that count."""
from __future__ import annotations
import math
from typing import Callable, Dict, List, Optional
import numpy as np
from v5.data import corpus_v1 as C

LN2 = math.log(2.0)


def windows_of(tokens: np.ndarray, eos: int, window: int):
    seq = np.concatenate([[eos], np.asarray(tokens, dtype=np.int64)])
    for a in range(0, len(seq) - 1, window):
        b = min(a + window, len(seq) - 1)
        yield seq[a:b], seq[a + 1:b + 1]


def metric_v1(score_fn: Callable, manifests: Optional[List[dict]] = None, window: int = 2048, batch: int = 16, max_docs_per_shard: Optional[int] = None,
              lanes: Optional[List[str]] = None) -> dict:
    ms = [m for m in (manifests or C.read_manifests()) if m["split"] == "validation" and (lanes is None or m["capability_lane"] in lanes)]
    bits: Dict[str, float] = {}; byts: Dict[str, int] = {}; ntok: Dict[str, int] = {}; ndoc: Dict[str, int] = {}
    pend: List[tuple] = []
    def flush():
        if not pend: return
        L = max(len(i) for _, i, _ in pend)
        inp = np.zeros((len(pend), L), dtype=np.int64); tgt = np.zeros_like(inp); val = np.zeros(inp.shape, dtype=bool)
        for k, (_, i, t) in enumerate(pend): inp[k, :len(i)] = i; tgt[k, :len(t)] = t; val[k, :len(t)] = True
        nats = np.asarray(score_fn(inp, tgt, val), dtype=np.float64)
        for k, (lane, _, _) in enumerate(pend): bits[lane] = bits.get(lane, 0.0) + float(nats[k][val[k]].sum()) / LN2
        pend.clear()
    for m in ms:
        sh = C.load_shard(m); rb = C.raw_bytes(m); lane = m["capability_lane"]; eos = int(m["eos_token_id"])
        idx = np.concatenate([sh.doc_starts, [len(sh.tokens)]])
        nd = len(sh.doc_starts) if max_docs_per_shard is None else min(len(sh.doc_starts), max_docs_per_shard)
        for d in range(nd):
            toks = sh.tokens[idx[d]:idx[d + 1]]
            if int(toks[-1]) != eos: raise ValueError(f"{m['shard_id']} doc {d} does not end with EOS")
            for i, t in windows_of(toks, eos, window):
                pend.append((lane, i, t))
                if len(pend) >= batch: flush()
            byts[lane] = byts.get(lane, 0) + int(rb[d]); ntok[lane] = ntok.get(lane, 0) + len(toks); ndoc[lane] = ndoc.get(lane, 0) + 1
    flush()
    per_lane = {l: bits[l] / byts[l] for l in bits}
    return {"bpb": sum(bits.values()) / sum(byts.values()), "per_lane": per_lane, "bits": bits, "bytes": byts, "tokens": ntok, "docs": ndoc,
            "definition": "metric_v1 (#971): pooled bits / pooled n_raw_bytes, validation split, one leading EOS per document, window " + str(window)}
