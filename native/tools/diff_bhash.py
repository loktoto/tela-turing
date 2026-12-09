"""Compare block_hash log lines between two renders.

Keys: after_block in [-1, 49] = hidden after that block (slot 0 = embed, key = block+1).
Keys >= 1000: sub-block hashes, slot = key - 1000, block = (slot - 128) // 4, phase = (slot - 128) % 4
(phase 0 = attention output b.attn, phase 1 = hidden after out_proj, phase 2 = qkv output,
phase 3 = b.attn after attend, before plan::finish).
"""
import re
import sys


def load(p):
    d = {}
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.search(r"block_hash.*step=(\d+) after_block=(-?\d+) hash=([0-9a-f]+)", line)
        if m:
            d[(int(m.group(1)), int(m.group(2)))] = m.group(3)
    return d


def label(k):
    step, key = k
    if key >= 1000:
        slot = key - 1000
        return f"step={step} block={(slot - 128) // 4} phase={(slot - 128) % 4} (sub)"
    return f"step={step} after_block={key}"


a = load(sys.argv[1])
b = load(sys.argv[2])
print(f"entries run1={len(a)} run2={len(b)}")
keys = sorted(set(a) & set(b))
bad = [k for k in keys if a[k] != b[k]]
print(f"matching keys={len(keys) - len(bad)} divergent={len(bad)}")
norm = [k for k in bad if k[1] < 1000]
sub = [k for k in bad if k[1] >= 1000]
print(f"divergent normal={len(norm)} sub={len(sub)}")
if norm:
    print("first divergent normal:", label(norm[0]), a[norm[0]], b[norm[0]])
if sub:
    print("first divergent sub:   ", label(sub[0]), a[sub[0]], b[sub[0]])
    s0 = sub[0][0]
    print(f"--- step {s0} sub context around first divergence ---")
    blk = (sub[0][1] - 1000 - 128) // 4
    for bb in range(max(-1, blk - 2), blk + 3):
        for ph in (0, 1, 2, 3):
            k = (s0, 1000 + 128 + bb * 4 + ph)
            if k in a:
                print(label(k), a.get(k), b.get(k), "SAME" if a.get(k) == b.get(k) else "DIFF")
else:
    print("ALL HASHES IDENTICAL" if not bad else "sub hashes all identical; divergence is downstream of out_proj (mlp)")
