"""Static PTX analysis for attend_dense<PvInt8,12,3>: opcode histogram + loop body size."""
import re
import sys
from collections import Counter
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="replace")
# split into functions at .entry directives
parts = re.split(r"\.visible\s+\.entry\s+", text)
target = None
for p in parts:
    if "attend_dense" in p[:200] and "PvInt8" in p[:300] and "Li12" in p[:300] and "Li3" in p[:300]:
        target = p
        break
if target is None:
    print("target function not found; entries:")
    for p in parts[1:]:
        print(" ", p[:120].split("\n")[0])
    sys.exit(1)

ops = Counter()
instrs = 0
for line in target.splitlines():
    line = line.strip()
    if not line or line.startswith("//") or line.startswith(".") or line.startswith("}"):
        continue
    m = re.match(r"([a-z][a-z0-9_.]*)\b", line)
    if m:
        ops[m.group(1)] += 1
        instrs += 1

print(f"total PTX instructions in function (static, unrolled): {instrs}")
for op, c in ops.most_common(30):
    print(f"  {c:6d}  {op}")

# find the main loop: largest backward branch target span
labels = {}
lines = target.splitlines()
for i, line in enumerate(lines):
    m = re.match(r"\s*\$L__(\w+):", line)
    if m:
        labels[m.group(1)] = i
best = (0, None, None)
for i, line in enumerate(lines):
    m = re.search(r"bra\s+\$L__(\w+);", line)
    if m and m.group(1) in labels and labels[m.group(1)] < i:
        span = i - labels[m.group(1)]
        if span > best[0]:
            best = (span, labels[m.group(1)], i)
print(f"largest backward-branch loop span: {best[0]} lines (label line {best[1]} -> branch line {best[2]})")
if best[1] is not None:
    body = Counter()
    for line in lines[best[1]:best[2]]:
        m = re.match(r"\s*([a-z][a-z0-9_.]*)\b", line)
        if m and not line.strip().startswith("//"):
            body[m.group(1)] += 1
    print("loop body opcode histogram (top 25):")
    for op, c in body.most_common(25):
        print(f"  {c:6d}  {op}")
