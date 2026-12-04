"""Count kernels and match the two unfused sequences in a single baseline replay."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--profile", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
path, = args.profile.rglob("kernel_details.csv")
with path.open() as f:
    rows = sorted(csv.DictReader(f), key=lambda r: float(r["Start Time(us)"]))

def classify(name):
    for pattern, label in [("MatMul", "MatMul/Addmm"), ("CastAi", "Cast"),
                           ("AddAi", "Add"), ("MulAi", "Mul"), ("SliceAi", "Slice"),
                           ("RotaryPosition", "RoPE"), ("GeGlu", "GeGLU"), ("Gelu", "GELU")]:
        if pattern in name:
            return label
    return name

ops = [classify(r["Name"]) for r in rows]
durations = [float(r["Duration(us)"]) for r in rows]
total = sum(durations)
groups = defaultdict(list)
for op, duration in zip(ops, durations):
    groups[op].append(duration)

# Longest match first. Do not count the shorter normalization twice.
patterns = [
    ("gated AdaRMS", "Mul Cast Add Cast RmsNorm Cast Add Cast"),
    ("gated AdaRMS", "Cast RmsNorm Cast Add Cast"),
    ("QKV slices and RoPE", "Slice Cast RoPE Cast Slice Cast RoPE Cast Slice"),
]
sequences = defaultdict(list)
i = 0
while i < len(ops):
    for name, pattern in patterns:
        seq = pattern.split()
        end = i + len(seq)
        if ops[i:end] != seq:
            continue
        if name.startswith("QKV") and ops[end:end+1] != ["FusedInferAttentionScore"]:
            continue
        sequences[name].append(sum(durations[i:end]))
        i = end
        break
    else:
        i += 1

with (args.out / "operators.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["scope", "name", "count", "sum_ms", "pct_kernel_time"])
    for scope, samples in [("kernel", groups), ("baseline_sequence", sequences)]:
        for name, times in sorted(samples.items(), key=lambda item: -sum(item[1])):
            writer.writerow([scope, name, len(times), round(sum(times)/1000, 5),
                             round(100*sum(times)/total, 3)])
print(len(rows), "kernels,", total/1000, "ms")
print({k: len(v) for k, v in sequences.items()})
