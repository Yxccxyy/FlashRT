"""Count kernels and match Pi0.5 operator sequences in one replay."""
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

# The packed path shares its rotary kernel with the decoder. Anchor at
# encoder RMSNorm to avoid counting the 180 action calls in the prefix.
encoder = defaultdict(list)
for i, op in enumerate(ops):
    if op != "RmsNorm" and "encoder_rms_950" not in op:
        continue
    start = i + 1
    if start < len(ops) and "encoder_cv_950" in ops[start]:
        encoder["QKV mixed projection and rotary"].append(durations[start])
        continue
    if ops[start:start+9] == ["MatMul/Addmm"] * 3 + ["Cast", "RoPE", "Cast"] * 2:
        middle, end = start + 3, start + 9
    elif (ops[start:start+1] == ["MatMul/Addmm"] and start + 1 < len(ops)
          and "decoder_rope_950" in ops[start + 1]):
        middle, end = start + 1, start + 2
    else:
        continue
    encoder["QKV projection"].append(sum(durations[start:middle]))
    encoder["QKV rotary and casts"].append(sum(durations[middle:end]))

# Anchor at the encoder residual norm and include Down in both comparisons.
for i, row in enumerate(rows):
    if not ("AddRmsNorm" in row["Name"] or "encoder_out_950" in row["Name"]) or i + 2 >= len(rows):
        continue
    start = i + 1
    if "encoder_gu_950" in ops[start]:
        down = start + 1
    elif ops[start:start+4] == ["MatMul/Addmm", "MatMul/Addmm", "GELU", "Mul"]:
        down = start + 4
    else:
        continue
    if down < len(ops) and (ops[down] == "MatMul/Addmm" or "encoder_down_950" in ops[down]):
        encoder["Gate, Up and GeGLU"].append(sum(durations[start:down]))
        label = "MLP Down and residual" if "encoder_down_950" in ops[down] else "MLP Down"
        encoder[label].append(durations[down])

with (args.out / "operators.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["scope", "name", "count", "sum_ms", "pct_kernel_time"])
    for scope, samples in [("kernel", groups), ("baseline_sequence", sequences),
                           ("encoder_sequence", encoder)]:
        for name, times in sorted(samples.items(), key=lambda item: -sum(item[1])):
            writer.writerow([scope, name, len(times), round(sum(times)/1000, 5),
                             round(100*sum(times)/total, 3)])
print(len(rows), "kernels,", total/1000, "ms")
print({k: len(v) for k, v in sequences.items()})
