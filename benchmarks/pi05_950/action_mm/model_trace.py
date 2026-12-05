"""Measure action projections in full-model kernel_details.csv exports."""
import argparse
import csv
from pathlib import Path
import sys

from measure import SHAPES


def collect(root):
    path, = root.rglob("kernel_details.csv")
    times = {name: [] for name in SHAPES}
    shapes = {f"50,{k};{n},{k}": op for op, (k, n) in SHAPES.items()}
    fused_gu, joint_gu, fused_qkv = [], [], []
    with path.open() as f:
        for row in csv.DictReader(f):
            op = shapes.get(row["Input Shapes"].strip('"'))
            if "action_down" in row["Name"] and "down_split" in row["Name"]:
                times["down"].append(float(row["Duration(us)"]))
            elif "action_out_950" in row["Name"]:
                times["out"].append(float(row["Duration(us)"]))
            elif "action_qkv_950" in row["Name"]:
                fused_qkv.append(float(row["Duration(us)"]))
            elif "action_ada_gu_950" in row["Name"]:
                joint_gu.append(float(row["Duration(us)"]))
            elif "action_gu_950" in row["Name"]:
                fused_gu.append(float(row["Duration(us)"]))
            elif op and "MatMul" in row["Name"]:
                times[op].append(float(row["Duration(us)"]))
    if fused_qkv:
        if times.pop("qkv"):
            raise ValueError(f"{path}: mixed action QKV implementations")
        times["qkv_with_rope_and_cache"] = fused_qkv
    if fused_gu or joint_gu:
        if times.pop("gate_up") or (fused_gu and joint_gu):
            raise ValueError(f"{path}: mixed Gate/Up implementations")
        times["ada_gate_up_with_geglu" if joint_gu else "gate_up_with_geglu"] = joint_gu or fused_gu
    for op, samples in times.items():
        if len(samples) != 180:
            raise ValueError(f"{path}: expected 180 {op} calls, found {len(samples)}")
        yield dict(run=root.name, op=op, count=len(samples),
                   mean_us=round(sum(samples) / len(samples), 5),
                   total_ms=round(sum(samples) / 1000, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    data = [row for root in parser.parse_args().runs for row in collect(root)]
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
