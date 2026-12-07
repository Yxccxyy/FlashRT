"""Compare hardware counters, or summarize one separately exported PipeTimeline."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean, median
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def counters(path):
    info, = read(path)
    if "encoder_gu_950" not in info["Op Name"] or (int(info["Block Dim"]), int(info["Mix Block Dim"])) != (32, 64):
        raise ValueError(f"Unexpected launch in {path}")

    def table(name):
        src, = path.parent.glob(name + "_*.csv")
        return read(src)

    def avg(table, key):
        return mean(float(r[key]) for r in table if r[key] not in ("", "NA"))

    p = table("PipeUtilization")
    c = [r for r in table("Memory") if r["aic_time(us)"] != "NA"]
    return dict(
        latency_us=float(info["Task Duration(us)"]),
        cube_us=avg(p, "aic_cube_time(us)"), cube_pct=100 * avg(p, "aic_cube_ratio"),
        mte1_us=avg(p, "aic_mte1_time(us)"), mte1_pct=100 * avg(p, "aic_mte1_ratio"),
        mte2_us=avg(p, "aic_mte2_time(us)"), mte2_pct=100 * avg(p, "aic_mte2_ratio"),
        mte2_max_us=max(float(r["aic_time(us)"]) * float(r["aic_mte2_ratio"]) for r in c),
        mte2_active_GBs=avg(p, "aic_mte2_active_bw(GB/s)"),
        fix_pct=100 * avg(p, "aic_fixpipe_ratio"), vec_pct=100 * avg(p, "aiv_vec_ratio"),
        gm_l1_MiB=sum(float(r["GM_to_L1_datas(KB)"]) for r in c) / 1024,
        gm_l1_bw_pct=avg(c, "GM_to_L1_bw_usage_rate(%)"),
        l2_hit_pct=avg(table("L2Cache"), "aic_read_hit_rate(%)"),
    )


def gaps(spans):
    return [(end, start) for (_, end), (start, _) in zip(spans, spans[1:]) if start > end]


def duration(spans):
    return sum(b - a for a, b in spans)


def overlap(a, b):
    return sum(max(0, min(y, v) - max(x, u)) for x, y in a for u, v in b)


def timeline(root):
    path, = root.rglob("trace.json")
    events = json.loads(path.read_text())["traceEvents"]
    lost = set(map(int, re.findall(r"core(\d+)\.[^)]*\) has data loss", (root / "log").read_text())))
    ids = {int(e["pid"][4:].split(".")[0]) for e in events if e["pid"].endswith(".cubecore")}
    print(root.name, "sampled", sorted(ids), "excluded", sorted(lost))
    for i in sorted(ids - lost):
        def spans(pipe):
            return sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                          if e["pid"] == f"core{i}.cubecore" and e["tid"] == pipe and e["ph"] == "X")

        c, m = spans("CUBE"), spans("MTE2")
        if not c or not m:
            raise ValueError(f"Missing events for core {i}")
        yield dict(core=i, cube_mte2_overlap_us=overlap(c, m),
                   cube_inner_gap_us=duration(gaps(c)), cube_gap_mte2_active_us=overlap(gaps(c), m),
                   mte2_inner_gap_us=duration(gaps(m)), mte2_gap_cube_active_us=overlap(gaps(m), c))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--timeline", action="store_true", help="read trace.json and log instead of counters")
    args = parser.parse_args()
    if args.timeline:
        rows = list(timeline(args.source))
        if not rows:
            raise ValueError("No complete sampled cores")
        write(args.dest / "pipes.csv", rows)
        return

    launches = []
    for version in ("base", "prime"):
        samples = [counters(p) for p in sorted((args.source / version).rglob("OpBasicInfo_*.csv"))]
        if len(samples) != 5:
            raise ValueError(f"Expected five launches for {version}")
        launches.extend(dict(version=version, launch=i, **r) for i, r in enumerate(samples))
        print(version, {k: round(median(r[k] for r in samples), 4) for k in samples[0]})
    write(args.dest / "launches.csv", launches)


if __name__ == "__main__":
    main()
