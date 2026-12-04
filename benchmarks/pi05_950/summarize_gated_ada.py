"""One CSV row per launch (plus split groups) from msprof op, single or multi-call."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median
import sys


def summarize(info_path):
    # Multi-call exports append the same timestamp to every metric in a launch.
    suffix = info_path.name[len("OpBasicInfo"):]

    def read(name):
        with info_path.with_name(name + suffix).open(newline="") as f:
            return list(csv.DictReader(f))

    info, = read("OpBasicInfo")
    blocks = int(info["Block Dim"])
    data = {}
    for name in ("PipeUtilization", "Memory", "ResourceConflictRatio", "L2Cache"):
        rows = read(name)
        data[name] = {int(r["block_id"]): r for r in rows}
        if len(rows) != blocks or set(data[name]) != set(range(blocks)):
            raise ValueError(f"Incomplete {name} for {info_path}")

    groups = {"all": range(blocks)}
    if blocks == 64:
        groups.update(full=range(36), half=range(36, 64))
    for label, group in groups.items():
        def values(field, table="PipeUtilization"):
            return [float(data[table][i][field]) for i in group]

        times = values("aiv_time(us)")
        writes = values("write_main_memory_datas(KB)", "Memory")
        if min(times) <= 0 or min(writes) <= 0:
            raise ValueError(f"Missing activity or output in {info_path}")
        row = dict(blocks=blocks, launch=info_path.parent.name, group=label,
                   task_us=info["Task Duration(us)"], min_us=min(times),
                   median_us=median(times), mean_us=mean(times), max_us=max(times),
                   read_KiB=sum(values("GM_to_UB_datas(KB)", "Memory")), write_KiB=sum(writes),
                   l2_read_hit_pct=mean(values("aiv_read_hit_rate(%)", "L2Cache")))
        for table, fields in (
            ("PipeUtilization", ["vec", "scalar", "mte2", "mte3"]),
            ("ResourceConflictRatio", ["vec_wait", "mte3_wait", "vec_ldu_cflt", "vec_stu_cflt"]),
        ):
            for field in fields:
                row[field + "_pct"] = 100 * mean(values("aiv_" + field + "_ratio", table))
        yield {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    writer = None
    for root in args.directories:
        files = sorted(root.rglob("OpBasicInfo*.csv"))
        if not files:
            parser.error(f"No msprof op exports in {root}")
        for path in files:
            for row in summarize(path):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
