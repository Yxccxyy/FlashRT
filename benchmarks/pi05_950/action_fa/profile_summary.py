"""Summarize one msprof op run. Count a core as computing when Cube or Vec time exceeds zero."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(root, expected=None):
    cores, launches = [], []
    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path)
        pipe, = path.parent.glob("PipeUtilization_*.csv")
        rows = read(pipe)
        common = dict(kernel=info["Op Name"], launch=path.parent.name,
                      task_us=float(info["Task Duration(us)"]))
        launch = common.copy()
        # These are transfers at the GM interface, including L2 hits.
        # Summing over blocks exposes the cost of rereading shared K/V.
        memory_path, = path.parent.glob("Memory_*.csv")
        memory = read(memory_path)
        for direction in ("read_main_memory", "write_main_memory"):
            field = direction + "_datas(KB)"
            launch[direction + "_KB"] = sum(float(row[field]) for row in memory)
        for kind, compute in (("aic", "cube"), ("aiv", "vec")):
            group = []
            for r in rows:
                if r[f"{kind}_time(us)"] in ("NA", ""):
                    continue
                core = dict(**common, block=r["block_id"], sub_block=r["sub_block_id"],
                            kind=kind, total_us=float(r[f"{kind}_time(us)"]))
                for key, unit in (("compute", compute), ("scalar", "scalar"), ("mte2", "mte2"),
                                  ("mte3", "mte3"), ("mte1", "mte1"), ("fixpipe", "fixpipe")):
                    for suffix, field, scale in (("us", "time(us)", 1), ("pct", "ratio", 100)):
                        value = r.get(f"{kind}_{unit}_{field}", "NA")
                        core[f"{key}_{suffix}"] = None if value in ("NA", "") else float(value) * scale
                core["active"] = core["compute_us"] > 0
                group.append(core)
            active = [c for c in group if c["active"]]
            if not active:
                raise ValueError(f"No active {kind} in {pipe}")
            cores.extend(group)
            launch[kind + "_cores"] = len(group)
            launch[kind + "_active"] = len(active)
            launch[kind + "_all_compute_pct"] = mean(c["compute_pct"] for c in group)
            for field in ("total_us", "compute_us", "compute_pct", "scalar_us", "mte2_us",
                          "mte2_pct", "mte3_us", "mte1_us", "fixpipe_us"):
                values = [c[field] for c in active if c[field] is not None]
                if values:
                    launch[f"{kind}_active_mean_{field}"] = mean(values)
            launch[kind + "_active_max_total_us"] = max(c["total_us"] for c in active)
        launches.append(launch)
    if not launches or (expected is not None and len(launches) != expected):
        raise ValueError(f"Found {len(launches)} launches in {root}, expected {expected or 'at least one'}")
    if len({r["kernel"] for r in launches}) != 1:
        raise ValueError("Pass a directory containing just one kernel variant")
    write(root / "cores.csv", cores)
    write(root / "launches.csv", launches)
    medians = {field: median(row[field] for row in launches)
               for field in launches[0] if field not in ("kernel", "launch")}
    result = dict(kernel=launches[0]["kernel"], launches=len(launches), medians=medians)
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.expected), indent=2))
