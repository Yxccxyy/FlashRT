"""Read 32 Cube and 64 Vector counters per launch. Report medians over five launches."""
import csv
from pathlib import Path
from statistics import mean, median
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


def sample(path, kind, layout):
    info, = read(path)
    if (f"layout_{kind}_950" not in info["Op Name"]
            or (info["Block Dim"], info["Mix Block Dim"]) != ("32", "64")):
        raise ValueError(f"Unexpected kernel in {path}: {info}")

    def cores(metric, engine):
        file, = path.parent.glob(metric + "_*.csv")
        rows = [r for r in read(file) if r[engine + "_time(us)"] != "NA"]
        if len(rows) != {"aic": 32, "aiv": 64}[engine]:
            raise ValueError(f"Unexpected core count in {file}")
        return rows

    c, v = (cores("PipeUtilization", e) for e in ("aic", "aiv"))
    cm, vm = (cores("Memory", e) for e in ("aic", "aiv"))
    l2 = cores("L2Cache", "aic")

    def avg(rows, key):
        return mean(float(r[key]) for r in rows)

    def mib(rows, key):
        return sum(float(r[key]) for r in rows) / 1024

    return dict(
        kind=kind, layout=layout, launch=int(path.parent.name),
        duration_us=float(info["Task Duration(us)"]),
        aic_us=avg(c, "aic_time(us)"),
        cube_us=avg(c, "aic_cube_time(us)"),
        cube_pct=100 * avg(c, "aic_cube_ratio"),
        cube_inactive_us=avg(c, "aic_time(us)") - avg(c, "aic_cube_time(us)"),
        mte1_us=avg(c, "aic_mte1_time(us)"),
        mte2_us=avg(c, "aic_mte2_time(us)"),
        mte2_pct=100 * avg(c, "aic_mte2_ratio"),
        mte2_active_GBs=avg(c, "aic_mte2_active_bw(GB/s)"),
        fix_us=avg(c, "aic_fixpipe_time(us)"),
        vec_us=avg(v, "aiv_vec_time(us)"),
        vec_pct=100 * avg(v, "aiv_vec_ratio"),
        vec_mte3_us=avg(v, "aiv_mte3_time(us)"),
        vec_mte3_pct=100 * avg(v, "aiv_mte3_ratio"),
        vec_mte3_instructions=avg(vm, "aiv_mte3_instructions"),
        l2_read_hit_pct=avg(l2, "aic_read_hit_rate(%)"),
        gm_l1_MiB=mib(cm, "GM_to_L1_datas(KB)"),
        aiv_write_MiB=mib(vm, "write_main_memory_datas(KB)"),
    )


def main(root):
    launches, medians = [], []
    for kind in ("gu", "down"):
        for layout in (0, 16):
            files = sorted((root / f"{kind}_{layout}").rglob("OpBasicInfo_*.csv"))
            if len(files) != 5:
                raise ValueError(f"Expected five launches for {kind} {layout}, got {len(files)}")
            samples = [sample(f, kind, layout) for f in files]
            launches.extend(samples)
            medians.append(dict(kind=kind, layout=layout, **{
                key: median(s[key] for s in samples) for key in samples[0]
                if key not in ("kind", "layout", "launch")}))
    write(root / "launches.csv", launches)
    write(root / "medians.csv", medians)
    print((root / "medians.csv").read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
