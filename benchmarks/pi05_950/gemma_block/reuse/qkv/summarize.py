"""Compare QKV hardware counters across five launches."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def counters(path):
    info, = read(path)
    if "encoder_cv_950" not in info["Op Name"] or (int(info["Block Dim"]), int(info["Mix Block Dim"])) != (30, 60):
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
    args = parser.parse_args()
    launches = []
    for version in ("base", "paired"):
        samples = [counters(p) for p in sorted((args.source / version).rglob("OpBasicInfo_*.csv"))]
        if len(samples) != 5:
            raise ValueError(f"Expected five launches for {version}")
        launches.extend(dict(version=version, launch=i, **r) for i, r in enumerate(samples))
        print(version, {k: round(median(r[k] for r in samples), 4) for k in samples[0]})
    write(args.dest / "launches.csv", launches)


if __name__ == "__main__":
    main()
