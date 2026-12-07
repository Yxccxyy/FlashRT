"""Reduce five msprof op samples to per-launch and per-group tables."""
import csv
from pathlib import Path
from statistics import mean, median
import sys


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w") as stream:
        w = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 5) for k, v in row.items()})


def groups(folder):
    def table(name):
        path, = folder.glob(name + "_*.csv")
        rows = read(path)
        if len(rows) != 96:
            raise ValueError(f"Expected 32 mixed groups in {path}")
        return {(int(r["block_id"]), r["sub_block_id"]): r for r in rows}

    pipe, mem, l2, alu = map(table, ["PipeUtilization", "Memory", "L2Cache", "ArithmeticUtilization"])
    rows = []
    for i in range(32):
        ids = [key for key in pipe if key[0] == i]
        cube, = [key for key in ids if pipe[key]["aic_time(us)"] != "NA"]
        vec = [key for key in ids if key != cube]
        if len(vec) != 2:
            raise ValueError(f"Missing paired Vector cores in block {i}")
        p, m = pipe[cube], mem[cube]
        rows.append(dict(
            aic_us=float(p["aic_time(us)"]),
            cube_us=float(p["aic_cube_time(us)"]),
            cube_pct=100 * float(p["aic_cube_ratio"]),
            cube_fp_instr=float(alu[cube]["aic_cube_fp_instr_number"]),
            mte1_pct=100 * float(p["aic_mte1_ratio"]),
            mte2_us=float(p["aic_mte2_time(us)"]),
            mte2_pct=100 * float(p["aic_mte2_ratio"]),
            mte2_active_GBs=float(p["aic_mte2_active_bw(GB/s)"]),
            fix_pct=100 * float(p["aic_fixpipe_ratio"]),
            aiv_us=mean(float(pipe[v]["aiv_time(us)"]) for v in vec),
            vec_us=mean(float(pipe[v]["aiv_vec_time(us)"]) for v in vec),
            vec_pct=100 * mean(float(pipe[v]["aiv_vec_ratio"]) for v in vec),
            aiv_mte2_pct=100 * mean(float(pipe[v]["aiv_mte2_ratio"]) for v in vec),
            aiv_mte3_pct=100 * mean(float(pipe[v]["aiv_mte3_ratio"]) for v in vec),
            l2_read_hit_pct=float(l2[cube]["aic_read_hit_rate(%)"]),
            gm_l1_bw_pct=float(m["GM_to_L1_bw_usage_rate(%)"]),
            gm_l1_MiB=float(m["GM_to_L1_datas(KB)"]) / 1024,
            vec_read_MiB=sum(float(mem[v]["read_main_memory_datas(KB)"]) for v in vec) / 1024,
            vec_write_MiB=sum(float(mem[v]["write_main_memory_datas(KB)"]) for v in vec) / 1024,
            l0c_gm_MiB=float(m["L0C_to_GM_datas(KB)"]) / 1024,
        ))
    return rows


def main(root, out):
    files = sorted(root.rglob("OpBasicInfo_*.csv"))
    if len(files) != 5:
        raise ValueError(f"Expected five launches, got {len(files)}")
    samples, launches = [], []
    for f in files:
        info, = read(f)
        if ("gemma_block_950" not in info["Op Name"] or
                (info["Block Dim"], info["Mix Block Dim"]) != ("32", "64")):
            raise ValueError(f"Unexpected operator in {f}")
        values = groups(f.parent)
        samples.append(values)
        row = dict(launch=int(f.parent.name), latency_us=float(info["Task Duration(us)"]))
        for k in values[0]:
            reduce = sum if k.endswith("_MiB") or k == "cube_fp_instr" else mean
            row[k] = reduce(v[k] for v in values)
        launches.append(row)
    cores = [dict(block=i, **{k: median(sample[i][k] for sample in samples)
                              for k in samples[0][i]}) for i in range(32)]
    out.mkdir(exist_ok=True, parents=True)
    write(out / "launches.csv", launches)
    write(out / "groups.csv", cores)
    print({k: round(median(r[k] for r in launches), 4) for k in launches[0] if k != "launch"})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
