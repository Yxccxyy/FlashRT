"""Validate the eight captures, preserve raw CSV and build the review workbook."""
import csv
from decimal import Decimal
from pathlib import Path
import shutil
from statistics import mean
import argparse

import xlsxwriter

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--groups", type=Path, help="groups.csv measured on the same build")
parser.add_argument("--legacy", action="store_true", help="pre-QKV-reuse traffic and archived counters")
args = parser.parse_args()
root, out = args.root, args.out
groups = args.groups or (here / "hardware/groups.csv" if args.legacy else None)
out.mkdir(parents=True, exist_ok=True)
metrics = ('PipeUtilization', 'Memory', 'ArithmeticUtilization', 'L2Cache')
names = ('encoder_rms_950', 'encoder_cv_950', 'prefix_fa_950', 'encoder_out_950',
         'encoder_gu_950', 'encoder_down_950')
labels = ('RMSNorm', 'QKV + RoPE', 'FA', 'O + 残差 + RMS', 'GateUp + GeGLU', 'Down + 残差')
traffic = (0, 86.015625 if args.legacy else 56.015625, 39.0234375, 52.8125, 934.5, 422.5)
data = {}


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


for variant, expected in [('mega', 1268), ('split', 1353)]:
    pattern = ('gemma_block_950',) if variant == 'mega' else names
    for metric in metrics:
        path, = (root / variant / metric).rglob('op_summary*.csv')
        rows = sorted(read(path), key=lambda r: Decimal(r['Task Start Time(us)']))
        first = next(i for i, r in enumerate(rows) if pattern[0] in r['Op Name'])
        seq = pattern * 17 + names[:2]
        assert len(rows) == expected
        assert all(name in rows[first+i]['Op Name'] for i, name in enumerate(seq))
        assert 'action_input_950' in rows[first+len(seq)]['Op Name']
        data[variant, metric] = rows[first:first+len(seq)]
        shutil.copyfile(path, out / f'{variant}_{metric}_op_summary.csv')

pipe = data['mega', metrics[0]]
save(out / 'gemma_op_summary.csv', pipe)
save(out / 'mega17_op_summary.csv', pipe[:17])
fields = ['Task Duration(us)', 'aic_mac_ratio', 'aic_mte1_ratio', 'aic_mte2_ratio',
          'aic_fixpipe_ratio', 'aiv_vec_ratio', 'cube_utilization(%)']
columns = ['耗时 μs', 'Cube 活跃 %', 'MTE1 %', 'MTE2 %', 'Fixpipe %', 'Vector %', '原表 cube_utilization %']


def stats(rows):
    return [round(mean(float(r[k]) for r in rows) * (100 if k.endswith('_ratio') else 1), 4)
            for k in fields]


def l2(rows):
    # Local L2 hit fraction across all recorded read outcomes.
    counts = [sum(float(r['aic_read_local_l2_'+k]) for r in rows) for k in ('hit','miss','victim')]
    return round(100*counts[0]/sum(counts), 2) if sum(counts) else None


layers = [['层号', 'Cube', 'Vector', *columns, 'L2 读命中 %', 'Cube 操作量 GFLOP']]
for i, r in enumerate(pipe[:17]):
    assert (int(r['Block Num']), int(r['Mix Block Num'])) == (32, 64)
    layers.append([i, 32, 64, *stats([r]), l2([data['mega','L2Cache'][i]]),
                   float(data['mega','ArithmeticUtilization'][i]['aic_cube_fops'])/1e9])
stages = [['分离实现', 'Cube', 'Vector', *columns, 'L2 读命中 %', '逻辑 GM→L1 MiB']]
for j, name in enumerate(labels):
    rows = data['split',metrics[0]][j:102:6]
    c, v = (0, 64) if not j else (int(rows[0]['Block Num']), int(rows[0]['Mix Block Num']))
    stages.append([name, c, v, *stats(rows), l2(data['split','L2Cache'][j:102:6]), traffic[j]])
for key, table in [('layers',layers), ('stages',stages)]:
    save(out / (key+'.csv'), [dict(zip(table[0], r)) for r in table[1:]])
print('Full layer mean', stats(pipe[:17]), 'Gemma total us', sum(float(r[fields[0]]) for r in pipe))
for row in stages:
    print(row)

wb = xlsxwriter.Workbook(out / 'Gemma_Mega_op_summary.xlsx', {'strings_to_urls':False})
head = wb.add_format(dict(bold=True, font_color='white', bg_color='#16435D', valign='vcenter'))
note = wb.add_format(dict(font_color='#234056', bg_color='#EBF4F7', text_wrap=True, valign='vcenter'))


def sheet(name, desc, table, bars=()):
    ws = wb.add_worksheet(name)
    last = len(table[0])-1
    ws.merge_range(0,0,0,last,desc,note)
    ws.set_row(0,36)
    ws.write_row(1,0,table[0],head)
    ws.set_row(1,26)
    for j,h in enumerate(table[0]):
        ws.set_column(j,j, min(46,max(14,len(h)+5,2*len(h) if not h.isascii() else 0)))
    for i,r in enumerate(table[1:],2):
        ws.write_row(i,0,r)
    ws.freeze_panes(2,1)
    ws.autofilter(1,0,len(table),last)
    for j in bars:
        ws.conditional_format(2,j,len(table),j,dict(type='data_bar',bar_color='#63C2B3',min_type='num',min_value=0))


sheet('17层实测','950DT · B=1 · L=666 · LIBERO 第23帧（从0计）。耗时与流水来自同一次回放。L2 和操作量分别采集。活跃占比可重叠。',layers,[3,4,6,8])
sheet('分离路径六阶段','同帧分离路径的17层均值，用于定位阶段开销。Mega 内部没有独立的六段计时。GM→L1 按分块推算，包含 L2 命中。',stages,[3,4,6,8,11])
for name, desc, rows in [
    ('Gemma原表19条','最后两条是第18层 RMSNorm 和 QKV。时间戳保留为文本。',pipe),
    ('分离原表104条','同一帧独立采集，含最后两条 KV 路径。',data['split',metrics[0]]),
    *([("32组硬件计数", "独立采样，固定权重，5次采样的逐组中位数。每组1个Cube和2个Vector。", read(groups))] if groups else []),
    ('整图原表1268条','PipeUtilization。原始 CSV 单独提供。标记 N/A 或缺失的字段保留原值。',read(out/'mega_PipeUtilization_op_summary.csv'))]:
    def value(k,v):
        if 'Start Time' in k:
            return v.strip()
        try:
            return float(v)
        except ValueError:
            return v
    sheet(name,desc,[list(rows[0])] + [[value(k,v) for k,v in row.items()] for row in rows])
wb.close()
