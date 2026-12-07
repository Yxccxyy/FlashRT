"""Compare block libraries at identical addresses, including scratch and outputs."""
import argparse
import ctypes as C
import json
from pathlib import Path
import random
import numpy as np
import torch
import torch_npu
from flash_rt.npu.core.native_kernels import GemmaBlock950


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('libraries', nargs='+', help='name=path, first is the reference')
    parser.add_argument('--rows', type=int, default=666)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--rounds', type=int, default=40)
    args = parser.parse_args()
    torch.manual_seed(19)
    torch.set_num_threads(4)
    n = args.rows
    if not 513 <= n <= 768:
        parser.error('expected 513..768 rows')
    rng = random.Random(19)
    ops = {name: GemmaBlock950.try_create(C.CDLL(path)).launch
           for name, path in (spec.split('=', 1) for spec in args.libraries)}
    ref = next(iter(ops))
    order = list(ops)
    if args.reverse:
        order.reverse()

    def rand(*shape, scale=1.0):
        return torch.randn(*shape).mul_(scale).bfloat16().npu()

    x, gamma = rand(n, 2048), rand(2048)
    angles = torch.randn(n,128).repeat(1,2)
    cos, sin = angles.cos().npu(), angles.sin().npu()
    k, v = rand(n+50,256), rand(n+50,256)
    y, scratch = torch.empty_like(x), x.new_empty(n,20480)
    w = [rand(ch,2048,scale=2048**-0.5) for ch in (2560,2048,32768,16384)]
    weights = [[p.clone() for p in w] for _ in range(17)]
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        def launch(name, layer):
            q,o,gu,d = weights[layer]
            tensors = (x,gamma,q,cos,sin,k,v,o,gamma,gu,d,y,scratch)
            if ops[name](stream.npu_stream, *(t.data_ptr() for t in tensors), n):
                raise RuntimeError(name)
        launch(ref, 0)
        expected = [t.cpu().view(torch.int16) for t in (y,k,v)]
        graphs = {}
        for name in order:
            print('checking',name,flush=True)
            for _ in range(3):
                y.fill_(float('nan'))
                k[:n].fill_(float('nan'))
                v[:n].fill_(float('nan'))
                launch(name, 0)
                for t,r in zip((y,k,v),expected):
                    if not torch.equal(t.cpu().view(torch.int16),r):
                        raise AssertionError(name)
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):
                for layer in range(17):
                    launch(name,layer)
            graphs[name]=g
        samples={name:[] for name in ops}
        start,end=(torch.npu.Event(enable_timing=True) for _ in range(2))
        for i in range(args.rounds+5):
            rng.shuffle(order)
            for name in order:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i>=5:
                    samples[name].append(start.elapsed_time(end)*1000/17)
        result={'rows':n,'rounds':args.rounds,'reverse':args.reverse,'us':{}}
        for name,values in samples.items():
            result['us'][name]=dict(zip(('p10','p50','p90'),np.percentile(values,[10,50,90]).tolist()))
            result['us'][name]['paired_saved']=float(np.median(np.subtract(samples[ref],values)))
        print(result,flush=True)
        args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
