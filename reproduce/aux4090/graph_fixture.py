"""Measure projection arithmetic and CUDA graph replay with locally generated BF16 fixtures."""
import json
from pathlib import Path
from statistics import median
import torch

@torch.inference_mode()
def main():
    root=Path(__file__).resolve().parent
    torch.manual_seed(812067)
    device=torch.device("cuda",0)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("A BF16-capable auxiliary device is required")
    props=torch.cuda.get_device_properties(device)
    dtype=torch.bfloat16
    observations=[]
    geometries=[("full_4096_vocab_151936",4096,151936),
                ("projected_2048_vocab_151936",2048,151936),
                ("projected_1024_vocab_32768",1024,32768),
                ("projected_512_vocab_32768",512,32768)]
    for name,rank,vocab in geometries:
        head=torch.randn(vocab,rank,device=device,dtype=dtype)
        project=torch.randn(4096,rank,device=device,dtype=dtype) if rank<4096 else None
        for batch in (1,4,16):
            for slots in (1,7):
                known=torch.randn(batch*slots,4096,device=device,dtype=dtype)
                def function():
                    latent=known@project if project is not None else known
                    return latent@head.T
                for _ in range(5):
                    want=function()
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output=function()
                graph.replay()
                torch.testing.assert_close(output,want,atol=0.,rtol=0.)
                traces={"eager":[],"capture_replay":[]}
                choices=(("eager",function),("capture_replay",graph.replay))
                for rep in range(9):
                    for label,step in choices if rep%2==0 else reversed(choices):
                        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        begin.record()
                        for _ in range(12):
                            step()
                        end.record()
                        end.synchronize()
                        traces[label].append(begin.elapsed_time(end)/12)
                observations.append(dict(geometry=name,batch=batch,parallel_slots=slots,rank=rank,
                                         vocabulary=vocab,ms={k:median(v) for k,v in traces.items()},repeats=traces))
                del graph,output,want,known
        del head,project
    result=dict(name=props.name,device_bytes=props.total_memory,torch=torch.__version__,cuda=torch.version.cuda,
                receipts=observations,scope="Locally generated synthetic BF16 matrices. Projection head latency and "
                       "actual CUDA Graph equivalence on the RTX 4090.")
    (root/"projection_4090.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"geometry_cells":len(observations),"graph_replay_check":True,
                      "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                      "device":props.name}),flush=True)

if __name__=="__main__":
    main()
