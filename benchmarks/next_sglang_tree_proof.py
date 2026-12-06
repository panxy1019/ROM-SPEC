"""Verify the fixed-cap adapter's tree, padding, per-row positions and greedy linkage."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import torch

from benchmarks.next_sglang_rom import tree_geometry
from src.verify import _Proposal


def trial(cap,gpu):
    device="cuda" if gpu else "cpu"
    trees=[_Proposal([11,13,17,21,22],[-1,0,0,2,1]),_Proposal([37,41,43],[-1,0,1])]
    prefix=[3,11]
    tokens,mask,positions,index,first,sibling=tree_geometry(trees,prefix,cap,device)
    assert index.tolist()==[list(range(cap)),list(range(cap,2*cap))]
    assert positions.reshape(2,cap)[0,:5].tolist()==[3,4,4,5,5]
    assert positions.reshape(2,cap)[1,:3].tolist()==[11,12,13]
    assert first.tolist()[0][:5]==[1,4,3,-1,-1]
    assert sibling.tolist()[0][:5]==[-1,2,-1,-1,-1]
    assert first.tolist()[1][:3]==[1,2,-1]
    mask0=mask[:cap*(prefix[0]+cap)].reshape(cap,prefix[0]+cap)
    assert mask0[3].nonzero().flatten().tolist()==[0,1,2,3,5,6]
    assert mask0[5].nonzero().flatten().tolist()==[0,1,2,8]
    mask1=mask[cap*(prefix[0]+cap):].reshape(cap,prefix[1]+cap)
    assert mask1[1].nonzero().flatten().tolist()==list(range(13))
    assert first[0,3].item()==-1 and first[1,1].item()==2
    if gpu:
        from sgl_kernel.speculative import verify_tree_greedy
        from sgl_kernel import rmsnorm
        from benchmarks.next_sglang_compat import configure
        configure()
        x=torch.ones((2,128),device=device,dtype=torch.bfloat16)
        w=torch.ones((128,),device=device,dtype=x.dtype)
        torch.testing.assert_close(rmsnorm(x,w),x,rtol=0,atol=0)
        winners=torch.full((2,cap),0,dtype=torch.int64,device=device)
        winners[0,:5]=torch.tensor([17,22,21,0,77],device=device)
        winners[1,:3]=torch.tensor([49,43,51],device=device)
        output=torch.full((2*cap+1,),-1,dtype=torch.int32,device=device)
        used=torch.full((2,cap),-1,dtype=torch.int32,device=device)
        counts=torch.empty((2,),dtype=torch.int32,device=device)
        verify_tree_greedy(predicts=output,accept_index=used,accept_token_num=counts,
                           candidates=tokens.reshape(2,cap),retrive_index=index,retrive_next_token=first,
                           retrive_next_sibling=sibling,target_predict=winners)
        assert counts.tolist()==[2,0]
        assert used[0,:4].tolist()==[0,2,3,-1] and used[1,:2].tolist()==[cap,-1]
        assert output[used[used!=-1]].tolist()==[17,21,0,49]
    return dict(cap=cap,layout=True,upstream_greedy_kernel=gpu)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--cap",type=int,choices=(8,16,28))
    args=parser.parse_args()
    if args.gpu and "ROM_SGLANG_ROOT" not in os.environ:
        completed=subprocess.run(["bash","-c",
            'source reproduce/sglang-env.sh; exec "$python" -m benchmarks.next_sglang_tree_proof --gpu'])
        raise SystemExit(completed.returncode)
    caps=(args.cap,) if args.cap is not None else (16,28)
    results=[trial(cap,args.gpu) for cap in caps]
    path=Path(os.environ["ROM_NEXT_RUN"])/"tree_contract.json"
    path.write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    main()
