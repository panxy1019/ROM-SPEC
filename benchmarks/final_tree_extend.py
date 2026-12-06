"""Three interleaved discovery policies on identical A40 prompt batches."""
import itertools
import json
import sys
from pathlib import Path
import torch
from benchmarks import paired_rom as p, final_naive_tree as naive
from benchmarks.run_refined_quality import timing_options
from src.budgeted_beam import _roll_budgeted
from src.target_graph import TargetGraphArena

def main():
    base=json.loads(Path('results/certified-tree/tree-budgeted-dynamic16-28-original-b1.json').read_text())
    sys.argv=[sys.argv[0],*timing_options(base),'--output','results/final-tree/offset68.json','--datasets','gsm8k','humaneval','--batch-size','1','4','--limit','12','--offset-per-dataset','68','--max-new-tokens','32']
    a=p.parse_args()
    dev=torch.device('cuda:0')
    torch.set_float32_matmul_precision('highest')
    decode,vsha=p.verifier_decoder(a)
    model,tok=p.load_model(a.model,a.dtype,dev,a.attn_implementation)
    rom,meta=p.load_rom(a,dev)
    cert=p.configure_tree(rom,meta,a,dev)
    mode,backend=rom._compile_settings
    arms={'dynamic':rom._compiled_budgeted_tree,'fixed':torch.compile(_roll_budgeted,mode=mode,backend=backend,fullgraph=True),'heuristic':torch.compile(naive._roll_budgeted,mode=mode,backend=backend,fullgraph=True)}
    suites,data=p.load_suites(a.datasets,12,a.batch_size,68)
    rows=next(iter(suites.values()))
    pad=p.pad_id_for(tok,p.stop_ids(model,tok))
    out=dict(complete=False,settings=meta,source=data,verifier=vsha,script=p.file_digest(Path(__file__)),heuristic=p.file_digest(Path(naive.__file__)),budget=32,rows=[])
    orders=list(itertools.permutations(arms))
    for b in a.batch_size:
        arena=TargetGraphArena(model,b,512,[4,8,16,25,28,33,49])
        for i in range(-1,len(rows)//b):
            group=rows[max(i,0)*b:(max(i,0)+1)*b]
            batch=p.group_prompts(tok,group,pad)
            for arm in orders[i%6]:
                rom._compiled_budgeted_tree=arms[arm]
                tokens,stats=p.measure(model,decode,rom,batch,dev,32,a.k,True,tree_certificate=cert,
                    tree_prune_ratio=None if arm=='heuristic' else a.tree_prune_ratio,fixed_shortlist=a.fixed_shortlist,
                    tree_protected_depth=a.tree_protected_depth,tree_rank_routing=a.tree_rank_routing,target_graph=arena)
                if i>=0:
                    out['rows'].append(dict(ids=[r['id'] for r in group],dataset=group[0]['dataset'],b=b,i=i,arm=arm,stats=stats,tokens=tokens.tolist()))
            p.save_json(a.output,out)
            if i%8==0: print('batch',b,i,flush=True)
        del arena
    out['complete']=True
    p.save_json(a.output,out)
if __name__=='__main__':
    with torch.inference_mode(): main()
