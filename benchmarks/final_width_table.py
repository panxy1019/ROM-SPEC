import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from benchmarks.final_tree_table import main as primary_table

def main():
    primary_table()
    raw=json.loads(Path('results/final-tree/matched.json').read_text())
    assert raw['complete']
    lines=['','### Width-matched negative control','',
    'For each batch size and dataset, shift the donor index by half of the 32-prompt block and shuffle that disjoint donor batch’s observed certified width histogram using a fixed seed. Cycle through its widths on the recipient batch, with both error-based pruning decisions disabled. This preserves the distribution of supplied budgets across batches and breaks the association between a recipient’s error estimates and its decisions. Early termination and unequal verifier round counts permit small differences in realized row-pass budgets. Both arms were remeasured with alternating order.','',
    '| B | Arm | Physical queries / row-pass | Accepted / row-pass | τ | Actual committed / row-pass | Tokens/s |','|---:|---|---:|---:|---:|---:|---:|']
    claims=[]
    fig,axs=plt.subplots(1,2,figsize=(8,3.1),constrained_layout=True)
    for b in (1,4):
        arms={}
        m={}
        for arm in ('dynamic','matched'):
            rows=[r for r in raw['rows'] if r['b']==b and r['arm']==arm]
            assert len(rows)*b==64
            arms[arm]=rows
            total=lambda key:sum(r['stats'][key] for r in rows)
            p=b*total('verify_calls')
            av=total('matched_draft')/p
            q=total('verify_scheduled_row_tokens')/p
            m[arm]=q
            lines.append(f'| {b} | {arm} | {q:.3f} | {av:.3f} | {1+av:.3f} | {total("committed_by_verification")/p:.3f} | {2048/total("wall_seconds"):.2f} |')
            for ax,val in zip(axs,[q,av]):
                ax.scatter((0 if arm=='dynamic' else 1)+(-.06 if b==1 else .06),val,marker='o' if b==1 else 's',color='C0' if b==1 else 'C1',label=f'B={b}' if arm=='dynamic' else None)
        assert [r['ids'] for r in arms['dynamic']]==[r['ids'] for r in arms['matched']]
        logs=np.log([m['stats']['wall_seconds']/d['stats']['wall_seconds'] for d,m in zip(arms['dynamic'],arms['matched'])])
        rng=np.random.default_rng(20261203)
        strata=np.array_split(logs,2)
        boots=np.mean([rng.choice(x,(10000,len(x))).mean(1) for x in strata],axis=0)
        lo,hi=np.exp(np.quantile(boots,[.025,.975]))
        claims.append(f'At B={b} the relative query mismatch (control / dynamic minus one) was {100*(m["matched"]/m["dynamic"]-1):+.2f}%. Paired dynamic/control throughput ratio was {np.exp(logs.mean()):.3f}× (stratified 95% interval {lo:.3f}–{hi:.3f}).')
    lines+=['',*claims,'','The raw control replay is in `results/final-tree/matched.json`. All rows retain the donor and recipient prompt IDs.','']
    for ax,label in zip(axs,['Physical queries / row-pass','Accepted drafts / row-pass']):
        ax.set_xticks([0,1],['Dynamic','Width-matched'])
        ax.set_ylabel(label)
        ax.legend(frameon=False)
        ax.grid(axis='y',alpha=.2)
    root=Path('results/paper_artifacts')
    for ext in ('png','svg'): fig.savefig(root/f'final_tree_width_control.{ext}',dpi=180)
    with (root/'final_tree_ablation.md').open('a') as f: f.write('\n'.join(lines))
if __name__=='__main__': main()
