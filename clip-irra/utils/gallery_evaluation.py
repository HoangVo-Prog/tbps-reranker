"""Single scoring pass, full-gallery fusion sweep, ITSELF-style logging."""
import json
import time
from pathlib import Path
import torch
from model.gallery.scores import normalize_scores


METRICS=('R1','R5','R10','mAP','mINP','rSum')


def metric_row(scores,qids,gids):
    # Use the repository's original metric definitions in real runs.
    from utils.metrics import rank
    if not len(gids):
        raise ValueError('Empty gallery')
    # rank assumes every query has a positive. Provide a clear error.
    cmc,ap,inp,_=rank(scores,qids.cpu(),gids.cpu(),max_rank=10,get_mAP=True)
    return [float(cmc[min(k,len(cmc))-1]) for k in (1,5,10)]+[float(ap),float(inp)]


def fusion_rows(global_scores,gallery_scores,weights,mode,eps):
    yield 'global-t2i',None,global_scores
    if gallery_scores is None:
        return
    if mode=='none':
        z,g=global_scores,gallery_scores
    else:
        z=normalize_scores(global_scores,mode,eps)
        g=normalize_scores(gallery_scores,mode,eps)
    for w in weights:
        # Raw endpoints ensure exact original-only and gallery-only ordering.
        fused=global_scores if w==0 else gallery_scores if w==1 else (1-w)*z+w*g
        yield f'global+gallery({w:g})-t2i',w,fused


def format_table(rows):
    headers=['task',*METRICS]
    cells=[[task,*[f'{v:.2f}' for v in values]] for task,_,values in rows]
    try:
        from prettytable import PrettyTable
    except ImportError:
        # Allows pure-feature diagnostics in minimal CPU environments.
        widths=[max(len(r[i]) for r in [headers,*cells]) for i in range(len(headers))]
        border='+'+'+'.join('-'*(w+2) for w in widths)+'+'
        def line(r,header=False):
            return '| '+' | '.join(x.center(w) if header or i else x.ljust(w)
                                  for i,(x,w) in enumerate(zip(r,widths)))+' |'
        return '\n'.join([border,line(headers,True),border,*[line(r) for r in cells],border])
    table=PrettyTable(headers)
    table.align['task']='l'
    for r in cells:
        table.add_row(r)
    return str(table)


@torch.no_grad()
def evaluate_features(scorer,v,q,context,qids,gids,args,logger,epoch,dataset,output_dir,split='test'):
    start=time.monotonic()
    if scorer is not None:
        scorer.eval()
    totals={}
    # Stream query batches. Each [B,N] pair of score matrices is computed once
    # and reused for all weights; no per-weight feature/scorer recomputation.
    qids=torch.as_tensor(qids,dtype=torch.long)
    gids=torch.as_tensor(gids,dtype=torch.long)
    for a in range(0,len(q),args.gallery_eval_query_batch_size):
        query=q[a:a+args.gallery_eval_query_batch_size]
        s=query @ v.T
        g=scorer(query,v,s,context) if scorer is not None else None
        if not torch.isfinite(s).all() or (g is not None and not torch.isfinite(g).all()):
            raise FloatingPointError('Nonfinite retrieval scores')
        original_vals=None
        for task,w,fused in fusion_rows(s,g,args.gallery_weights,args.score_norm,args.score_eps):
            vals=original_vals if w==0 else metric_row(fused,qids[a:a+len(query)],gids)
            if w is None:
                original_vals=vals
            if task not in totals:
                totals[task]=(w,[0.]*5)
            for i,val in enumerate(vals):
                totals[task][1][i]+=val*len(query)
    rows=[]
    for task,(w,acc) in totals.items():
        vals=[x/len(q) for x in acc]
        rows.append((task,w,vals+[sum(vals[:3])]))
    logger.info('Evaluation %s/%s: gallery=%d queries=%d scoring+metrics=%.3fs\n%s',
                dataset,split,len(v),len(q),time.monotonic()-start,format_table(rows))
    if output_dir:
        path=Path(output_dir)/'gallery_metrics.jsonl'; path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a',encoding='utf-8') as f:
            for task,w,values in rows:
                row=dict(epoch=epoch,source_dataset=args.dataset_name,evaluation_dataset=dataset,
                         split=split,backbone=args.pretrain_choice,img_size=list(args.img_size),
                         stride_size=args.stride_size,active_components=list(args.gallery_components),
                         gallery_weight=w,score_norm=args.score_norm,task=task,**dict(zip(METRICS,values)))
                f.write(json.dumps(row)+'\n')
    return rows
