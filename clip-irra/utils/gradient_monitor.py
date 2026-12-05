"""Isolated unweighted gallery gradients, measured before total clipping."""
import torch


def parameter_groups(model):
    groups={k:[] for k in ('A','B','C','D','Shared gallery','Image encoder','Text encoder',
                           'Image projection','Text projection','Overall gallery')}
    for name,p in model.scorer.named_parameters():
        prefix=name.split('.')[0]
        groups[prefix if prefix in 'ABCD' and len(prefix)==1 else 'Shared gallery'].append(p)
        groups['Overall gallery'].append(p)
    for name,p in model.backbone.named_parameters():
        if name.endswith('visual.proj'):
            key='Image projection'
        elif name.endswith('text_projection'):
            key='Text projection'
        elif '.visual.' in name:
            key='Image encoder'
        else:
            key='Text encoder'
        groups[key].append(p)
    return groups


def statistics(params, grads):
    values=[grads.get(id(p)) for p in params if p.requires_grad]
    valid=[g.detach().float() for g in values if g is not None]
    if not valid:
        return dict(l2=0.,mean=0.,maximum=0.,nonnull=0,zero=0,missing=len(values))
    l2=sum(g.square().sum().item() for g in valid)**0.5
    mean=sum(g.abs().sum().item() for g in valid)/sum(g.numel() for g in valid)
    maximum=max(g.abs().max().item() for g in valid)
    zero=sum(not bool(g.count_nonzero()) for g in valid)
    if not all(torch.isfinite(g).all() for g in valid):
        raise FloatingPointError('Nonfinite diagnostic gradient')
    return dict(l2=l2,mean=mean,maximum=maximum,nonnull=len(valid),zero=zero,missing=len(values)-len(valid))


class GradientMonitor:
    def __init__(self, model, logger):
        self.model=model
        self.groups=parameter_groups(model)
        self.logger=logger
        self.streak={}
        self.missing_streak={}
        self.score_summary=''

    def isolated(self, loss, scores):
        params=[p for p in self.model.parameters() if p.requires_grad]
        grad=torch.autograd.grad(loss,params+[scores],allow_unused=True,retain_graph=True)
        if grad[-1] is not None and not torch.isfinite(grad[-1]).all():
            raise FloatingPointError('Nonfinite score gradient')
        variance=scores.detach().float().var(-1,unbiased=False).mean().item()
        score_l2=grad[-1].float().norm().item() if grad[-1] is not None else 0.
        self.score_summary=f'score_var={variance:.3e} score_grad={score_l2:.3e}'
        return {id(p):g for p,g in zip(params,grad[:-1])}

    def report(self, isolated, raw_loss, weight, step):
        """Return dynamic diagnostics for the loss record; never print a separate table."""
        total={id(p):p.grad for p in self.model.parameters() if p.requires_grad}
        parts=[self.score_summary] if self.score_summary else []
        labels={'Shared gallery':'Shared','Overall gallery':'Gallery',
                'Image encoder':'ImgEnc','Text encoder':'TxtEnc',
                'Image projection':'ImgProj','Text projection':'TxtProj'}
        for name,params in self.groups.items():
            if not any(p.requires_grad for p in params):
                continue
            g=statistics(params,isolated); t=statistics(params,total)
            parts.append(f"{labels.get(name,name)}[g/w/t={g['l2']:.3e}/{abs(weight)*g['l2']:.3e}/{t['l2']:.3e};"
                         f"mean/max={g['mean']:.3e}/{g['maximum']:.3e};"
                         f"n/z/m={g['nonnull']}/{g['zero']}/{g['missing']};"
                         f"total_n/z/m={t['nonnull']}/{t['zero']}/{t['missing']}]")
            if weight!=0:
                self.streak[name]=self.streak.get(name,0)+1 if g['l2']==0 else 0
                self.missing_streak[name]=self.missing_streak.get(name,0)+1 if g['missing'] else 0
                if self.streak[name]>=3:
                    parts.append(f'WARN({labels.get(name,name)}: zero gallery gradient for {self.streak[name]} logged steps)')
                if self.missing_streak[name]>=3:
                    parts.append(f'WARN({labels.get(name,name)}: missing gallery gradients for {self.missing_streak[name]} logged steps)')
        return ' '.join(parts)
