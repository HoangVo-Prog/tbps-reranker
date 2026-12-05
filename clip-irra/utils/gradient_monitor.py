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

    def isolated(self, loss, scores):
        params=[p for p in self.model.parameters() if p.requires_grad]
        grad=torch.autograd.grad(loss,params+[scores],allow_unused=True,retain_graph=True)
        if grad[-1] is not None and not torch.isfinite(grad[-1]).all():
            raise FloatingPointError('Nonfinite score gradient')
        self.logger.info('gallery score variance=%.6g, score grad L2=%.6g',
                         scores.detach().float().var(-1,unbiased=False).mean().item(),
                         grad[-1].float().norm().item() if grad[-1] is not None else 0.)
        return {id(p):g for p,g in zip(params,grad[:-1])}

    def report(self, isolated, raw_loss, weight, step):
        total={id(p):p.grad for p in self.model.parameters() if p.requires_grad}
        self.logger.info('[Gallery Gradients] step=%d gallery_loss=%.6f weighted_gallery_loss=%.6f',
                         step,raw_loss.item(),weight*raw_loss.item())
        self.logger.info('%-19s %12s %12s %12s %12s %12s %12s %s', 'Module','Params','GalleryL2','WeightedL2','TotalL2','MeanAbs','MaxAbs','NonNull/Zero/Missing')
        for name,params in self.groups.items():
            if not params:
                self.logger.info('%-19s DISABLED',name)
                continue
            trainable=sum(p.numel() for p in params if p.requires_grad)
            if not trainable:
                self.logger.info('%-19s FROZEN (%s params)',name,sum(p.numel() for p in params))
                continue
            g=statistics(params,isolated); t=statistics(params,total)
            self.logger.info('%-19s %12d %12.3e %12.3e %12.3e %12.3e %12.3e %d/%d/%d (total %d/%d/%d)',
                             name,trainable,g['l2'],abs(weight)*g['l2'],t['l2'],g['mean'],g['maximum'],
                             g['nonnull'],g['zero'],g['missing'],t['nonnull'],t['zero'],t['missing'])
            if weight==0:
                self.logger.info('%s: gallery loss intentionally disabled',name)
            else:
                self.streak[name]=self.streak.get(name,0)+1 if g['l2']==0 else 0
                self.missing_streak[name]=self.missing_streak.get(name,0)+1 if g['missing'] else 0
                if self.streak[name]>=3:
                    self.logger.warning('%s: no gallery gradient for %d logged steps; check degenerate context, initialization or score invariance',name,self.streak[name])
                if self.missing_streak[name]>=3:
                    self.logger.warning('%s: missing gallery gradients for %d logged steps; empty evidence sets can intentionally bypass edge modules',name,self.missing_streak[name])
        self.logger.info('A zero shared-head bias gradient is expected with raw softmax CE or shift-invariant zscore/minmax normalization; near-zero initial corrections may also yield small gradients.')
