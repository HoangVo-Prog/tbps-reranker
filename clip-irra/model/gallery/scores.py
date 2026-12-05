import torch
import torch.nn.functional as F


def normalize_scores(scores, mode='zscore', eps=1e-6):
    x = scores.float()
    if mode == 'none':
        return x
    if mode == 'zscore':
        return (x - x.mean(-1, keepdim=True)) / x.std(
            -1, unbiased=False, keepdim=True).clamp_min(eps)
    if mode == 'minmax':
        lo = x.amin(-1, keepdim=True)
        return (x - lo) / (x.amax(-1, keepdim=True) - lo).clamp_min(eps)
    if mode == 'l2':
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    raise ValueError(f'Unknown normalization: {mode}')


def fuse_scores(global_scores, gallery_scores, weight, mode='none', eps=1e-6):
    if not 0 <= weight <= 1:
        raise ValueError('gallery weight must be in [0,1]')
    # Exact boundaries preserve even floating-point ties in the original ranking.
    if weight == 0:
        return global_scores
    if weight == 1:
        return gallery_scores
    if mode == 'none':
        return (1-weight)*global_scores + weight*gallery_scores
    return ((1-weight)*normalize_scores(global_scores, mode, eps)
            + weight*normalize_scores(gallery_scores, mode, eps))


def multi_positive_ce(scores, mask, temperature):
    counts = mask.sum(-1)
    if not counts.gt(0).all():
        raise ValueError('Every training query must have a gallery positive')
    log_probs = F.log_softmax(scores.float() / temperature, dim=-1)
    return -(log_probs.masked_fill(~mask, 0).sum(-1) / counts).mean()


def gallery_loss(global_scores, gallery_scores, positive_mask, args):
    if args.score_norm == 'none':
        z, g = global_scores.float(), gallery_scores.float()
    else:
        z = normalize_scores(global_scores, args.score_norm, args.score_eps)
        g = normalize_scores(gallery_scores, args.score_norm, args.score_eps)
    def ce(x):
        return multi_positive_ce(x, positive_mask, args.gallery_temperature)
    mode = args.gallery_loss_mode
    if mode == 'gallery':
        return ce(g)
    if mode == 'fused':
        w = args.train_gallery_weight
        return ce((1-w)*z + w*g)
    if mode == 'full_fusion':
        # Optional deterministic training ablation: all configured weights,
        # with one scorer forward. w=0 is constant w.r.t. the scorer.
        return torch.stack([ce((1-w)*z + w*g)
                            for w in args.train_gallery_weights]).mean()
    raise ValueError(f'Unsupported gallery loss mode: {mode}')
