import torch
from torch import nn
import torch.nn.functional as F
from .context import group_sum, group_argmax


def mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


def null_pool(logits, mask=None):
    if mask is not None:
        logits = logits.masked_fill(~mask, -torch.inf)
    w = torch.cat((logits, torch.zeros_like(logits.sum(-1, keepdim=True))), -1)
    # sum of masked -inf logits can be -inf, but zeros_like remains exactly zero.
    w = w.softmax(-1)
    return w[..., :-1], w[..., -1:]


def safe_std(var, eps):
    # Avoid sqrt'(0) producing NaNs on constant neighborhoods.
    return var.clamp_min(eps**2).sqrt() * (var > 0).to(var.dtype)


class ComponentA(nn.Module):
    def __init__(self, h, width):
        super().__init__()
        self.net = mlp(10, width, h)

    def forward(self, z, v, ctx, eps):
        c, counts = ctx.clusters, ctx.counts
        C = len(counts)
        n = counts[c] - 1
        den = n.clamp_min(1)
        valid = n > 0
        mean = (group_sum(z, c, C)[:, c] - z) / den
        var = (group_sum(z.square(), c, C)[:, c] - z.square()) / den - mean.square()
        sd = safe_std(var, eps)
        _, best = group_argmax(z, c, C)
        rows = torch.arange(len(c), device=v.device)
        masked = z.masked_fill(best[:, c] == rows, -torch.inf)
        _, second = group_argmax(masked, c, C)
        maxidx = torch.where(best[:, c] == rows, second[:, c], best[:, c])
        mx = z.gather(1, maxidx.clamp_max(len(c)-1)).masked_fill(~valid, 0)
        mean = mean.masked_fill(~valid, 0)
        sd = sd.masked_fill(~valid, 0)
        peers = (group_sum(v[None], c, C)[0, c] - v) / den[:, None]
        cohesion = peers.norm(dim=-1)
        aff = (v * F.normalize(peers, dim=-1, eps=eps)).sum(-1)
        margin = (v * (ctx.centroids[c] - ctx.centroids[ctx.alternative])).sum(-1)
        size = torch.log1p(n.float()) / torch.log1p(v.new_tensor(len(c)))
        expand = lambda x: x[None].expand_as(z)
        x = torch.stack((z, mean, sd, mx, z-mean, expand(aff), expand(cohesion),
                         expand(size), expand(valid.float()), expand(margin)), -1)
        return self.net(x)


def live_affinities(v, ctx, chunk):
    # Selection is detached; affinity values are differentiable for joint training.
    if not v.requires_grad:
        return ctx.affinities
    return torch.cat([(v[a:a+chunk, None] * v[j]).sum(-1)
                      for a in range(0, len(v), chunk)
                      for j in [ctx.neighbors[a:a+chunk]]], 0)


class ComponentB(nn.Module):
    def __init__(self, h, width, edge):
        super().__init__()
        self.edge = mlp(9, max(32, edge*2), edge)
        self.attention = nn.Linear(edge, 1)
        self.update = mlp(h*2+edge*2+2, width, h)

    def forward_chunk(self, H, z, r, density, std, ctx, start, end, k_config, eps):
        j = ctx.neighbors[start:end]
        b, n = z.shape
        k = j.shape[1]
        hi = H[:, start:end]
        if k == 0:
            zero = H.new_zeros(b, end-start, self.edge[-1].out_features)
            p = H.new_zeros(b, end-start, H.shape[-1]+zero.shape[-1])
            null = H.new_ones(b, end-start, 1)
            weights = H.new_zeros(b, end-start, 0)
        else:
            rr = r[start:end]
            zi = z[:, start:end, None].expand(b, end-start, k)
            zj = z[:, j]
            expand = lambda x: x[None].expand_as(zi)
            rank = (torch.arange(1, k+1, device=z.device).float()/k_config)[None].expand_as(rr)
            same = ctx.clusters[j] == ctx.clusters[start:end, None]
            x = torch.stack((expand(rr), expand((rr-density[start:end,None]) / std[start:end,None].clamp_min(eps)),
                             expand(rank), expand(ctx.reciprocal[start:end].float()), zi, zj, zj-zi,
                             expand(same.float()), expand(density[j])), -1)
            e = self.edge(x)
            weights, null = null_pool(self.attention(e).squeeze(-1))
            p = (weights[..., None]*torch.cat((e, H[:, j]), -1)).sum(-2)
            zero = e.amax(-2)
        fraction = torch.full_like(null, k/k_config)
        return hi + self.update(torch.cat((hi, p, zero, null, fraction), -1)), weights, null.squeeze(-1)

    def forward(self, H, z, v, ctx, args, run_chunk):
        r = live_affinities(v, ctx, args.gallery_chunk_size)
        k = r.shape[1]
        density = r.mean(-1) if k else v.new_zeros(len(v))
        std = r.std(-1, unbiased=False) if k else v.new_zeros(len(v))
        out = []
        for a in range(0, len(v), args.gallery_chunk_size):
            end = min(len(v), a+args.gallery_chunk_size)
            def fn(H, z, r, density, std, a=a, end=end):
                return self.forward_chunk(H,z,r,density,std,ctx,a,end,args.gallery_neighbors,args.score_eps)
            out.append(run_chunk(fn,H,z,r,density,std))
        return tuple(torch.cat([x[i] for x in out], 1) for i in range(3))


def competitive_refs(z, ctx, external):
    # At most external distinct other clusters and one same-cluster candidate.
    with torch.no_grad():
        c = ctx.clusters
        b,n = z.shape
        C = len(ctx.counts)
        best_scores, best = group_argmax(z, c, C)
        rows = torch.arange(n, device=z.device)
        _, second = group_argmax(z.masked_fill(best[:,c] == rows, -torch.inf), c, C)
        same = torch.where(best[:,c] == rows, second[:,c], best[:,c])
        # Stable score ties prefer the smaller cluster index.
        topc = best_scores.argsort(dim=-1,descending=True,stable=True)[:,:min(C,external+1)]
        allowed = topc[:,None,:] != c[None,:,None]
        # Sort valid external clusters first while preserving score order.
        pos = torch.arange(topc.shape[-1], device=z.device)[None,None,:].expand_as(allowed)
        take = torch.where(allowed, pos, pos+topc.shape[-1]).argsort(-1)[...,:external]
        other = best.gather(1, topc)[:,None,:].expand(b,n,-1).gather(-1,take)
        other = other.masked_fill(~allowed.gather(-1,take), n)
        refs = torch.cat((other, same[...,None]), -1)
        return refs.clamp_max(n-1), refs < n


def fixed_support_weights(v, ctx, args, batch):
    r = live_affinities(v,ctx,args.gallery_chunk_size)
    w, null = null_pool(r / args.gallery_support_temperature)
    return w[None].expand(batch,-1,-1), null.squeeze(-1)[None].expand(batch,-1)


def support_vectors(v, weights, ctx, args, run_chunk):
    out=[]
    for a in range(0,len(v),args.gallery_chunk_size):
        j=ctx.neighbors[a:a+args.gallery_chunk_size]
        def fn(v,w,j=j):
            return F.normalize(torch.einsum('bnk,nkd->bnd', w, v[j]), dim=-1, eps=args.score_eps)
        out.append(run_chunk(fn,v,weights[:,a:a+len(j)]))
    return torch.cat(out,1)


class ComponentC(nn.Module):
    def __init__(self,h,width):
        super().__init__()
        self.pair = mlp(2*h+12,width,h)
        self.attention = nn.Linear(h,1)
        self.update = mlp(3*h+1,width,h)

    def forward(self,H,z,v,p,null,ctx,args,run_chunk):
        refs,mask = competitive_refs(z,ctx,args.gallery_competitors)
        B,N=z.shape
        out=[]
        for a in range(0,N,args.gallery_chunk_size):
            end=min(N,a+args.gallery_chunk_size)
            j=refs[:,a:end]; valid=mask[:,a:end]
            def fn(H,z,v,p,null,j=j,valid=valid,a=a,end=end):
                b=torch.arange(B,device=z.device)[:,None,None]
                hi=H[:,a:end]; hj=H[b,j]
                vi=v[a:end][None,:,None,:]; vj=v[j]
                pi=p[:,a:end,None]; pj=p[b,j]
                zi=z[:,a:end,None].expand_as(j); zj=z[b,j]
                dot=lambda x,y:(x*y).sum(-1).expand_as(zi)
                t=1-null
                x=torch.stack((zi,zj,zi-zj,dot(vi,vj),dot(vi,pi),dot(vj,pj),
                               dot(vj,pi),dot(vi,pj),dot(pi,pj),
                               (ctx.clusters[a:end][None,:,None]==ctx.clusters[j]).float(),
                               t[:,a:end,None].expand_as(zi),t[b,j]),-1)
                e=self.pair(torch.cat((hi[:,:,None,:].expand_as(hj),hj,x),-1))
                weights,nul=null_pool(self.attention(e).squeeze(-1),valid)
                pooled=(weights[...,None]*e).sum(-2)
                mx=e.masked_fill(~valid[...,None],-torch.inf).amax(-2)
                mx=torch.where(valid.any(-1,keepdim=True),mx,torch.zeros_like(mx))
                return hi+self.update(torch.cat((hi,pooled,mx,nul),-1))
            out.append(run_chunk(fn,H,z,v,p,null))
        return torch.cat(out,1)


class ComponentD(nn.Module):
    def __init__(self,h,gate_width):
        super().__init__()
        self.gate=mlp(3*h+4,gate_width,1)

    def forward(self,H,z,null,ctx):
        c=ctx.clusters; counts=ctx.counts; C=len(counts)
        avg=group_sum(H,c,C)/counts[None,:,None]
        all_h=avg.mean(1)
        # Per cluster mean of top three (or fewer) scores.
        with torch.no_grad():
            # Membership is discrete; selected score values below remain differentiable.
            rem=z.detach(); selected=[]
            for _ in range(3):
                _,idx=group_argmax(rem,c,C)
                selected.append(idx)
                valid=idx < z.shape[1]
                # Invalid indices may collide with a valid last image. Mask via one-hot scatter add.
                excluded=torch.zeros_like(rem).scatter_add(1,idx.clamp_max(z.shape[1]-1),valid.float()).bool()
                rem=rem.masked_fill(excluded,-torch.inf)
        sel=torch.stack(selected,-1)
        valid=sel<z.shape[1]
        b=z.gather(1,sel.clamp_max(z.shape[1]-1).flatten(1)).view_as(sel)
        b=(b*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        pi=b.softmax(-1)
        query_h=(pi[...,None]*avg).sum(1)
        if C>1:
            top=b.topk(2,dim=-1).values
            gap=top[:,0]-top[:,1]
            entropy=-(pi*pi.clamp_min(1e-12).log()).sum(-1)/__import__('math').log(C)
        else:
            gap=entropy=torch.zeros_like(b[:,0])
        null_avg=(group_sum(null,c,C)/counts[None]).mean(-1)
        d=torch.stack((b.std(-1,unbiased=False),gap,entropy,null_avg),-1)
        g=torch.cat((all_h,query_h,d),-1)[:,None].expand(-1,H.shape[1],-1)
        return H*self.gate(torch.cat((H,g),-1)).sigmoid()
