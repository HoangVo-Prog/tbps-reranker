import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .components import (ComponentA,ComponentB,ComponentC,ComponentD,mlp,
                         fixed_support_weights,support_vectors)
from .scores import normalize_scores


class GalleryScorer(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.args=args
        self.active=tuple(args.gallery_components)
        h=args.gallery_hidden_dim; width=args.gallery_mlp_width
        if not self.active:
            return
        # Standalone paths do not instantiate any disabled components.
        if 'A' in self.active:
            self.A=ComponentA(h,width)
        else:
            self.adapter=mlp(1,width,h)
        if 'B' in self.active:
            self.B=ComponentB(h,width,args.gallery_edge_dim)
        if 'C' in self.active:
            self.C=ComponentC(h,width)
        if 'D' in self.active:
            self.D=ComponentD(h,args.gallery_gate_width)
        self.head=nn.Linear(h,1)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.head.weight,std=0.001)
        for name in ('B','C'):
            if hasattr(self,name):
                nn.init.normal_(getattr(self,name).attention.weight,std=0.001)
        if hasattr(self,'D'):
            nn.init.constant_(self.D.gate[-1].bias,2.2)

    def _chunk(self,fn,*inputs):
        if self.training and torch.is_grad_enabled() and self.args.gallery_activation_checkpoint:
            return checkpoint(fn,*inputs,use_reentrant=False)
        return fn(*inputs)

    def forward(self,query_features,gallery_features,global_scores,gallery_context):
        if not self.active:
            return global_scores
        # Default raw cosine scores; explicit legacy modes keep their historical input.
        z=(global_scores.float() if self.args.score_norm=='none' else
           normalize_scores(global_scores,'zscore',self.args.score_eps))
        v=gallery_features.float()
        ctx=gallery_context
        if ctx is None or len(ctx.clusters)!=len(v):
            raise ValueError('Gallery context missing or incompatible with gallery')
        H=self.A(z,v,ctx,self.args.score_eps) if hasattr(self,'A') else self.adapter(z[...,None])
        if hasattr(self,'B'):
            H,w,null=self.B(H,z,v,ctx,self.args,self._chunk)
        elif hasattr(self,'C'):
            w,null=fixed_support_weights(v,ctx,self.args,len(z))
        else:
            # D without B/C uses cluster peer availability as the null proxy.
            null=(ctx.counts[ctx.clusters]==1).float()[None].expand_as(z)
        if hasattr(self,'C'):
            p=support_vectors(v,w,ctx,self.args,self._chunk)
            H=self.C(H,z,v,p,null,ctx,self.args,self._chunk)
        if hasattr(self,'D'):
            H=self.D(H,z,null,ctx)
        return z+self.head(H).squeeze(-1)
