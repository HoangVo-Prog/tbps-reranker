"""CPU, data-free coverage. Run from clip-irra with unittest discovery."""
import itertools
import json
import logging
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
import torch.nn.functional as F
import yaml
from model.gallery import GalleryScorer, build_context, normalize_scores, fuse_scores, gallery_loss
from model.gallery.context import group_argmax
from processor.gallery_pipeline import (GalleryModel, gallery_optimizer, architecture_signature,
                                        validate_signature, initialize_backbone, training_step,
                                        best_fusion_row, selection_protocol, restore_sweep_best)
from utils.gallery_data import unique_train_records, sample_episode
from utils.gallery_cache import cached, context_metadata, feature_metadata, digest
from utils.gallery_evaluation import evaluate_features, fusion_rows, format_table
from utils.gradient_monitor import GradientMonitor, parameter_groups, statistics
from utils.options import get_args
from utils.resume import restore_training
from solver import build_lr_scheduler

LOGGER=logging.getLogger('gallery-test')


def args_for(components='A,B,C,D', *extra):
    return get_args(['--test','--gallery_components',components,'--gallery_seed','8',
                     '--gallery_cluster_size','4','--gallery_neighbors','4',
                     '--gallery_chunk_size','5','--gallery_device','cpu',*extra])


def features(n=19,d=11,b=3):
    gen=torch.Generator().manual_seed(19)
    return F.normalize(torch.randn(n,d,generator=gen),dim=-1),F.normalize(torch.randn(b,d,generator=gen),dim=-1)


class Visual(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=nn.Linear(7,11); self.proj=nn.Parameter(torch.eye(11))
    def forward(self,x):
        return self.encoder(x) @ self.proj


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.base_model=nn.Module()
        self.base_model.visual=Visual(); self.base_model.text=nn.Linear(7,11)
        self.base_model.text_projection=nn.Parameter(torch.eye(11)); self.embed_dim=11
        self.register_buffer("logit_scale",torch.tensor(50.),persistent=False)
    def encode_image(self,x):
        return self.base_model.visual(x)
    def encode_text(self,x):
        return self.base_model.text(x) @ self.base_model.text_projection


class GalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_subsets_sizes_and_gradients(self):
        for size in [1,2,19]:
            for n in range(5):
                for combo in itertools.combinations('ABCD',n):
                    with self.subTest(size=size,combo=combo):
                        a=args_for(','.join(combo) or 'none')
                        m=GalleryScorer(a); v,q=features(size)
                        s=q@v.T; ctx=build_context(v,a,a.gallery_components)
                        g=m(q,v,s,ctx)
                        self.assertEqual(g.shape,s.shape)
                        self.assertTrue(g.isfinite().all())
                        self.assertEqual(set('ABCD') & set(dict(m.named_children())),set(combo))
                        if not combo:
                            self.assertEqual(sum(x.numel() for x in m.parameters()),0)
                            self.assertIsNone(ctx); self.assertIs(g,s)
                            continue
                        self.assertEqual(ctx.neighbors is not None, bool(set(combo)&{'B','C'}))
                        self.assertEqual(ctx.reciprocal is not None,'B' in combo)
                        self.assertEqual(ctx.alternative is not None,'A' in combo)
                        mask=torch.arange(size)[None].expand(len(q),-1)==0
                        gallery_loss(s,g,mask,a).backward()
                        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in m.parameters()))
                        if size==19:
                            for name in combo:
                                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                                                    for p in getattr(m,name).parameters()),name)

    def test_parameter_counts(self):
        for names,expected in [('A',2817),('A,B',12098),('A,B,C',27491),('A,B,C,D',30756)]:
            self.assertEqual(sum(p.numel() for p in GalleryScorer(args_for(names)).parameters()),expected)

    def test_permutation_and_chunking(self):
        a=args_for(); v,q=features(); s=q@v.T; m=GalleryScorer(a).eval()
        ctx=build_context(v,a,a.gallery_components)
        with torch.no_grad():
            g=m(q,v,s,ctx)
            a.gallery_chunk_size=3
            torch.testing.assert_close(g,m(q,v,s,ctx),atol=2e-6,rtol=2e-6)
            perm=torch.randperm(len(v),generator=torch.Generator().manual_seed(55))
            vp=v[perm]; cp=build_context(vp,a,a.gallery_components)
            gp=m(q,vp,s[:,perm],cp)
            torch.testing.assert_close(g[:,perm],gp,atol=2e-5,rtol=2e-5)

    def test_repeated_embeddings_and_constant_scores(self):
        a=args_for(); v=F.normalize(torch.ones(8,11),dim=-1); q=v[:2]
        s=q@v.T; ctx=build_context(v,a,a.gallery_components)
        m=GalleryScorer(a); g=m(q,v,s,ctx)
        self.assertTrue(g.isfinite().all())
        gallery_loss(s,g,torch.ones_like(s,dtype=torch.bool),a).backward()
        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in m.parameters()))
        self.assertTrue((ctx.neighbors!=torch.arange(len(v))[:,None]).all())
        self.assertTrue((ctx.counts>0).all())
        for mode in ['zscore','minmax','l2','none']:
            x=torch.ones(3,9,requires_grad=True)
            z=normalize_scores(x,mode)
            z.square().sum().backward()
            self.assertTrue(z.isfinite().all() and x.grad.isfinite().all())

    def test_scores_fusion_and_metrics(self):
        a=args_for(); v,q=features(); m=GalleryScorer(a).eval(); ctx=build_context(v,a,a.gallery_components)
        s=q@v.T; g=m(q,v,s,ctx)
        for mode in ['zscore','minmax','l2','none']:
            self.assertIs(fuse_scores(s,g,0,mode),s)
            self.assertIs(fuse_scores(s,g,1,mode),g)
            torch.testing.assert_close(fuse_scores(s,g,.5,mode),.5*normalize_scores(s,mode)+.5*normalize_scores(g,mode))
        rows=list(fusion_rows(s,g,a.gallery_weights,a.score_norm,a.score_eps))
        self.assertEqual(len(rows),12); self.assertIs(rows[1][2],s); self.assertIs(rows[-1][2],g)
        for _,w,fused in rows[1:]:
            torch.testing.assert_close(fused,(1-w)*s+w*g)
        # Different score scales must not be standardized before raw fusion.
        sg=torch.tensor([[.1,.2,.9]]); gg=torch.tensor([[4.,-2.,1.]])
        torch.testing.assert_close(fuse_scores(sg,gg,.3),.7*sg+.3*gg)
        for _,w,fused in list(fusion_rows(sg,gg,a.gallery_weights,'none',a.score_eps))[1:]:
            torch.testing.assert_close(fused,(1-w)*sg+w*gg)
        # Compare vectorized repo metrics to original formulas using identical rankings.
        from utils.metrics import rank
        gids=torch.arange(len(v))%4; qids=torch.arange(len(q))%4
        cmc,ap,inp,indices=rank(s,qids,gids)
        matches=gids[indices].eq(qids[:,None]); cumulative=matches.cumsum(1)
        orig_ap=(torch.stack([cumulative[:,i]/(i+1.) for i in range(len(v))],1)*matches).sum(1)/matches.sum(1)
        orig_inp=torch.cat([cumulative[i][r.nonzero()[-1]]/(r.nonzero()[-1]+1.) for i,r in enumerate(matches)]).mean()*100
        torch.testing.assert_close(ap,orig_ap.mean()*100); torch.testing.assert_close(inp,orig_inp)
        with tempfile.TemporaryDirectory() as td:
            actual=evaluate_features(m,v,q,ctx,qids,gids,a,LOGGER,1,'ICFG-PEDES',td)
            self.assertEqual(actual[0][2],actual[1][2]); self.assertEqual(len(actual),12)
            for _,_,vals in actual:
                self.assertAlmostEqual(vals[-1],sum(vals[:3]))
            self.assertIn('global+gallery(1)-t2i',format_table(actual))
            self.assertIn('rSum',format_table(actual))
            records=[json.loads(l) for l in (Path(td)/'gallery_metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(records),12); self.assertEqual(records[0]['evaluation_dataset'],'ICFG-PEDES')
            self.assertEqual(records[1]['gallery_weight'],0)

    def test_unique_image_and_episode(self):
        rows=[(0,0,'a.jpg','a'),(0,0,'a.jpg','b'),(0,1,'b.jpg','c'),(1,2,'c.jpg','d')]
        rec=unique_train_records(rows)
        self.assertEqual(len(rec.paths),3); self.assertEqual(rec.paired,[0,0,1,2])
        idx,local=sample_episode(torch.tensor(rec.paired),torch.tensor([0,1,3]),3,2)
        self.assertEqual(len(idx.unique()),2); self.assertEqual(idx[local].tolist(),[0,0,2])
        with self.assertRaises(ValueError):
            unique_train_records(rows+[(2,3,'a.jpg','conflict')])

    def test_cache_invalidation(self):
        a=args_for(); calls=[]
        with tempfile.TemporaryDirectory() as td:
            def make():
                calls.append(1); return {'V':torch.ones(2,3)}
            img=Path(td)/'a'; img.write_bytes(b'x')
            meta=feature_metadata(a,'RSTPReid','train','checkpoint1',[img],['caption'],[1],[1],3)
            _,key=cached(td,'features',meta,make,LOGGER)
            _,key2=cached(td,'features',meta,make,LOGGER)
            self.assertEqual(key,key2); self.assertEqual(len(calls),1)
            _,newkey=cached(td,'features',{**meta,'checkpoint':'checkpoint2'},make,LOGGER)
            self.assertNotEqual(key,newkey); self.assertEqual(len(calls),2)
            old=digest(context_metadata(a,key)); a.gallery_neighbors+=1
            self.assertNotEqual(old,digest(context_metadata(a,key)))
            img.write_bytes(b'new bytes')
            newmeta=feature_metadata(a,'RSTPReid','train','checkpoint1',[img],['caption'],[1],[1],3)
            self.assertNotEqual(digest(meta),digest(newmeta))

    def test_isolated_gradients_and_joint_training(self):
        for freeze in [True,False]:
            a=args_for('A,B,C,D','--freeze_backbone' if freeze else '--no_freeze_backbone')
            model=GalleryModel(TinyBackbone(),a); model.train()
            self.assertEqual(model.backbone.training,not freeze)
            before={k:v.detach().clone() for k,v in model.backbone.state_dict().items()}
            opt=gallery_optimizer(a,model)
            v=F.normalize(model.backbone.encode_image(torch.randn(19,7)),dim=-1)
            q=F.normalize(model.backbone.encode_text(torch.randn(3,7)),dim=-1)
            ctx=build_context(v,a,a.gallery_components); s,g=model.score(q,v,ctx)
            raw=gallery_loss(s,g,torch.arange(19)[None]==torch.arange(3)[:,None],a)
            monitor=GradientMonitor(model,LOGGER)
            isolated=monitor.isolated(raw,g)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            expected=torch.autograd.grad(raw,model.scorer.head.weight,retain_graph=True)[0]
            torch.testing.assert_close(isolated[id(model.scorer.head.weight)],expected)
            extra=model.scorer.head.weight.square().sum()
            total=2*raw+extra; total.backward()
            torch.testing.assert_close(model.scorer.head.weight.grad,2*expected+2*model.scorer.head.weight)
            summary=monitor.report(isolated,raw,2,1)
            self.assertIn('score_var=',summary)
            self.assertIn('Gallery[g/w/t=',summary)
            self.assertIn('total_n/z/m=',summary)
            self.assertNotIn('FROZEN',summary)
            self.assertEqual('ImgEnc[' in summary,not freeze)
            for name,params in parameter_groups(model).items():
                if 'encoder' in name or 'projection' in name:
                    if not freeze:
                        self.assertGreater(statistics(params,isolated)['l2'],0,name)
                    else:
                        self.assertTrue(all(p.grad is None for p in params))
            opt.step()
            after=model.backbone.state_dict()
            self.assertEqual(all(torch.equal(before[k],after[k]) for k in before),freeze)

    def test_actual_training_step_frozen_and_joint(self):
        for frozen in [True,False]:
            a=args_for('A,B,C,D','--freeze_backbone' if frozen else '--no_freeze_backbone',
                       '--itc_loss_weight','0' if frozen else '1','--gallery_loss_weight','1')
            model=GalleryModel(TinyBackbone(),a).train()
            before={k:p.detach().clone() for k,p in model.named_parameters()}
            opt=gallery_optimizer(a,model)
            vraw=model.backbone.encode_image(torch.randn(19,7)); qraw=model.backbone.encode_text(torch.randn(3,7))
            v=F.normalize(vraw,dim=-1); q=F.normalize(qraw,dim=-1)
            ctx=build_context(v,a,a.gallery_components); mask=torch.arange(19)[None]==torch.arange(3)[:,None]
            monitor=GradientMonitor(model,LOGGER)
            values=training_step(model,opt,q,v,ctx,mask,a,monitor,1,True,
                                 qraw,vraw,torch.arange(3))
            self.assertEqual(values['itc_loss']=='disabled',frozen)
            self.assertTrue(values['total']>0)
            self.assertIn('A[g/w/t=',values['grad_summary'])
            self.assertTrue(any(not torch.equal(before[k],p) for k,p in model.named_parameters() if k.startswith('scorer.')))
            self.assertEqual(all(torch.equal(before[k],p) for k,p in model.named_parameters() if k.startswith('backbone.')),frozen)

    def test_context_seed_and_rebuild(self):
        a=args_for(); v,_=features()
        c1=build_context(v,a,a.gallery_components); c2=build_context(v,a,a.gallery_components)
        for key in vars(c1):
            torch.testing.assert_close(getattr(c1,key),getattr(c2,key))
        c3=build_context(v[:6],a,a.gallery_components)
        self.assertEqual(len(c3.clusters),6)
        self.assertTrue((c3.neighbors<6).all())

    def test_raw_scorer_residual_and_legacy(self):
        v,q=features(); s=q@v.T
        for mode in ('none','zscore'):
            a=args_for('A','--score_norm',mode)
            m=GalleryScorer(a); ctx=build_context(v,a,a.gallery_components)
            with torch.no_grad():
                m.head.weight.zero_(); m.head.bias.zero_()
                g=m(q,v,s,ctx)
            expected=s if mode=='none' else normalize_scores(s,'zscore')
            torch.testing.assert_close(g,expected)

    def test_loss_modes_and_weight_zero(self):
        for mode in ['gallery','fused','full_fusion']:
            a=args_for('A','--gallery_loss_mode',mode); v,q=features(); s=q@v.T
            m=GalleryScorer(a); g=m(q,v,s,build_context(v,a,a.gallery_components))
            raw=gallery_loss(s,g,torch.arange(len(v))[None]==torch.arange(len(q))[:,None],a)
            (raw*0).backward()
            self.assertTrue(all(p.grad is None or p.grad.count_nonzero()==0 for p in m.parameters()))

    def test_deterministic_training_and_itself_eval(self):
        from model.gallery.scores import multi_positive_ce
        a=args_for('A')
        self.assertEqual(a.gallery_loss_mode, 'gallery')
        self.assertEqual(a.gallery_weights, [i/10 for i in range(11)])
        self.assertEqual(a.train_gallery_weights, a.gallery_weights)
        v,q=features(); s=q@v.T; m=GalleryScorer(a)
        ctx=build_context(v,a,a.gallery_components)
        g=m(q,v,s,ctx); mask=torch.arange(len(v))[None]==torch.arange(len(q))[:,None]
        self.assertEqual(a.score_norm, 'none')
        z,gn=s,g
        ce=lambda x: multi_positive_ce(x,mask,a.gallery_temperature)
        torch.testing.assert_close(gallery_loss(s,g,mask,a),ce(gn))
        a.gallery_loss_mode='full_fusion'
        expected=torch.stack([ce((1-w)*z+w*gn) for w in a.train_gallery_weights]).mean()
        raw=gallery_loss(s,g,mask,a)
        torch.testing.assert_close(raw,expected)
        torch.testing.assert_close(raw,gallery_loss(s,g,mask,a))
        torch.testing.assert_close(torch.autograd.grad(raw,g,retain_graph=True)[0],
                                   torch.autograd.grad(expected,g,retain_graph=True)[0])
        with self.assertRaises(SystemExit):
            get_args(['--gallery_components','A','--backbone_checkpoint','base.pth',
                      '--gallery_loss_mode','random_fusion'])
        # One model forward per query batch, never per fusion weight.
        calls=[]
        hook=m.register_forward_hook(lambda *args: calls.append(1))
        a.gallery_eval_query_batch_size=2
        gids=torch.arange(len(v))%3; qids=torch.arange(len(q))%3
        rows=evaluate_features(m,v,q,ctx,qids,gids,a,LOGGER,1,'RSTPReid',None)
        hook.remove()
        self.assertEqual(len(calls),2)
        self.assertEqual([r[0] for r in rows],['global-t2i']+
                         [f'global+gallery({w:g})-t2i' for w in a.gallery_weights])
        self.assertEqual(rows[0][2],rows[1][2])

    def test_best_checkpoint_across_fusion_sweep(self):
        def row(w,r1):
            return ('global' if w is None else f'fusion-{w}',w,[r1,0,0,0,0,0])
        a=args_for('A','--gallery_weights','0,0.2,0.9,1')
        self.assertEqual(a.gallery_weights,[0,.2,.9,1])
        # w=.5 need not be present; the standalone baseline duplicate is ignored.
        epochs=[[row(None,54),row(0,54),row(.2,56),row(.9,58),row(1,57)],
                [row(0,54),row(.2,59),row(.9,58),row(1,59)],
                [row(0,54),row(.2,58),row(.9,59),row(1,57)]]
        best=-float('inf'); selected=None
        for epoch,rows in enumerate(epochs,1):
            w,metrics=best_fusion_row(rows)
            if metrics[0]>best:
                best=metrics[0]; selected=(epoch,w)
        self.assertEqual((best,selected),(59,(2,.2)))
        self.assertEqual(best_fusion_row([row(0,60),row(1,59)])[0],0)
        with self.assertRaises(ValueError):
            best_fusion_row([row(None,54)])
        with self.assertRaises(ValueError):
            best_fusion_row([row(.2,float('nan'))])

    def test_restore_best_fusion_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); old=td/'old'; old.mkdir()
            a=args_for('A'); a.resume_ckpt_file=str(old/'last.pth'); a.output_dir=str(td/'new')
            best=dict(epoch=2,best_epoch=2,best_r1=56.,best_gallery_weight=.9,
                      gallery_selection=selection_protocol(a),model={'weight':torch.tensor([2.])})
            last=dict(best,epoch=5,model={'weight':torch.tensor([5.])})
            torch.save(best,old/'best.pth'); torch.save(last,old/'last.pth')
            self.assertEqual(restore_sweep_best(last,a,LOGGER),(56.,2,.9))
            saved=torch.load(td/'new'/'best.pth',weights_only=False)
            torch.testing.assert_close(saved['model']['weight'],best['model']['weight'])
            a.resume_ckpt_file=str(old/'best.pth'); a.output_dir=str(td/'from_best')
            self.assertEqual(restore_sweep_best(best,a,LOGGER),(56.,2,.9))
            self.assertTrue((td/'from_best'/'best.pth').is_file())
            a.resume_ckpt_file=str(old/'last.pth'); a.output_dir=str(td/'reset')
            legacy=dict(last); legacy.pop('gallery_selection')
            self.assertEqual(restore_sweep_best(legacy,a,LOGGER),(-float('inf'),None,None))
            a.val_dataset='val' if a.val_dataset=='test' else 'test'
            self.assertEqual(restore_sweep_best(last,a,LOGGER),(-float('inf'),None,None))
            a.val_dataset=last['gallery_selection']['split']; (old/'best.pth').unlink()
            self.assertEqual(restore_sweep_best(last,a,LOGGER),(-float('inf'),None,None))
            self.assertFalse((td/'reset'/'best.pth').exists())

    def test_checkpoint_and_config_precedence(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); cfg=td/'config.yaml'; checkpoint=td/'last.pth'; base=td/'base.pth'
            torch.save({'model':TinyBackbone().state_dict()},base)
            a=get_args(['--gallery_components','A,B','--backbone_checkpoint',str(base),'--num_epoch','10',
                        '--gallery_device','cpu','--gallery_lr','0.001','--warmup_epochs','1'])
            model=GalleryModel(TinyBackbone(),a)
            initialize_backbone(model.backbone,base,LOGGER)
            optimizer=gallery_optimizer(a,model); scheduler=build_lr_scheduler(a,optimizer)
            v,q=features(); s,g=model.score(q,v,build_context(v,a,a.gallery_components))
            gallery_loss(s,g,torch.arange(len(v))[None]==torch.arange(len(q))[:,None],a).backward()
            optimizer.step(); scheduler.step()
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                            epoch=1,gallery_architecture=architecture_signature(a),freeze_backbone=True,
                            source_dataset=a.dataset_name),checkpoint)
            cfg.write_text(yaml.dump({k:v for k,v in vars(a).items() if not k.startswith('_')}))
            b=get_args(['--continue','--checkpoint',str(checkpoint),'--config_file',str(cfg),
                        '--gallery_lr','0.002','--gallery_weight_decay','0.0003','--num_epoch','15'])
            self.assertEqual(b.gallery_components,['A','B']); self.assertEqual(b.gallery_lr,.002)
            new=GalleryModel(TinyBackbone(),b); new_opt=gallery_optimizer(b,new); new_sched=build_lr_scheduler(b,new_opt)
            state=torch.load(checkpoint,weights_only=False)
            validate_signature(state,b,True)
            self.assertEqual(restore_training(b,new,new_opt,new_sched,set(b._cli_overrides),LOGGER),2)
            self.assertEqual(new_sched.total_epochs,15); self.assertEqual(new_sched.base_lrs[-1],.002)
            self.assertEqual(new_opt.param_groups[-1]['weight_decay'],.0003)
            for k,v in model.state_dict().items():
                torch.testing.assert_close(v,new.state_dict()[k])
            for p,r in zip(model.scorer.parameters(),new.scorer.parameters()):
                if p in optimizer.state:
                    torch.testing.assert_close(optimizer.state[p]['exp_avg'],new_opt.state[r]['exp_avg'])
            b.gallery_components=['C']
            with self.assertRaises(ValueError):
                validate_signature(state,b,True)
            with self.assertRaises(ValueError):
                initialize_backbone(new.backbone,checkpoint,LOGGER)


if __name__=='__main__':
    unittest.main()
