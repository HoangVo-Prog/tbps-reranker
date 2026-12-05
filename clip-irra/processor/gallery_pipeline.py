"""Optional single-process gallery training and cross-domain evaluation.

The original train.py/processor.py baseline path remains independent.
"""
import logging
import math
import shutil
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from model.gallery import GalleryScorer,build_context,gallery_loss
from utils.gallery_cache import file_hash
from utils.gallery_data import (get_records,datasets_from_records,prepare_features,
                                prepare_context,sample_episode)
from utils.gallery_evaluation import evaluate_features
from utils.gradient_monitor import GradientMonitor
from utils.reproducibility import configure_reproducibility, make_generator, runtime_metadata


class GalleryModel(nn.Module):
    def __init__(self,backbone,args):
        super().__init__()
        self.backbone=backbone
        self.scorer=GalleryScorer(args)
        self.frozen=args.freeze_backbone
        if self.frozen:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self,mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def score(self,q,v,ctx):
        s=q @ v.T
        return s,self.scorer(q,v,s,ctx)


def checkpoint_state(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def weights_from_checkpoint(state):
    weights=state.get('model',state)
    if weights and all(k.startswith('module.') for k in weights):
        weights={k[7:]:v for k,v in weights.items()}
    return weights


def initialize_backbone(backbone,path,logger):
    weights=weights_from_checkpoint(checkpoint_state(path))
    if any(k.startswith('scorer.') for k in weights):
        raise ValueError('--backbone_checkpoint expects a baseline CLIP+ITC checkpoint')
    backbone.load_state_dict(weights,strict=True)
    logger.info('Strict backbone initialization: %s (optimizer/scheduler not restored)',path)


def architecture_signature(args):
    keys=('gallery_components','gallery_hidden_dim','gallery_mlp_width','gallery_edge_dim',
          'gallery_gate_width','pretrain_choice','img_size','stride_size','text_length')
    return {k:list(getattr(args,k)) if k in ('gallery_components','img_size') else getattr(args,k) for k in keys}


def validate_signature(state,args,continuation=False):
    if state.get('gallery_architecture')!=architecture_signature(args):
        raise ValueError('Checkpoint gallery architecture differs from requested configuration')
    if continuation and state.get('freeze_backbone')!=args.freeze_backbone:
        raise ValueError('Strict continuation cannot change freeze_backbone / optimizer groups')
    if continuation and state.get('source_dataset')!=args.dataset_name:
        raise ValueError('Strict continuation cannot change source dataset')


def selection_protocol(args):
    """Only comparable source-split fusion sweeps share a historical best."""
    return dict(criterion='max_fusion_r1_v1',dataset=args.dataset_name,
                split=args.val_dataset,weights=sorted(args.gallery_weights),
                score_norm=args.score_norm,score_eps=args.score_eps)


def best_fusion_row(rows):
    # The standalone global row duplicates w=0; use only configured sweep rows.
    candidates=[(w,values) for _,w,values in rows if w is not None]
    if not candidates or any(not math.isfinite(values[0]) for _,values in candidates):
        raise ValueError('Checkpoint selection requires finite fusion R1 rows')
    # Equal R1: prefer the smaller gallery weight; across epochs keep the earlier best.
    return max(candidates,key=lambda item:(item[1][0],-item[0]))


def restore_sweep_best(state,args,logger):
    empty=(-float('inf'),None,None)
    protocol=selection_protocol(args)
    if state.get('gallery_selection')!=protocol:
        logger.warning('Legacy or changed checkpoint selection protocol; resetting historical best R1')
        return empty
    best=state.get('best_r1'); epoch=state.get('best_epoch'); weight=state.get('best_gallery_weight')
    if epoch is None:
        return empty
    if best is None or not math.isfinite(best) or weight not in protocol['weights']:
        raise ValueError('Invalid best fusion metadata in resume checkpoint')
    # A continuation creates a new output directory. Preserve the actual best
    # model, not just its historical metric, even if no later epoch improves.
    resume_path=Path(args.resume_ckpt_file)
    previous=resume_path if state.get('epoch')==epoch else resume_path.with_name('best.pth')
    if not previous.is_file():
        logger.warning('Historical best checkpoint missing: %s; resetting historical best R1',previous)
        return empty
    if previous!=resume_path:
        old=checkpoint_state(previous)
        if (old.get('gallery_selection')!=protocol or old.get('epoch')!=epoch
                or old.get('best_epoch')!=epoch or old.get('best_r1')!=best
                or old.get('best_gallery_weight')!=weight
                or old.get('gallery_architecture')!=state.get('gallery_architecture')
                or old.get('frozen_backbone_id')!=state.get('frozen_backbone_id')):
            logger.warning('Historical best checkpoint metadata mismatch; resetting historical best R1')
            return empty
        del old
    dest=Path(args.output_dir)/'best.pth'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if previous.resolve()!=dest.resolve():
        shutil.copy2(previous,dest)
    logger.info('Restored best source R1 %.4f at epoch %s (gallery weight %g)',best,epoch,weight)
    return best,epoch,weight


def gallery_optimizer(args,model):
    # Keep the original backbone optimizer semantics, including per-bias LR/WD.
    groups=[]
    for name,p in model.backbone.named_parameters():
        if p.requires_grad:
            bias='bias' in name
            groups.append(dict(params=[p],lr=args.lr*(args.bias_lr_factor if bias else 1),
                               weight_decay=args.weight_decay_bias if bias else args.weight_decay,
                               gallery_group=False))
    params=[p for p in model.scorer.parameters() if p.requires_grad]
    if params:
        groups.append(dict(params=params,lr=args.gallery_lr,weight_decay=args.gallery_weight_decay,gallery_group=True))
    if args.optimizer=='SGD':
        return torch.optim.SGD(groups,lr=args.lr,momentum=args.momentum)
    if args.optimizer=='Adam':
        return torch.optim.Adam(groups,lr=args.lr,betas=(args.alpha,args.beta),eps=1e-3)
    if args.optimizer=='AdamW':
        return torch.optim.AdamW(groups,lr=args.lr,betas=(args.alpha,args.beta),eps=1e-8)
    raise ValueError(f'Unsupported optimizer: {args.optimizer}')


def log_architecture(model,args,logger):
    from utils.gradient_monitor import parameter_groups
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    bsize=args.gallery_query_batch_size if args.gallery_train_mode=='full' else args.episode_query_batch_size
    lines=['==================== TRAINING SUMMARY ====================',
           f'Backbone: CLIP {args.pretrain_choice}; Dataset: {args.dataset_name}',
           f'Components: {",".join(args.gallery_components)}; freeze={args.freeze_backbone}; mode={args.gallery_train_mode}',
           f'Loss mode: {args.gallery_loss_mode}; score norm: {args.score_norm}',
           f'{"Module":<22} {"Total params":>15} {"Trainable":>15}  Status',
           '-'*62]
    for name,params in parameter_groups(model).items():
        n=sum(p.numel() for p in params)
        t=sum(p.numel() for p in params if p.requires_grad)
        status='DISABLED' if not n else ('FROZEN' if not t else ('ACTIVE' if t==n else 'PARTIAL'))
        lines.append(f'{name:<22} {n:>15,} {t:>15,}  {status}')
    lines.extend(['-'*62,f'{"Total":<22} {total:>15,} {trainable:>15,}',
                  f'Loss weights: ITC={args.itc_loss_weight:g} Gallery={args.gallery_loss_weight:g}',
                  f'Learning rates: Backbone={args.lr:g} Gallery={args.gallery_lr:g}',
                  f'Selection: max R1 across gallery weights {args.gallery_weights}',
                  f'Query batch: {bsize}; Log period: {args.log_period}; Gradient log: {args.log_gallery_grad} (same as loss log)'])
    if args.log_gallery_grad:
        lines.extend(['Grad fields: g/w/t = raw gallery/weighted gallery/total L2 (pre-clip); mean/max = raw gallery abs.',
                      'n/z/m = non-null/zero/missing parameter tensors; zero is a subset of non-null.',
                      'A zero shared-head bias gradient can be expected with raw softmax CE or shift-invariant normalization.'])
    lines.append('==========================================================')
    logger.info('\n%s','\n'.join(lines))
    logger.info('Resolved configuration: %s',vars(args))


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    if state:
        random.setstate(state['python']); torch.set_rng_state(state['torch'])
        if 'numpy' in state:
            np.random.set_state(state['numpy'])
        if state['cuda'] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda'])


def training_step(model,optimizer,q,v,ctx,positive_mask,args,monitor,step,do_log=False,
                  q_raw=None,v_raw=None,paired_local=None):
    """One actual optimization step; gallery diagnostics never mutate .grad."""
    s,g=model.score(q,v,ctx)
    raw=gallery_loss(s,g,positive_mask,args)
    weighted=raw*args.gallery_loss_weight
    total=weighted
    itc=None
    if args.itc_loss_weight:
        from model.objectives import compute_itc
        if q_raw is None or v_raw is None or paired_local is None:
            raise ValueError('ITC needs current differentiable paired features')
        itc=compute_itc(v_raw[paired_local],q_raw,model.backbone.logit_scale)
        total=total+args.itc_loss_weight*itc
    if not torch.isfinite(total) or not torch.isfinite(raw) or not torch.isfinite(g).all():
        raise FloatingPointError('Nonfinite training loss or gallery score')
    optimizer.zero_grad(set_to_none=True)
    isolated=monitor.isolated(raw,g) if do_log else None
    total.backward()
    grad_summary=monitor.report(isolated,raw,args.gallery_loss_weight,step) if do_log else None
    torch.nn.utils.clip_grad_norm_(model.parameters(),args.gallery_grad_clip if args.gallery_grad_clip>0 else float('inf'),error_if_nonfinite=True)
    optimizer.step()
    return dict(gallery_loss=raw.item(),weighted_gallery_loss=weighted.item(),
                itc_loss=f'{itc.item():.6f}' if itc is not None else 'disabled',
                weighted_itc_loss=f'{(args.itc_loss_weight*itc).item():.6f}' if itc is not None else 'disabled',
                total=total.item(),grad_summary=grad_summary)


def train_gallery(args,overrides):
    from model import build_model
    from solver import build_lr_scheduler
    from utils.resume import restore_training
    from utils.checkpoint import Checkpointer
    from utils.iotools import save_train_configs
    from utils.logger import setup_logger
    if int(os.environ.get('WORLD_SIZE','1'))!=1:
        raise ValueError('Gallery training currently supports one process/GPU only')
    configure_reproducibility(args.gallery_seed,args.deterministic)
    device=torch.device(args.gallery_device)
    args.distributed=False
    # Nanosecond suffix prevents colliding ablation directories.
    args.output_dir=str(Path(args.output_dir)/args.dataset_name/
                        (time.strftime('%Y%m%d_%H%M%S')+'_'+args.name+'_'+str(time.time_ns()%10**9)))
    logger=setup_logger('CLIP-IRRA',save_dir=args.output_dir,if_train=True)
    backbone=build_model(args)
    if args.backbone_checkpoint and not args.resume:
        initialize_backbone(backbone,args.backbone_checkpoint,logger)
    if not args.freeze_backbone or device.type=='cpu':
        # Original CLIP loader converts weights to fp16; joint optimization uses fp32.
        backbone.float()
    model=GalleryModel(backbone,args).to(device)
    optimizer=gallery_optimizer(args,model)
    scheduler=build_lr_scheduler(args,optimizer)
    start=1; best=-float('inf'); best_epoch=None; best_weight=None; step=0
    frozen_id=None
    if args.resume:
        state=checkpoint_state(args.resume_ckpt_file)
        validate_signature(state,args,True)
        start=restore_training(args,model,optimizer,scheduler,overrides,logger)
        best,best_epoch,best_weight=restore_sweep_best(state,args,logger)
        step=state.get('iteration',0)
        frozen_id=state.get('frozen_backbone_id')
        restore_rng(state.get('rng_state'))
        del state
    else:
        logger.info('New gallery parameters initialized from scratch: %d',sum(p.numel() for p in model.scorer.parameters()))
        if args.freeze_backbone:
            frozen_id=file_hash(args.backbone_checkpoint)
    if args.freeze_backbone and frozen_id is None:
        frozen_id=file_hash(args.resume_ckpt_file)
    # A CPU float encoder and a CUDA half encoder must not share cache keys.
    log_architecture(model,args,logger)
    runtime=runtime_metadata(device)
    logger.info('Reproducibility: seed=%s runtime=%s',args.gallery_seed,runtime)
    save_train_configs(args.output_dir,args)
    checkpointer=Checkpointer(model,optimizer,scheduler,args.output_dir,True,logger=logger)
    records=get_records(args,args.dataset_name,'train')
    if not records.paths or not records.captions:
        raise ValueError('Empty source training data')
    ip=torch.tensor(records.image_pids,dtype=torch.long)
    qp=torch.tensor(records.query_pids,dtype=torch.long)
    paired=torch.tensor(records.paired,dtype=torch.long)
    logger.info('Source gallery=%d queries=%d',len(ip),len(qp))
    if args.freeze_backbone:
        v_all,q_all,key=prepare_features(model.backbone,args,records,args.dataset_name,'train',frozen_id,device,logger)
        full_ctx=prepare_context(v_all,args,key,logger) if args.gallery_train_mode=='full' else None
    else:
        image_ds,text_ds=datasets_from_records(args,records)
    # Preserve original split selection (default test) for source checkpoints.
    source_split='val' if args.val_dataset=='val' else 'test'
    eval_specs=[(args.dataset_name,source_split)]
    if args.eval_dataset_name and args.eval_dataset_name!=args.dataset_name:
        eval_specs.append((args.eval_dataset_name,'test'))
    eval_records={spec:get_records(args,*spec) for spec in eval_specs}
    frozen_eval={}
    monitor=GradientMonitor(model,logger)
    for epoch in range(start,args.num_epoch+1):
        model.train(); epoch_start=time.monotonic()
        # Independent streams: cache hits, evaluation and diagnostics cannot change sampling.
        query_rng=make_generator(args.gallery_seed,epoch,'query')
        episode_rng=make_generator(args.gallery_seed,epoch,'episode')
        order=torch.randperm(len(qp),generator=query_rng)
        bsize=args.gallery_query_batch_size if args.gallery_train_mode=='full' else args.episode_query_batch_size
        for query_idx in order.split(bsize):
            if args.gallery_train_mode=='episodic':
                gallery_idx,paired_local=sample_episode(paired,query_idx,len(ip),args.episode_gallery_size,
                                                        generator=episode_rng)
            else:
                gallery_idx=torch.arange(len(ip)); paired_local=paired[query_idx]
            if args.freeze_backbone:
                v=v_all if args.gallery_train_mode=='full' else v_all[gallery_idx.to(device)]
                q=q_all[query_idx.to(device)]
                q_raw=q; v_raw=v
            else:
                # Deterministic evaluation transforms used for both stages of gallery scoring.
                # Encoder remains trainable; no no_grad or detached feature cache here.
                imgs=torch.stack([image_ds[i][1] for i in gallery_idx.tolist()]).to(device)
                tokens=torch.stack([text_ds[i][1] for i in query_idx.tolist()]).to(device)
                v_raw=model.backbone.encode_image(imgs)
                q_raw=model.backbone.encode_text(tokens)
                v=F.normalize(v_raw.float(),dim=-1); q=F.normalize(q_raw.float(),dim=-1)
            ctx=full_ctx if args.freeze_backbone and args.gallery_train_mode=='full' else build_context(v,args,args.gallery_components)
            mask=(qp[query_idx,None]==ip[gallery_idx][None,:]).to(device)
            step+=1
            log_step=step%args.log_period==0 or step==1
            do_log=args.log_gallery_grad and log_step
            values=training_step(model,optimizer,q,v,ctx,mask,args,monitor,step,do_log,
                                 q_raw=q_raw,v_raw=v_raw,paired_local=paired_local.to(device))
            if log_step:
                suffix=' | grad: '+values['grad_summary'] if do_log else ''
                logger.info('Epoch %d step %d | gallery_loss=%.6f weighted_gallery_loss=%.6f itc_loss=%s weighted_itc_loss=%s total=%.6f%s',
                            epoch,step,values['gallery_loss'],values['weighted_gallery_loss'],
                            values['itc_loss'],values['weighted_itc_loss'],values['total'],suffix)
        scheduler.step()
        logger.info('Epoch %d training time %.3fs',epoch,time.monotonic()-epoch_start)
        improved=False
        if epoch>=args.eval_after_epoch and epoch%args.eval_period==0:
            model.eval()
            for spec,rec in eval_records.items():
                if spec not in frozen_eval:
                    v,q,key=prepare_features(model.backbone,args,rec,*spec,frozen_id if args.freeze_backbone else None,device,logger)
                    ctx=prepare_context(v,args,key,logger)
                    if args.freeze_backbone:
                        frozen_eval[spec]=(v,q,ctx)
                else:
                    v,q,ctx=frozen_eval[spec]
                rows=evaluate_features(model.scorer,v,q,ctx,rec.query_pids,rec.image_pids,args,logger,epoch,spec[0],args.output_dir,split=spec[1])
                if spec==eval_specs[0]:
                    weight,metrics=best_fusion_row(rows)
                    r1=metrics[0]
                    logger.info('Epoch %d best source fusion R1 %.4f (gallery weight %g)',epoch,r1,weight)
                    if r1>best:
                        best=r1; best_epoch=epoch; best_weight=weight; improved=True
            model.train()
        extra=dict(epoch=epoch,iteration=step,best_r1=best,best_epoch=best_epoch,
                   gallery_architecture=architecture_signature(args),freeze_backbone=args.freeze_backbone,
                   source_dataset=args.dataset_name,frozen_backbone_id=frozen_id,rng_state=rng_state(),
                   best_gallery_weight=best_weight,gallery_selection=selection_protocol(args))
        if improved:
            checkpointer.save('best',**extra)
        checkpointer.save('last',**extra)
    if best_epoch is not None:
        logger.info('Best source R1 %.4f at epoch %s (gallery weight %g)',best,best_epoch,best_weight)
    else:
        logger.warning('No source evaluation completed; no best checkpoint selected')


def test_entry():
    import sys
    import yaml
    from model import build_model
    from utils.options import get_args
    from utils.logger import setup_logger
    argv=sys.argv[1:]
    args=get_args([*argv,'--test'])
    configure_reproducibility(args.gallery_seed,args.deterministic)
    overrides=set(vars(args).pop('_cli_overrides'))
    if not args.config_file:
        raise ValueError('test.py requires --config_file')
    with open(args.config_file,encoding='utf-8') as f:
        saved=yaml.load(f,Loader=yaml.FullLoader)
    if 'output_dir' not in overrides:
        args.output_dir=saved['output_dir']
    if args.dataset_name!=saved.get('dataset_name',args.dataset_name):
        raise ValueError('Use --eval_dataset_name to change the target dataset; dataset_name identifies the source')
    checkpoint=args.resume_ckpt_file or str(Path(saved['output_dir'])/'best.pth')
    logger=setup_logger('CLIP-IRRA',save_dir=args.output_dir,if_train=False)
    device=torch.device(args.gallery_device)
    backbone=build_model(args)
    state=checkpoint_state(checkpoint)
    if args.gallery_components:
        validate_signature(state,args)
        model=GalleryModel(backbone,args)
        # Match training dtype: joint checkpoints were optimized in FP32.
        if not state.get('freeze_backbone',True) or device.type=='cpu':
            model.backbone.float()
        model.load_state_dict(weights_from_checkpoint(state),strict=True)
        model.to(device).eval()
        scorer=model.scorer; backbone=model.backbone
        checkpoint_id=(state.get('frozen_backbone_id') if state.get('freeze_backbone') else None) or file_hash(checkpoint)
    else:
        if device.type=='cpu':
            backbone.float()
        backbone.load_state_dict(weights_from_checkpoint(state),strict=True)
        backbone.to(device).eval(); scorer=None; checkpoint_id=None
    epoch=state.get('epoch',0)
    if state.get('best_gallery_weight') is not None:
        logger.info('Historical source best: epoch %s, R1 %.4f, gallery weight %g',
                    state['best_epoch'],state['best_r1'],state['best_gallery_weight'])
    del state
    target=args.eval_dataset_name or args.dataset_name
    rec=get_records(args,target,'test')
    v,q,key=prepare_features(backbone,args,rec,target,'test',checkpoint_id,device,logger)
    ctx=prepare_context(v,args,key,logger)
    evaluate_features(scorer,v,q,ctx,rec.query_pids,rec.image_pids,args,logger,epoch,target,args.output_dir)
