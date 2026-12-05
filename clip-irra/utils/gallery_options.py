"""CLI/YAML options for the optional gallery pipeline."""
import math


def add_gallery_args(p):
    def add(name, default, typ=None, **kwargs):
        p.add_argument('--'+name, default=default, type=typ, **kwargs)
    add('gallery_components','none')
    add('eval_dataset_name','',str)
    add('backbone_checkpoint','',str)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--freeze_backbone',dest='freeze_backbone',action='store_true',default=None)
    group.add_argument('--no_freeze_backbone',dest='freeze_backbone',action='store_false')
    add('gallery_train_mode','full',str,choices=['full','episodic'])
    add('episode_gallery_size',512,int)
    add('episode_query_batch_size',32,int)
    add('gallery_query_batch_size',4,int)
    add('gallery_eval_query_batch_size',4,int)
    add('gallery_lr',3e-4,float)
    add('gallery_weight_decay',1e-4,float)
    add('itc_loss_weight',None,float)
    add('gallery_loss_weight',None,float)
    add('gallery_temperature',0.5,float)
    add('gallery_loss_mode','gallery',str,choices=['gallery','fused','full_fusion','random_fusion'],
        help='gallery is ITSELF-style; full_fusion averages all training weights; random_fusion is legacy evaluation only')
    add('gallery_loss_anchor',0.5,float,help='Deprecated; retained for loading old configurations')
    add('train_gallery_weight',0.5,float)
    add('train_gallery_weights','0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1')
    add('gallery_weights','0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1')
    add('gallery_select_weight',0.5,float,help='Deprecated; best checkpoint uses max R1 across gallery_weights')
    add('score_norm','none',str,choices=['zscore','minmax','l2','none'],
        help='Raw-score fusion/loss by default; other modes preserve legacy normalized scoring')
    add('score_eps',1e-6,float)
    add('gallery_num_clusters',0,int)
    add('gallery_cluster_size',64,int)
    add('gallery_kmeans_iters',20,int)
    add('gallery_neighbors',16,int)
    add('gallery_competitors',3,int,help='External cluster references; plus one same-cluster reference')
    add('gallery_support_temperature',0.2,float)
    add('gallery_hidden_dim',32,int)
    add('gallery_mlp_width',64,int)
    add('gallery_edge_dim',16,int)
    add('gallery_gate_width',32,int)
    add('gallery_chunk_size',256,int)
    add('gallery_seed',1,int)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--deterministic',dest='deterministic',action='store_true',default=True,
                       help='Strict deterministic PyTorch operations (default)')
    group.add_argument('--no_deterministic',dest='deterministic',action='store_false',
                       help='Opt out of strict deterministic training for speed')
    add('gallery_cache_dir','.gallery_cache',str,help='Empty string disables persistent cache')
    add('gallery_grad_clip',1.0,float)
    p.add_argument('--log_gallery_grad',action='store_true',default=False,
                   help='Append gradient diagnostics to each loss log record')
    p.add_argument('--no_log_gallery_grad',dest='log_gallery_grad',action='store_false')
    add('gallery_grad_log_period',100,int,help='Deprecated compatibility option; use --log_period for loss and gradients')
    p.add_argument('--no_gallery_activation_checkpoint',dest='gallery_activation_checkpoint',action='store_false',default=True)
    p.add_argument('--gallery_activation_checkpoint',dest='gallery_activation_checkpoint',action='store_true')
    add('gallery_device','cuda',str,choices=['cuda','cpu'])


def resolve_gallery_args(args, p):
    def csv(x):
        return x.split(',') if isinstance(x,str) else x
    try:
        active=[str(x).strip().upper() for x in csv(args.gallery_components)]
        if active==['NONE'] or not active:
            active=[]
        if len(set(active))!=len(active) or any(x not in 'ABCD' or len(x)!=1 for x in active):
            raise ValueError('gallery_components must be none or a unique subset of A,B,C,D')
        args.gallery_components=sorted(active)
        for key in ('gallery_weights','train_gallery_weights'):
            vals=[float(x) for x in csv(getattr(args,key))]
            if not vals or len(set(vals))!=len(vals) or not all(math.isfinite(x) and 0<=x<=1 for x in vals):
                raise ValueError(f'Invalid {key}: expected unique weights in [0,1]')
            setattr(args,key,vals)
        if args.freeze_backbone is None:
            args.freeze_backbone=bool(active)
        if args.itc_loss_weight is None:
            args.itc_loss_weight=0.0 if args.freeze_backbone else 1.0
        if args.gallery_loss_weight is None:
            args.gallery_loss_weight=1.0 if active else 0.0
        # Keep old CLI/YAML configs loadable; only log_period controls the cadence.
        args.gallery_grad_log_period=args.log_period
        positive=('episode_gallery_size','episode_query_batch_size','gallery_query_batch_size',
                  'gallery_eval_query_batch_size','gallery_temperature','score_eps','gallery_cluster_size',
                  'gallery_kmeans_iters','gallery_neighbors','gallery_hidden_dim','gallery_mlp_width',
                  'gallery_edge_dim','gallery_gate_width','gallery_chunk_size','log_period',
                  'gallery_support_temperature','gallery_lr')
        for key in positive:
            value=getattr(args,key)
            if not math.isfinite(value) or value<=0:
                raise ValueError(f'{key} must be positive')
        for key in ('gallery_num_clusters','gallery_competitors','gallery_weight_decay','gallery_grad_clip','itc_loss_weight','gallery_loss_weight'):
            value=getattr(args,key)
            if not math.isfinite(value) or value<0:
                raise ValueError(f'{key} must be nonnegative')
        for key in ('gallery_loss_anchor','train_gallery_weight','gallery_select_weight'):
            if not 0<=getattr(args,key)<=1:
                raise ValueError(f'{key} must be in [0,1]')
        choices={'gallery_train_mode':{'full','episodic'},'gallery_loss_mode':{'gallery','fused','full_fusion','random_fusion'},
                 'score_norm':{'zscore','minmax','l2','none'},'gallery_device':{'cuda','cpu'}}
        for key,values in choices.items():
            if getattr(args,key) not in values:
                raise ValueError(f'Invalid {key}')
        if not isinstance(args.freeze_backbone,bool):
            raise ValueError('freeze_backbone must be a YAML boolean')
        if args.eval_dataset_name and args.eval_dataset_name not in ('CUHK-PEDES','ICFG-PEDES','RSTPReid'):
            raise ValueError('Unknown eval_dataset_name')
        if args.training:
            if not active:
                if args.freeze_backbone or args.gallery_loss_weight or args.itc_loss_weight<=0 or args.backbone_checkpoint:
                    raise ValueError('Baseline requires unfrozen backbone, positive ITC weight, zero gallery weight and no backbone_checkpoint')
                if args.eval_dataset_name and args.eval_dataset_name!=args.dataset_name:
                    raise ValueError('Baseline cross-domain evaluation is supported via test.py')
            else:
                if args.gallery_loss_weight<=0:
                    raise ValueError('Active gallery modules require positive gallery_loss_weight')
                if args.freeze_backbone and args.itc_loss_weight:
                    raise ValueError('Frozen backbone requires itc_loss_weight=0')
                if args.freeze_backbone and not (args.backbone_checkpoint or args.resume):
                    raise ValueError('Frozen gallery training requires --backbone_checkpoint or --continue')
                if not args.freeze_backbone and args.gallery_train_mode=='full':
                    raise ValueError('Joint training requires episodic mode (no detached full-gallery approximation)')
                if args.gallery_loss_mode=='fused' and args.train_gallery_weight==0:
                    raise ValueError('Fused training requires positive gallery weight')
                if args.gallery_loss_mode=='random_fusion':
                    raise ValueError('Random fusion training was removed; use --gallery_loss_mode gallery (ITSELF-style) or full_fusion (deterministic training sweep)')
                if args.gallery_loss_mode=='full_fusion' and not any(w>0 for w in args.train_gallery_weights):
                    raise ValueError('Full fusion training requires at least one positive gallery weight')
                if not args.resume:
                    horizon=args.lr_total_epochs if args.lr_total_epochs is not None else args.num_epoch
                    if horizon<args.num_epoch or horizon<=args.warmup_epochs:
                        raise ValueError('Gallery scheduler horizon must cover num_epoch and exceed warmup_epochs')
    except (TypeError,ValueError) as e:
        p.error(str(e))
