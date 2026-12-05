"""Shared data ordering, unique-image galleries, and episodic supervision."""
from dataclasses import dataclass
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from .gallery_cache import cached, feature_metadata, context_metadata


@dataclass
class Records:
    paths: list
    captions: list
    image_pids: list
    query_pids: list
    paired: list = None


def unique_train_records(rows):
    images={}; ids={}; paths=[]; captions=[]; ip=[]; qp=[]; paired=[]
    for pid,image_id,path,caption in rows:
        path=str(Path(path).resolve())
        if image_id in ids and ids[image_id] != path:
            raise ValueError('Image ID maps to multiple paths')
        ids[image_id]=path
        if path not in images:
            images[path]=len(paths); paths.append(path); ip.append(int(pid))
        idx=images[path]
        if ip[idx]!=int(pid):
            raise ValueError('Unique image has inconsistent person identity')
        captions.append(caption); qp.append(int(pid)); paired.append(idx)
    return Records(paths,captions,ip,qp,paired)


def get_records(args, dataset_name, split):
    # Lazy imports keep pure-feature unit tests independent of CLIP/data packages.
    from datasets.build import __factory
    ds=__factory[dataset_name](root=args.root_dir)
    if split=='train':
        return unique_train_records(ds.train)
    data=getattr(ds,split)
    return Records(list(data['img_paths']),list(data['captions']),
                   list(data['image_pids']),list(data['caption_pids']))


def datasets_from_records(args, rec):
    from datasets.bases import ImageDataset, TextDataset
    from datasets.build import build_transforms
    transform=build_transforms(img_size=args.img_size,is_train=False)
    return (ImageDataset(rec.image_pids,rec.paths,transform),
            TextDataset(rec.query_pids,rec.captions,text_length=args.text_length))


@torch.no_grad()
def extract(backbone, args, rec, device):
    from .reproducibility import make_generator, seed_worker
    backbone.eval()
    image_ds,text_ds=datasets_from_records(args,rec)
    def encode(ds,fn,stream):
        loader=DataLoader(ds,batch_size=args.test_batch_size,shuffle=False,
                          num_workers=args.num_workers,pin_memory=device.type=='cuda',
                          generator=make_generator(args.gallery_seed,0,stream),worker_init_fn=seed_worker)
        features=[]
        for _,value in loader:
            features.append(F.normalize(fn(value.to(device)).float(),dim=-1).cpu())
        if not features:
            raise ValueError('Empty image or query dataset')
        return torch.cat(features)
    return {'V':encode(image_ds,backbone.encode_image,'feature-image'),
            'Q':encode(text_ds,backbone.encode_text,'feature-text')}


def prepare_features(backbone,args,rec,dataset,split,checkpoint_id,device,logger):
    t=time.monotonic()
    if checkpoint_id is not None:
        meta=feature_metadata(args,dataset,split,checkpoint_id,rec.paths,rec.captions,
                              rec.image_pids,rec.query_pids,backbone.embed_dim)
        data,key=cached(args.gallery_cache_dir,'features',meta,
                        lambda:extract(backbone,args,rec,device),logger)
    else:
        data,key=extract(backbone,args,rec,device),None
    for k,n in [('V',len(rec.paths)),('Q',len(rec.captions))]:
        if data[k].shape!=(n,backbone.embed_dim) or not torch.isfinite(data[k]).all():
            raise ValueError(f'Invalid cached {k} tensor; remove cache and retry')
    logger.info('%s/%s: gallery=%d queries=%d feature preparation=%.3fs',dataset,split,
                len(rec.paths),len(rec.captions),time.monotonic()-t)
    return data['V'].to(device),data['Q'].to(device),key


def prepare_context(v,args,key,logger):
    from model.gallery.context import build_context, GalleryContext
    if not args.gallery_components:
        return None
    t=time.monotonic()
    def make():
        ctx=build_context(v,args,args.gallery_components)
        return vars(ctx.to('cpu'))
    if key is not None:
        obj,_=cached(args.gallery_cache_dir,'context',context_metadata(args,key),make,logger)
        ctx=GalleryContext(**obj).to(v.device)
    else:
        ctx=build_context(v,args,args.gallery_components)
    logger.info('Gallery context: %d clusters, %d neighbors, %.3fs',len(ctx.counts),
                ctx.neighbors.shape[1] if ctx.neighbors is not None else 0,time.monotonic()-t)
    return ctx


def sample_episode(paired,query_indices,n,episode_size,generator=None):
    """Include each caption's paired image, then sample distractors uniformly."""
    required=paired[query_indices].unique(sorted=True)
    target=min(episode_size,n)
    if required.numel()>target:
        raise ValueError('Episode gallery too small for the paired query images')
    mask=torch.ones(n,dtype=torch.bool)
    mask[required]=False
    candidates=torch.where(mask)[0]
    chosen=candidates[torch.randperm(len(candidates),generator=generator)[:target-len(required)]]
    indices=torch.cat((required,chosen))
    indices=indices[torch.randperm(len(indices),generator=generator)]
    reverse=torch.full((n,),-1,dtype=torch.long)
    reverse[indices]=torch.arange(len(indices))
    return indices,reverse[paired[query_indices]]
