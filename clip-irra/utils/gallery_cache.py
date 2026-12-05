"""Content-keyed, atomic feature and context cache for trusted local runs."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import tempfile
import torch


def file_hash(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def digest(meta):
    return hashlib.sha256(json.dumps(meta,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def feature_metadata(args, dataset, split, checkpoint_id, paths, captions, image_pids, query_pids, dim):
    # Path, size, mtime and ordered captions detect standard data changes.
    # Full image-byte hashing would dominate startup on remote datasets.
    files=[]
    for path in paths:
        stat=os.stat(path)
        files.append((str(Path(path).resolve()),stat.st_size,stat.st_mtime_ns))
    from .reproducibility import runtime_metadata
    vocab=Path(__file__).resolve().parents[1]/'data'/'bpe_simple_vocab_16e6.txt.gz'
    return dict(schema=2,dataset=dataset,split=split,checkpoint=checkpoint_id,
                preprocessing=dict(img_size=list(args.img_size),stride=args.stride_size,
                                   transform='eval-resize-clip-normalize-v1',pretrain=args.pretrain_choice,
                                   text_length=args.text_length,vocab=file_hash(vocab) if vocab.exists() else 'missing',
                                   batch_size=args.test_batch_size),
                dimension=dim,runtime=runtime_metadata(torch.device(args.gallery_device)),
                images=digest(files),captions=digest(list(captions)),
                image_pids=digest(list(map(int,image_pids))),query_pids=digest(list(map(int,query_pids))))


def context_metadata(args,feature_key):
    return dict(schema=2,features=feature_key,components=list(args.gallery_components),
                **{k:getattr(args,k) for k in ('gallery_num_clusters','gallery_cluster_size','gallery_kmeans_iters',
                                               'gallery_neighbors','gallery_seed','gallery_chunk_size')})


def cached(directory, kind, metadata, make, logger):
    key=digest(metadata)
    if not directory:
        logger.info('%s cache disabled; computing',kind)
        return make(),key
    path=Path(directory)/f'{kind}-{key}.pt'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        try:
            obj=torch.load(path,map_location='cpu',weights_only=True)
            if obj['key']==key:
                logger.info('Loaded %s cache: %s',kind,path)
                return obj['value'],key
        except (OSError,RuntimeError,ValueError,KeyError,EOFError,pickle.UnpicklingError) as e:
            logger.warning('Ignoring invalid %s cache: %s',kind,e)
    logger.info('Computing %s cache: %s',kind,path)
    value=make()
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    os.close(fd)
    try:
        torch.save({'key':key,'value':value},tmp)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return value,key
