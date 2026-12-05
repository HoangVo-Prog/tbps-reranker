from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class GalleryContext:
    clusters: torch.Tensor
    centroids: torch.Tensor
    counts: torch.Tensor
    alternative: torch.Tensor
    neighbors: torch.Tensor = None
    reciprocal: torch.Tensor = None
    affinities: torch.Tensor = None

    def to(self, device):
        return GalleryContext(**{k: v.to(device) if v is not None else None
                                 for k, v in vars(self).items()})


def group_sum(x, groups, count):
    # x [B,N] or [B,N,H]; reduce along N.
    index = groups.view(1, -1, *([1] * (x.ndim - 2))).expand_as(x)
    shape = list(x.shape)
    shape[1] = count
    return x.new_zeros(shape).scatter_add(1, index, x)


def group_max(x, groups, count):
    return x.new_full((x.shape[0], count), -torch.inf).scatter_reduce(
        1, groups[None].expand_as(x), x, reduce='amax', include_self=True)


def group_argmax(x, groups, count):
    """Return best score and index per group, with N as missing sentinel."""
    b, n = x.shape
    maxima = group_max(x, groups, count)
    ids = torch.arange(n, device=x.device).expand(b, n)
    eligible = torch.isfinite(x) & (x == maxima[:, groups])
    idx = torch.where(eligible, ids, n)
    best = torch.full((b, count), n, device=x.device, dtype=torch.long)
    best.scatter_reduce_(1, groups[None].expand(b, n), idx,
                         reduce='amin', include_self=True)
    return maxima, best


@torch.no_grad()
def spherical_kmeans(v, count, iterations, chunk, seed, need_margin=True):
    n, d = v.shape
    count = min(n, max(1, count))
    rng = torch.Generator(device='cpu').manual_seed(seed)
    # Canonicalize seed order by a random projection; exact ties remain ties.
    direction = torch.randn(d, generator=rng).to(v.device)
    order = (v @ direction).argsort(stable=True)
    picks = torch.randperm(n, generator=rng)[:count].to(v.device)
    centers = v[order[picks]].clone()

    def assign(m):
        return torch.cat([(x @ m.T).argmax(1) for x in v.split(chunk)])

    for _ in range(iterations):
        labels = assign(centers)
        sums = v.new_zeros(count, d).index_add_(0, labels, v)
        sizes = torch.bincount(labels, minlength=count)
        updated = F.normalize(sums, dim=-1)
        centers = torch.where((sizes > 0)[:, None], updated, centers)
    labels = assign(centers)
    used, labels = labels.unique(sorted=True, return_inverse=True)
    centers = F.normalize(v.new_zeros(len(used), d).index_add_(0, labels, v), dim=-1)
    if not need_margin:
        alternative = None
    elif len(used) == 1:
        alternative = labels.clone()
    else:
        alternatives = []
        for start in range(0, n, chunk):
            x = v[start:start+chunk] @ centers.T
            x.scatter_(1, labels[start:start+chunk, None], -torch.inf)
            alternatives.append(x.argmax(1))
        alternative = torch.cat(alternatives)
    return labels, centers, torch.bincount(labels, minlength=len(used)), alternative


@torch.no_grad()
def build_context(gallery_features, args, components):
    """Only embeddings are accepted. No identity labels or query scores.

    Context construction is always deterministic on CUDA, including in opt-out
    training mode. Strict training keeps deterministic algorithms enabled after
    this function returns. Entry points configure cuBLAS before CUDA use.
    """
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if gallery_features.is_cuda:
        torch.use_deterministic_algorithms(True)
    try:
        return _build_context(gallery_features, args, components)
    finally:
        if gallery_features.is_cuda:
            torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)


@torch.no_grad()
def _build_context(gallery_features, args, components):
    if not components:
        return None
    v = F.normalize(gallery_features.detach().float(), dim=-1)
    if v.ndim != 2 or len(v) == 0 or not torch.isfinite(v).all():
        raise ValueError('Gallery must be a nonempty finite [N,D] tensor')
    n = len(v)
    chunk = args.gallery_chunk_size
    count = args.gallery_num_clusters or math.ceil(n / args.gallery_cluster_size)
    groups, centers, sizes, alt = spherical_kmeans(
        v, count, args.gallery_kmeans_iters, chunk, args.gallery_seed, need_margin='A' in components)
    ctx = GalleryContext(groups, centers, sizes, alt)
    if 'B' in components or 'C' in components:
        k = min(args.gallery_neighbors, n - 1)
        ids, values = [], []
        for start in range(0, n, chunk):
            x = v[start:start+chunk] @ v.T
            local = torch.arange(len(x), device=v.device)
            x[local, local + start] = -torch.inf
            # Stable ties prefer the earlier gallery index, including at the K boundary.
            ind = x.argsort(dim=1,descending=True,stable=True)[:,:k]
            val = x.gather(1,ind)
            ids.append(ind)
            values.append(val)
        ctx.neighbors = torch.cat(ids)
        ctx.affinities = torch.cat(values)
        # Reverse-edge membership without materializing [N,K,K] globally.
        if 'B' in components:
            recip = []
            for start in range(0, n, chunk):
                j = ctx.neighbors[start:start+chunk]
                i = torch.arange(start, start+len(j), device=v.device)
                recip.append((ctx.neighbors[j] == i[:, None, None]).any(-1))
            ctx.reciprocal = torch.cat(recip)
    return ctx
