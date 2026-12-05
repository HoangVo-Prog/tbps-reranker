"""Strict reproducibility controls and independent RNG streams."""
import hashlib
import os
import platform
import random
import numpy as np
import torch


def configure_reproducibility(seed, deterministic=True):
    # cuBLAS reads this when its CUDA context/handles are first initialized.
    workspace=':4096:8'
    if torch.cuda.is_initialized() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != workspace:
        if deterministic:
            raise RuntimeError('CUDA initialized before reproducibility setup; start a fresh process with CUBLAS_WORKSPACE_CONFIG=:4096:8')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=workspace
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed % (2**64))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed % (2**64))
    torch.backends.cudnn.deterministic=bool(deterministic)
    torch.backends.cudnn.benchmark=not deterministic
    if deterministic:
        # Keep a single documented float32 policy, including convolutions.
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    # Do not silently fall back to nondeterministic kernels.
    torch.use_deterministic_algorithms(bool(deterministic),warn_only=False)


def make_generator(seed, epoch, stream):
    # Python hash() is process-randomized; SHA-256 is stable across processes.
    value=int.from_bytes(hashlib.sha256(f'{seed}:{epoch}:{stream}'.encode()).digest()[:8],'little')
    return torch.Generator(device='cpu').manual_seed(value)


def seed_worker(worker_id):
    seed=torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def runtime_metadata(device):
    device=torch.device(device)
    info=dict(torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
              device=device.type,deterministic=torch.are_deterministic_algorithms_enabled(),
              warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
              cudnn_deterministic=torch.backends.cudnn.deterministic,
              cudnn_benchmark=torch.backends.cudnn.benchmark,
              matmul_precision=torch.get_float32_matmul_precision(),
              matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
              cudnn_tf32=torch.backends.cudnn.allow_tf32,
              cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
              cpu_threads=torch.get_num_threads(),cpu_interop_threads=torch.get_num_interop_threads())
    if device.type=='cuda':
        info.update(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(device),capability=list(torch.cuda.get_device_capability(device)))
    else:
        info.update(cpu=platform.processor(),machine=platform.machine())
    return info
