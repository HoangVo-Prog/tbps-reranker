"""Restore a full epoch checkpoint, preserving state unless CLI overrides it."""
import torch


SCHEDULE_OPTIONS = {
    "milestones": "milestones", "gamma": "gamma",
    "warmup_factor": "warmup_factor", "warmup_epochs": "warmup_epochs",
    "warmup_method": "warmup_method", "lrscheduler": "mode",
    "target_lr": "target_lr", "power": "power",
}


def restore_training(args, model, optimizer, scheduler, overrides, logger):
    # Only load checkpoints from a trusted training run.
    state = torch.load(args.resume_ckpt_file, map_location="cpu", weights_only=False)
    missing = {"model", "optimizer", "scheduler", "epoch"} - state.keys()
    if missing:
        raise ValueError(f"Full training checkpoint required; missing {sorted(missing)}")
    completed = int(state["epoch"])
    if args.num_epoch <= completed:
        raise ValueError(f"--num_epoch must exceed completed epoch {completed}")

    fresh_groups = [dict(group) for group in optimizer.param_groups]
    fresh_base_lrs = list(scheduler.base_lrs)
    fresh_schedule = scheduler.state_dict()
    saved_schedule = state["scheduler"]
    horizon = int(saved_schedule["total_epochs"])
    if "lr_total_epochs" in overrides:
        horizon = args.lr_total_epochs
    elif args.num_epoch > horizon:
        horizon = args.num_epoch
        logger.warning("Extending LR horizon to %s; schedule will be recalculated", horizon)
    warmup = (args.warmup_epochs if "warmup_epochs" in overrides
              else saved_schedule["warmup_epochs"])
    if horizon < args.num_epoch or horizon <= warmup:
        raise ValueError("LR horizon must cover num_epoch and exceed warmup_epochs")

    weights = state["model"]
    if weights and all(key.startswith("module.") for key in weights):
        weights = {key[len("module."):]: value for key, value in weights.items()}
    target = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    target.load_state_dict(weights, strict=True)
    # Guard against loading Adam buffers into SGD (or vice versa).
    old_groups = state["optimizer"]["param_groups"]
    if len(old_groups) != len(fresh_groups):
        raise ValueError("Optimizer parameter groups do not match checkpoint")
    for old, new in zip(old_groups, fresh_groups):
        if len(old['params']) != len(new['params']) or old.get('gallery_group', False) != new.get('gallery_group', False):
            raise ValueError("Optimizer parameter group membership does not match checkpoint")
        if (("betas" in old) != ("betas" in new) or
                ("betas" in old and old.get("eps") != new.get("eps"))):
            raise ValueError("Optimizer type does not match checkpoint")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(saved_schedule)

    # Optimizer.load_state_dict restores hyperparameters too. Reapply explicitly
    # requested values while keeping moments and step counters intact.
    for group, fresh in zip(optimizer.param_groups, fresh_groups):
        is_gallery = fresh.get("gallery_group", False)
        decay_options = {"gallery_weight_decay"} if is_gallery else {"weight_decay", "weight_decay_bias"}
        if overrides & decay_options:
            group["weight_decay"] = fresh["weight_decay"]
        if overrides & {"alpha", "beta"} and "betas" in fresh:
            group["betas"] = fresh["betas"]
        if "momentum" in overrides and "momentum" in fresh:
            group["momentum"] = fresh["momentum"]

    changed = horizon != scheduler.total_epochs
    scheduler.total_epochs = horizon
    for cli, attribute in SCHEDULE_OPTIONS.items():
        if cli in overrides:
            setattr(scheduler, attribute, fresh_schedule[attribute])
            changed = True
    for i, fresh in enumerate(fresh_groups):
        lr_options = {"gallery_lr"} if fresh.get("gallery_group", False) else {"lr", "bias_lr_factor"}
        if overrides & lr_options:
            scheduler.base_lrs[i] = fresh_base_lrs[i]
            changed = True
    if changed:
        lrs = scheduler.get_lr()
        for group, base_lr, lr in zip(optimizer.param_groups, scheduler.base_lrs, lrs):
            group["initial_lr"] = base_lr
            group["lr"] = lr
        scheduler._last_lr = list(lrs)
    # Persist the effective horizon in the new run config.
    args.lr_total_epochs = horizon
    logger.info("Continue epochs %s..%s, LR horizon=%s, current LR=%s",
                completed + 1, args.num_epoch, horizon, optimizer.param_groups[0]["lr"])
    return completed + 1
