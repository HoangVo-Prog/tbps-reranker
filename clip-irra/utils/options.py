import argparse
from pathlib import Path
import sys

import yaml

from .gallery_options import add_gallery_args, resolve_gallery_args


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="CLIP-IRRA Args", allow_abbrev=False)
    ######################## general settings ########################
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--name", default="baseline", help="experiment name to save")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--log_period", type=int, default=100)
    parser.add_argument("--eval_period", default=1, type=int)
    parser.add_argument("--eval-after-epoch", type=int, default=0)
    parser.add_argument("--val_dataset", default="test") # use val set when evaluate, if test use test set
    parser.add_argument("--continue", "--resume", dest="resume", default=False,
                        action="store_true", help="continue from a full training checkpoint")
    parser.add_argument("--checkpoint", "--resume_ckpt_file", dest="resume_ckpt_file",
                        default="", help="checkpoint to restore")
    parser.add_argument("--config_file", "--config-file", dest="config_file",
                        default="", help="YAML defaults; explicit CLI flags win")

    ######################## model general settings ########################
    parser.add_argument("--pretrain_choice", default='ViT-B/16') # whether use pretrained model
    parser.add_argument("--temperature", type=float, default=0.02, help="initial temperature value, if 0, don't use temperature")
    aug = parser.add_mutually_exclusive_group()
    aug.add_argument("--img_aug", default=False, action="store_true")
    aug.add_argument("--no-img_aug", "--no-img-aug", dest="img_aug", action="store_false")

    ######################## loss settings ########################
    parser.add_argument("--loss_names", default="itc", choices=["itc"])

    ######################## vison trainsformer settings ########################
    parser.add_argument("--img_size", type=int, nargs=2, default=(384, 128))
    parser.add_argument("--stride_size", type=int, default=16)

    ######################## text transformer settings ########################
    parser.add_argument("--text_length", type=int, default=77)

    ######################## solver ########################
    parser.add_argument("--optimizer", type=str, default="Adam", help="[SGD, Adam, Adamw]")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--bias_lr_factor", type=float, default=2.)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=4e-5)
    parser.add_argument("--weight_decay_bias", type=float, default=0.)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.999)
    
    ######################## scheduler ########################
    parser.add_argument("--num_epoch", type=int, default=60)
    parser.add_argument("--lr-total-epochs", type=int, default=None,
                        help="total epoch horizon used by the learning-rate scheduler")
    parser.add_argument("--milestones", type=int, nargs='+', default=(20, 50))
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--warmup_factor", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--warmup_method", type=str, default="linear")
    parser.add_argument("--lrscheduler", type=str, default="cosine")
    parser.add_argument("--target_lr", type=float, default=0)
    parser.add_argument("--power", type=float, default=0.9)

    ######################## dataset ########################
    parser.add_argument("--dataset_name", default="CUHK-PEDES", help="[CUHK-PEDES, ICFG-PEDES, RSTPReid]")
    parser.add_argument("--sampler", default="random", help="choose sampler from [idtentity, random]")
    parser.add_argument("--num_instance", type=int, default=4)
    parser.add_argument("--root_dir", default="./data")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--test_batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--test", dest='training', default=True, action='store_false')

    add_gallery_args(parser)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    # argparse has already parsed and validated explicit CLI values, including
    # flags passed as --key=value. Do not let YAML overwrite them.
    actions = {flag: action.dest for action in parser._actions
               for flag in action.option_strings}
    overrides = {actions[token.split("=", 1)[0]] for token in argv
                 if token.split("=", 1)[0] in actions}
    saved = {}
    if args.config_file:
        with open(args.config_file, encoding="utf-8") as f:
            saved = yaml.load(f, Loader=yaml.FullLoader)
        if not isinstance(saved, dict):
            parser.error("config_file must contain a YAML mapping")
        # These are run-specific, not reusable hyperparameters. Older configs
        # may contain extra keys, e.g. distributed or obsolete IRRA settings.
        excluded = {"resume", "resume_ckpt_file", "config_file", "local_rank", "training"}
        for key, value in saved.items():
            if key in vars(args) and key not in excluded and key not in overrides:
                setattr(args, key, value)
        if "output_dir" not in overrides and "output_dir" in saved:
            # save_train_configs stores logs/DATASET/timestamp_name, not logs/.
            run_dir = Path(saved["output_dir"])
            if run_dir.parent.name == saved.get("dataset_name", args.dataset_name):
                args.output_dir = str(run_dir.parent.parent)
        if args.resume and "name" not in overrides and not args.name.endswith("_resume"):
            args.name += "_resume"
    if args.resume and not args.resume_ckpt_file:
        parser.error("--continue requires --checkpoint")
    if args.resume and not args.training:
        parser.error("--continue cannot be used with --test")
    if args.resume and saved and args.optimizer != saved.get("optimizer", args.optimizer):
        parser.error("cannot change optimizer type while restoring optimizer state")
    if args.loss_names != "itc":
        parser.error("CLIP-IRRA supports only ITC loss")
    if args.num_epoch < 1 or args.eval_period < 1 or args.log_period < 1:
        parser.error("num_epoch, eval_period and log_period must be positive")
    args.img_size = tuple(args.img_size)
    resolve_gallery_args(args, parser)
    args._cli_overrides = sorted(overrides)
    return args
