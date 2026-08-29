import argparse
from pathlib import Path

from .audit import run_audit
from .benchmark import benchmark_training
from .config import FaithfulConfig
from .debug_pipeline import run_debug_pipeline
from .embeddings import build_instruction_embeddings
from .evaluation import evaluate_method
from .replay import build_replay_assets
from .report import build_comparison, print_method_report
from .run import (
    initialize_run,
    load_method_config,
    prepare_metadata,
    train_method_incremental,
    train_shared_base,
)
from .smoke_test import run_smoke
from .utils import read_json


def base_parser():
    parser = argparse.ArgumentParser(description="Faithful InsCL-Tool baseline")
    parser.add_argument("--inscl_root", default="/home/PTF/ScienceSpace/ToolHCL/InsCL")
    parser.add_argument("--toolhcl_root", default="/home/PTF/ScienceSpace/ToolHCL/ToolHCHL")
    parser.add_argument("--model_path", default="/data/ptf/models_hf/Meta-Llama-3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    parser = base_parser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-metadata")
    emb = sub.add_parser("build-embeddings")
    emb.add_argument("--batch_size", type=int, default=8)
    emb.add_argument("--limit", type=int, default=None)
    emb.add_argument("--force", action="store_true")
    sub.add_parser("build-replay")
    sub.add_parser("smoke")
    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument("--batch_sizes", nargs="+", type=int, default=[2, 4, 8, 16])
    benchmark.add_argument("--steps", type=int, default=3)
    debug_pipeline = sub.add_parser("debug-pipeline")
    debug_pipeline.add_argument("--train_limit", type=int, default=64)
    train_base = sub.add_parser("train-base")
    train_base.add_argument("--train_limit", type=int, default=None)
    train_base.add_argument("--eval_limit", type=int, default=None)
    train_method = sub.add_parser("train-method")
    train_method.add_argument("--method", choices=["no_replay", "random_replay", "inscl"], required=True)
    train_method.add_argument("--train_limit", type=int, default=None)
    train_method.add_argument("--eval_limit", type=int, default=None)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--method", choices=["no_replay", "random_replay", "inscl"], required=True)
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--stages", nargs="+", default=None)
    sub.add_parser("audit")
    sub.add_parser("report")
    args = parser.parse_args()
    config = FaithfulConfig(
        toolhcl_root=args.toolhcl_root,
        inscl_root=args.inscl_root,
        model_path=args.model_path,
        seed=args.seed,
    )

    if args.command == "prepare-metadata":
        print(prepare_metadata(config))
    elif args.command == "build-embeddings":
        print(
            build_instruction_embeddings(
                args.inscl_root,
                args.model_path,
                device=args.device,
                batch_size=args.batch_size,
                max_length=config.embedding_max_length,
                force=args.force,
                limit=args.limit,
            )
        )
    elif args.command == "build-replay":
        print(
            build_replay_assets(
                args.inscl_root,
                replay_ratio=config.replay_ratio,
                seed=config.seed,
                sinkhorn_device=args.device,
                reg=config.sinkhorn_reg,
                max_iter=config.sinkhorn_max_iter,
                tol=config.sinkhorn_tol,
            )
        )
    elif args.command == "smoke":
        method_config = load_method_config(args.inscl_root, "no_replay")
        run_smoke(args.inscl_root, method_config, device=args.device)
    elif args.command == "benchmark":
        method_config = load_method_config(args.inscl_root, "no_replay")
        benchmark_training(
            args.inscl_root,
            method_config,
            device=args.device,
            batch_sizes=args.batch_sizes,
            steps=args.steps,
        )
    elif args.command == "debug-pipeline":
        method_config = load_method_config(args.inscl_root, "inscl")
        run_debug_pipeline(
            args.inscl_root,
            method_config,
            device=args.device,
            train_limit=args.train_limit,
        )
    elif args.command == "train-base":
        train_shared_base(args.inscl_root, args.device, args.train_limit, args.eval_limit)
    elif args.command == "train-method":
        train_method_incremental(args.inscl_root, args.method, args.device, args.train_limit, args.eval_limit)
    elif args.command == "evaluate":
        method_config = load_method_config(args.inscl_root, args.method)
        metrics = evaluate_method(
            args.inscl_root, args.method, method_config, args.device, args.limit, stages=args.stages
        )
        print_method_report(metrics)
    elif args.command == "audit":
        print(run_audit(args.inscl_root))
    elif args.command == "report":
        build_comparison(args.inscl_root)


if __name__ == "__main__":
    main()
