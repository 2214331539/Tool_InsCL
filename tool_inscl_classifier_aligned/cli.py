import argparse

from tool_inscl_faithful.config import FaithfulConfig
from tool_inscl_faithful.embeddings import build_instruction_embeddings
from tool_inscl_faithful.replay import build_replay_assets
from tool_inscl_faithful.run import prepare_metadata
from tool_inscl_faithful.utils import read_json

from .config import ClassifierAlignedConfig, run_root
from .diagnose_inheritance import diagnose
from .evaluation import print_report
from .run import evaluate, initialize_config, train_all


def build_parser():
    parser = argparse.ArgumentParser(description="Tool-InsCL with ToolHCL-aligned classifier")
    parser.add_argument("--inscl_root", default="/home/PTF/ScienceSpace/ToolHCL/InsCL")
    parser.add_argument("--toolhcl_root", default="/home/PTF/ScienceSpace/ToolHCL/ToolHCHL")
    parser.add_argument("--model_path", default="/data/ptf/models_hf/Meta-Llama-3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_epochs", type=int, default=10)
    parser.add_argument("--incremental_epochs", type=int, default=10)
    parser.add_argument("--minimum_epochs", type=int, default=2)
    parser.add_argument("--early_stopping_relative_delta", type=float, default=0.05)
    parser.add_argument("--early_stopping_patience", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--micro_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare-metadata")
    embeddings = subparsers.add_parser("build-embeddings")
    embeddings.add_argument("--batch_size", type=int, default=8)
    embeddings.add_argument("--force", action="store_true")
    replay = subparsers.add_parser("build-replay")
    replay.add_argument("--sinkhorn_device", default=None)
    train = subparsers.add_parser("train")
    train.add_argument("--train_limit", type=int, default=None)
    train_stage_parser = subparsers.add_parser("train-stage")
    train_stage_parser.add_argument("--stage", choices=("base", "task1", "task2", "task3"), required=True)
    train_stage_parser.add_argument("--train_limit", type=int, default=None)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--limit", type=int, default=None)
    subparsers.add_parser("report")
    subparsers.add_parser("diagnose-inheritance")
    subparsers.add_parser("show-config")
    return parser


def _config(args):
    return ClassifierAlignedConfig(
        toolhcl_root=args.toolhcl_root,
        inscl_root=args.inscl_root,
        model_path=args.model_path,
        seed=args.seed,
        base_epochs=args.base_epochs,
        incremental_epochs=args.incremental_epochs,
        minimum_epochs=args.minimum_epochs,
        early_stopping_relative_delta=args.early_stopping_relative_delta,
        early_stopping_patience=args.early_stopping_patience,
        learning_rate=args.learning_rate,
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )


def main():
    args = build_parser().parse_args()
    config = _config(args)
    faithful = FaithfulConfig(
        toolhcl_root=args.toolhcl_root,
        inscl_root=args.inscl_root,
        model_path=args.model_path,
        seed=args.seed,
    )
    if args.command == "prepare-metadata":
        print(prepare_metadata(faithful))
    elif args.command == "build-embeddings":
        print(
            build_instruction_embeddings(
                args.inscl_root,
                args.model_path,
                device=args.device,
                batch_size=args.batch_size,
                max_length=faithful.embedding_max_length,
                force=args.force,
            )
        )
    elif args.command == "build-replay":
        print(
            build_replay_assets(
                args.inscl_root,
                replay_ratio=faithful.replay_ratio,
                seed=args.seed,
                sinkhorn_device=args.sinkhorn_device or args.device,
                reg=faithful.sinkhorn_reg,
                max_iter=faithful.sinkhorn_max_iter,
                tol=faithful.sinkhorn_tol,
            )
        )
    elif args.command == "train":
        print(train_all(config, device=args.device, train_limit=args.train_limit))
    elif args.command == "train-stage":
        from .run import train_one_stage

        print(train_one_stage(config, args.stage, device=args.device, train_limit=args.train_limit))
    elif args.command == "evaluate":
        evaluate(config, device=args.device, limit=args.limit)
    elif args.command == "report":
        metrics_path = run_root(args.inscl_root) / "metrics.json"
        print_report(read_json(metrics_path))
    elif args.command == "diagnose-inheritance":
        payload = initialize_config(config)
        print(diagnose(payload["checkpoint_dir"], run_root(args.inscl_root) / "diagnostics"))
    elif args.command == "show-config":
        print(initialize_config(config))


if __name__ == "__main__":
    main()
