import argparse

from .config import UnifiedClassifierConfig, run_root
from .diagnose_inheritance import diagnose
from .evaluation import print_report
from .preparation import prepare_assets
from .run import evaluate, initialize_config, train_all
from .utils import read_json


def build_parser():
    parser = argparse.ArgumentParser(description="Tool-InsCL unified all-trainable classifier")
    parser.add_argument("--inscl_root", default="/home/PTF/ScienceSpace/ToolHCL/InsCL")
    parser.add_argument("--toolhcl_root", default="/home/PTF/ScienceSpace/ToolHCL/ToolHCHL")
    parser.add_argument("--model_path", default="/data/ptf/models_hf/Meta-Llama-3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_epochs", type=int, default=1)
    parser.add_argument("--incremental_epochs", type=int, default=1)
    parser.add_argument("--min_epochs", type=int, default=1)
    parser.add_argument("--early_stopping_relative_improvement", type=float, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=1)
    parser.add_argument(
        "--allow_eval_query_overlap",
        action="store_true",
        help="Retain exact query overlap between train and eval for legacy/leaky-data runs.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--micro_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--force", action="store_true")
    train = subparsers.add_parser("train")
    train.add_argument("--train_limit", type=int, default=None)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--limit", type=int, default=None)
    subparsers.add_parser("diagnose-inheritance")
    subparsers.add_parser("report")
    subparsers.add_parser("show-config")
    return parser


def _config(args):
    return UnifiedClassifierConfig(
        toolhcl_root=args.toolhcl_root,
        inscl_root=args.inscl_root,
        model_path=args.model_path,
        seed=args.seed,
        base_epochs=args.base_epochs,
        incremental_epochs=args.incremental_epochs,
        min_epochs=args.min_epochs,
        early_stopping_relative_improvement=args.early_stopping_relative_improvement,
        early_stopping_patience=args.early_stopping_patience,
        exclude_eval_query_overlap=not args.allow_eval_query_overlap,
        learning_rate=args.learning_rate,
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )


def main():
    args = build_parser().parse_args()
    config = _config(args)
    if args.command == "prepare":
        print(prepare_assets(config, device=args.device, force=args.force))
    elif args.command == "train":
        print(train_all(config, device=args.device, train_limit=args.train_limit))
    elif args.command == "evaluate":
        evaluate(config, device=args.device, limit=args.limit)
    elif args.command == "diagnose-inheritance":
        payload = initialize_config(config)
        print(diagnose(payload["checkpoint_dir"], run_root(args.inscl_root) / "diagnostics"))
    elif args.command == "report":
        print_report(read_json(run_root(args.inscl_root) / "metrics.json"))
    elif args.command == "show-config":
        print(initialize_config(config))


if __name__ == "__main__":
    main()
