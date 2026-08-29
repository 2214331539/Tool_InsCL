from pathlib import Path

from .config import STAGES, asset_root
from .data import prepare_data
from .embeddings import build_instruction_embeddings
from .instructions import build_instructions
from .replay import build_replay_assets
from .tagging import build_instruction_tags
from .utils import read_json, sha256_file, utc_timestamp, write_json


def _complete(root):
    required = [
        root / "data_manifest.json",
        root / "instructions" / "tool_instructions.jsonl",
        root / "tags" / "normalized_tags.jsonl",
        root / "embeddings" / "instruction_embeddings.pt",
        *(root / "replay" / f"replay_manifest_{stage}.jsonl" for stage in STAGES[1:]),
        root / "replay" / "wasserstein_distances.json",
    ]
    return all(path.exists() for path in required), required


def _asset_manifest(config, root, required, reused):
    return {
        "created_at": utc_timestamp(),
        "asset_root": str(root.resolve()),
        "toolhcl_root": str(Path(config.toolhcl_root).resolve()),
        "model_path": str(Path(config.model_path).resolve()),
        "seed": int(config.seed),
        "replay_ratio": float(config.replay_ratio),
        "exclude_eval_query_overlap": bool(config.exclude_eval_query_overlap),
        "tagger": "deterministic instruction-level rules",
        "embedding_encoder": "full frozen local LLaMA mean pooling",
        "replay": "Wasserstein allocation plus InsInfo-guided sampling",
        "reused_existing_assets": bool(reused),
        "files": {
            str(path.relative_to(root)): {"size": path.stat().st_size, "sha256": sha256_file(path)}
            for path in required
        },
    }


def _validate_manifest(root, manifest):
    for relative, expected in manifest.get("files", {}).items():
        path = root / relative
        if not path.exists():
            raise RuntimeError(f"Asset manifest file is missing: {path}")
        if path.stat().st_size != int(expected["size"]):
            raise RuntimeError(f"Asset size mismatch: {path}")
        if sha256_file(path) != expected["sha256"]:
            raise RuntimeError(f"Asset SHA-256 mismatch: {path}")


def prepare_assets(config, device="cuda:0", force=False):
    root = asset_root(config.inscl_root)
    complete, required = _complete(root)
    manifest_path = root / "asset_manifest.json"
    if complete and not force:
        print(f"[classifier-unified][prepare] reuse complete assets: {root}")
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            _validate_manifest(root, manifest)
            return manifest
        manifest = _asset_manifest(config, root, required, reused=True)
        write_json(manifest_path, manifest)
        return manifest

    prepare_data(
        config.toolhcl_root,
        config.inscl_root,
        exclude_eval_query_overlap=bool(config.exclude_eval_query_overlap),
    )
    build_instructions(config.inscl_root)
    build_instruction_tags(config.inscl_root)
    build_instruction_embeddings(
        config.inscl_root,
        config.model_path,
        device=device,
        batch_size=8,
        max_length=256,
        force=force,
    )
    build_replay_assets(
        config.inscl_root,
        replay_ratio=config.replay_ratio,
        seed=config.seed,
        sinkhorn_device=device,
    )
    complete, required = _complete(root)
    if not complete:
        missing = [str(path) for path in required if not path.exists()]
        raise RuntimeError(f"Asset preparation incomplete: {missing}")
    manifest = _asset_manifest(config, root, required, reused=False)
    write_json(manifest_path, manifest)
    return manifest
