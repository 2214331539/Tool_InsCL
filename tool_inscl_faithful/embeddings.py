import gc
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import method_root
from .utils import cuda_peak_memory_mb, ensure_dir, iter_jsonl, read_json, utc_timestamp, write_json


def _load_encoder(model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    causal_lm = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        device_map={"": str(device)},
    )
    model = causal_lm.model
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return tokenizer, model


def build_instruction_embeddings(
    inscl_root,
    model_path,
    device="cuda:0",
    batch_size=8,
    max_length=256,
    shard_size=256,
    force=False,
    limit=None,
):
    root = method_root(inscl_root, "inscl")
    output_dir = ensure_dir(root / "embeddings")
    final_path = output_dir / "instruction_embeddings.pt"
    index_path = output_dir / "instruction_index.json"
    instructions = list(iter_jsonl(root / "instructions" / "tool_instructions.jsonl"))
    if limit is not None:
        instructions = instructions[: int(limit)]
    expected_ids = [row["instruction_id"] for row in instructions]
    expected_hashes = [row["instruction_text_hash"] for row in instructions]
    if final_path.exists() and index_path.exists() and not force:
        index = read_json(index_path)
        if index.get("instruction_ids") == expected_ids and index.get("instruction_text_hashes") == expected_hashes:
            print(f"[faithful][embeddings] reuse complete cache: {final_path}")
            return index

    tokenizer, model = _load_encoder(model_path, device)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    shard_dir = ensure_dir(output_dir / "shards")
    shard_paths = []
    token_lengths = []
    truncated_count = 0
    for shard_start in tqdm(range(0, len(instructions), shard_size), desc="instruction embedding shards"):
        shard_rows = instructions[shard_start : shard_start + shard_size]
        shard_idx = shard_start // shard_size
        shard_path = shard_dir / f"shard_{shard_idx:05d}.pt"
        shard_ids = [row["instruction_id"] for row in shard_rows]
        shard_hashes = [row["instruction_text_hash"] for row in shard_rows]
        if shard_path.exists() and not force:
            cached = torch.load(shard_path, map_location="cpu", weights_only=False)
            if cached.get("instruction_ids") == shard_ids and cached.get("instruction_text_hashes") == shard_hashes:
                shard_paths.append(shard_path)
                token_lengths.extend(cached.get("original_token_lengths", []))
                truncated_count += int(cached.get("truncated_count", 0))
                continue

        vectors, shard_lengths = [], []
        texts = [row["instruction_text"] for row in shard_rows]
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                lengths = tokenizer(batch, padding=False, truncation=False, return_length=True)["length"]
                shard_lengths.extend(int(value) for value in lengths)
                inputs = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(device)
                output = model(**inputs, return_dict=True)
                hidden = output.last_hidden_state.float()
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                vectors.append(F.normalize(pooled, p=2, dim=-1).cpu().to(torch.float16))
        shard_truncated = sum(length > max_length for length in shard_lengths)
        payload = {
            "instruction_ids": shard_ids,
            "instruction_text_hashes": shard_hashes,
            "embeddings": torch.cat(vectors, dim=0),
            "original_token_lengths": shard_lengths,
            "truncated_count": shard_truncated,
        }
        torch.save(payload, shard_path)
        shard_paths.append(shard_path)
        token_lengths.extend(shard_lengths)
        truncated_count += shard_truncated

    all_vectors, all_ids, all_hashes = [], [], []
    for path in shard_paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        all_vectors.append(payload["embeddings"])
        all_ids.extend(payload["instruction_ids"])
        all_hashes.extend(payload["instruction_text_hashes"])
    if all_ids != expected_ids or all_hashes != expected_hashes:
        raise RuntimeError("Instruction embedding shard order/hash mismatch")
    embeddings = torch.cat(all_vectors, dim=0)
    torch.save(
        {
            "embeddings": embeddings,
            "instruction_ids": all_ids,
            "instruction_text_hashes": all_hashes,
            "model_path": str(Path(model_path).resolve()),
            "encoder_kind": "full_frozen_transformer_mean_pooling",
            "max_length": int(max_length),
        },
        final_path,
    )
    index = {
        "created_at": utc_timestamp(),
        "instruction_ids": all_ids,
        "instruction_text_hashes": all_hashes,
        "instruction_count": len(all_ids),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "model_path": str(Path(model_path).resolve()),
        "encoder_kind": "full_frozen_transformer_mean_pooling",
        "uses_complete_transformer": True,
        "max_length": int(max_length),
        "max_original_token_length": max(token_lengths) if token_lengths else 0,
        "truncated_count": int(truncated_count),
        "truncated_fraction": truncated_count / max(len(all_ids), 1),
        "cuda_peak_memory_mb": cuda_peak_memory_mb(device),
        "selected_all_instructions": limit is None,
    }
    write_json(index_path, index)
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return index
