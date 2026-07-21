from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def pool_last_nonpad(last_hidden_state, attention_mask):
    if last_hidden_state.ndim != 3 or attention_mask.ndim != 2:
        raise RuntimeError("Expected hidden states [B, T, H] and attention mask [B, T]")
    if last_hidden_state.shape[:2] != attention_mask.shape:
        raise RuntimeError("Hidden-state and attention-mask sequence shapes differ")
    mask = attention_mask.to(dtype=torch.bool)
    if (~mask[:, :-1] & mask[:, 1:]).any():
        raise RuntimeError("last-nonpad pooling requires right-padded attention masks")
    lengths = mask.sum(dim=1)
    if (lengths <= 0).any():
        raise RuntimeError("Cannot pool an empty query")
    rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[rows, lengths.to(last_hidden_state.device) - 1]


def initialize_linear(linear, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        weight = torch.empty(linear.weight.shape, dtype=torch.float32)
        nn.init.normal_(weight, mean=0.0, std=0.02)
    with torch.no_grad():
        linear.weight.copy_(weight.to(device=linear.weight.device, dtype=linear.weight.dtype))
        nn.init.zeros_(linear.bias)


def expand_linear_classifier(classifier, new_num_tools, seed):
    """Append rows while returning one fully trainable classifier."""
    old_num_tools = int(classifier.out_features)
    new_num_tools = int(new_num_tools)
    if new_num_tools <= old_num_tools:
        raise ValueError(f"Classifier expansion requires {new_num_tools} > {old_num_tools}")
    expanded = nn.Linear(
        classifier.in_features,
        new_num_tools,
        bias=True,
        dtype=classifier.weight.dtype,
        device=classifier.weight.device,
    )
    initialize_linear(expanded, seed)
    with torch.no_grad():
        expanded.weight[:old_num_tools].copy_(classifier.weight)
        expanded.bias[:old_num_tools].copy_(classifier.bias)
    if not all(parameter.requires_grad for parameter in expanded.parameters()):
        raise RuntimeError("Every unified classifier row must remain trainable")
    return expanded, {
        "old_num_tools": old_num_tools,
        "new_num_tools": new_num_tools - old_num_tools,
        "total_num_tools": new_num_tools,
    }


class ToolInsCLUnifiedClassifierModel(nn.Module):
    """Frozen LLaMA features plus one cumulative all-trainable classifier."""

    def __init__(self, model_path, num_tools, seed=42, device=None):
        super().__init__()
        self.model_path = str(Path(model_path).resolve())
        self.num_tools = int(num_tools)
        if self.num_tools <= 0:
            raise ValueError("num_tools must be positive")
        causal_lm = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            device_map={"": str(device)} if device is not None else None,
        )
        self.encoder = causal_lm.model
        self.encoder.config.use_cache = False
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        self.encoder.eval()
        hidden_size = int(self.encoder.config.hidden_size)
        classifier_device = next(self.encoder.parameters()).device
        self.classifier = nn.Linear(
            hidden_size,
            self.num_tools,
            bias=True,
            dtype=torch.float32,
            device=classifier_device,
        )
        initialize_linear(self.classifier, seed)
        self.assert_model_contract()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def assert_model_contract(self):
        forbidden = ("prompt", "router", "box", "lora", "classifier_old", "classifier_new")
        offenders = [
            name for name, _ in self.named_parameters()
            if any(token in name.lower() for token in forbidden)
        ]
        if offenders:
            raise RuntimeError(f"Unified model contains forbidden parameters: {offenders[:10]}")
        if any(parameter.requires_grad for parameter in self.encoder.parameters()):
            raise RuntimeError("Frozen LLaMA backbone unexpectedly has trainable parameters")
        if not all(parameter.requires_grad for parameter in self.classifier.parameters()):
            raise RuntimeError("Every cumulative classifier row must be trainable")

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            pooled = pool_last_nonpad(output.last_hidden_state, attention_mask)
        return self.classifier(pooled.float())

    def expand_classifier(self, new_num_tools, seed):
        old_weight = self.classifier.weight.detach().clone()
        old_bias = self.classifier.bias.detach().clone()
        self.classifier, expansion = expand_linear_classifier(self.classifier, new_num_tools, seed)
        self.num_tools = int(new_num_tools)
        if not torch.equal(self.classifier.weight[: expansion["old_num_tools"]], old_weight):
            raise RuntimeError("Classifier expansion changed inherited weights")
        if not torch.equal(self.classifier.bias[: expansion["old_num_tools"]], old_bias):
            raise RuntimeError("Classifier expansion changed inherited bias")
        self.assert_model_contract()
        return expansion

    def parameter_summary(self):
        return {
            "total_parameter_count": int(sum(p.numel() for p in self.parameters())),
            "trainable_parameter_count": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
            "trainable_parameter_names": [name for name, p in self.named_parameters() if p.requires_grad],
            "encoder_trainable": False,
            "unified_classifier_all_rows_trainable": True,
            "uses_split_classifier": False,
            "uses_lora": False,
            "uses_prompt_pool": False,
            "uses_router": False,
            "uses_boxes": False,
        }
