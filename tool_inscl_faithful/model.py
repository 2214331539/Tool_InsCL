from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import set_seed, tensor_checksum


INPUT_TEMPLATE = (
    "Instruction:\n"
    "Given a user request, select the most appropriate tool API.\n\n"
    "User Query:\n"
    "{query}"
)


def load_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank, alpha, dropout, seed):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear requires nn.Linear")
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout))
        device = base_layer.weight.device
        lora_a = torch.empty(self.rank, base_layer.in_features, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            nn.init.kaiming_uniform_(lora_a, a=5 ** 0.5)
        self.lora_A = nn.Parameter(lora_a.to(device))
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, self.rank, dtype=torch.float32, device=device)
        )

    def forward(self, inputs):
        base = self.base_layer(inputs)
        if inputs.is_cuda:
            with torch.autocast(device_type="cuda", dtype=inputs.dtype):
                update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        else:
            update = F.linear(
                F.linear(self.dropout(inputs).to(self.lora_A.dtype), self.lora_A), self.lora_B
            )
        return base + update.to(base.dtype) * self.scaling


def inject_lora(model, target_modules, rank, alpha, dropout, seed):
    targets = set(target_modules)
    replacements = []
    for module_name, module in model.named_modules():
        for child_name, child in module.named_children():
            if child_name in targets and isinstance(child, nn.Linear):
                replacements.append((module_name, module, child_name, child))
    if not replacements:
        raise RuntimeError(f"No LLaMA linear modules matched LoRA targets {sorted(targets)}")
    for index, (_, parent, child_name, child) in enumerate(replacements):
        setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout, seed + index))
    return [f"{parent_name}.{child_name}".lstrip(".") for parent_name, _, child_name, _ in replacements]


def lora_state_dict(model):
    return {
        key: value.detach()
        for key, value in model.state_dict().items()
        if key.endswith("lora_A") or key.endswith("lora_B")
    }


def load_lora_state_dict(model, state):
    expected = set(lora_state_dict(model))
    supplied = set(state)
    if expected != supplied:
        raise RuntimeError(
            f"LoRA state keys mismatch: missing={sorted(expected - supplied)}, "
            f"unexpected={sorted(supplied - expected)}"
        )
    current = model.state_dict()
    with torch.no_grad():
        for key, value in state.items():
            if current[key].shape != value.shape:
                raise RuntimeError(f"LoRA tensor shape mismatch for {key}")
            current[key].copy_(value.to(device=current[key].device, dtype=current[key].dtype))


class NeutralLlamaToolClassifier(nn.Module):
    def __init__(
        self,
        model_path,
        num_tools,
        seed=42,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        gradient_checkpointing=True,
        device=None,
    ):
        super().__init__()
        self.model_path = str(Path(model_path).resolve())
        self.num_tools = int(num_tools)
        self.seed = int(seed)
        causal_lm = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            device_map={"": str(device)} if device is not None else None,
        )
        base = causal_lm.model
        base.config.use_cache = False
        if gradient_checkpointing:
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()
        for parameter in base.parameters():
            parameter.requires_grad = False
        self.lora_module_names = inject_lora(
            base,
            target_modules=lora_target_modules,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            seed=int(seed) + 10000,
        )
        self.encoder = base
        hidden_size = int(base.config.hidden_size)
        self.classifier = nn.Linear(hidden_size, self.num_tools, bias=True, dtype=torch.float32)
        self._initialize_classifier(seed)
        self.classifier.to(next(self.encoder.parameters()).device)

    def _initialize_classifier(self, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask):
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        hidden = output.last_hidden_state
        last_valid = attention_mask.long().sum(dim=1).sub(1).clamp_min(0)
        batch_index = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_index, last_valid]
        return self.classifier(pooled.float())

    def expand_classifier(self, new_num_tools, seed):
        new_num_tools = int(new_num_tools)
        if new_num_tools <= self.num_tools:
            raise ValueError(f"Classifier expansion requires {new_num_tools} > {self.num_tools}")
        old_num_tools = self.num_tools
        old_weight = self.classifier.weight.detach().clone()
        old_bias = self.classifier.bias.detach().clone()
        old_checksum = tensor_checksum(old_weight)
        device = old_weight.device
        expanded = nn.Linear(old_weight.shape[1], new_num_tools, bias=True, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            nn.init.normal_(expanded.weight, mean=0.0, std=0.02)
            nn.init.zeros_(expanded.bias)
        expanded.to(device)
        with torch.no_grad():
            expanded.weight[:old_num_tools].copy_(old_weight)
            expanded.bias[:old_num_tools].copy_(old_bias)
        if tensor_checksum(expanded.weight[:old_num_tools]) != old_checksum:
            raise RuntimeError("Classifier expansion changed inherited old rows")
        self.classifier = expanded
        self.num_tools = new_num_tools
        return {
            "old_num_tools": old_num_tools,
            "new_num_tools": new_num_tools - old_num_tools,
            "total_num_tools": new_num_tools,
            "old_rows_checksum_before": old_checksum,
            "old_rows_checksum_after_copy": tensor_checksum(expanded.weight[:old_num_tools]),
            "new_rows_checksum": tensor_checksum(expanded.weight[old_num_tools:]),
        }

    def parameter_summary(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        classifier_trainable = all(parameter.requires_grad for parameter in self.classifier.parameters())
        return {
            "total_parameter_count": int(total),
            "trainable_parameter_count": int(trainable),
            "classifier_parameter_count": int(sum(p.numel() for p in self.classifier.parameters())),
            "classifier_all_rows_trainable": bool(classifier_trainable),
            "lora_or_classifier_trainable_names": [
                name for name, parameter in self.named_parameters() if parameter.requires_grad
            ],
        }


def format_queries(queries):
    return [INPUT_TEMPLATE.format(query=query) for query in queries]
