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


def initialize_linear(linear, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        weight = torch.empty(linear.weight.shape, dtype=torch.float32)
        nn.init.normal_(weight, mean=0.0, std=0.02)
    with torch.no_grad():
        linear.weight.copy_(weight.to(device=linear.weight.device, dtype=linear.weight.dtype))
        if linear.bias is not None:
            nn.init.zeros_(linear.bias)


def pool_last_nonpad(last_hidden_state, attention_mask):
    """Select each query's final real token under right padding."""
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
    row_ids = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[row_ids, lengths.to(last_hidden_state.device) - 1]


def concat_classifier_tensors(state):
    """Flatten a base or split classifier state in global tool-ID row order."""
    if "weight" in state:
        weight = state["weight"]
        bias = state["bias"]
    elif "weight_new" in state:
        parts_w = []
        parts_b = []
        if "weight_old" in state:
            parts_w.append(state["weight_old"])
            parts_b.append(state["bias_old"])
        parts_w.append(state["weight_new"])
        parts_b.append(state["bias_new"])
        weight = torch.cat(parts_w, dim=0)
        bias = torch.cat(parts_b, dim=0)
    else:
        raise RuntimeError("Classifier state has neither unified nor old/new weights")
    if weight.ndim != 2 or bias.ndim != 1 or weight.shape[0] != bias.shape[0]:
        raise RuntimeError("Invalid classifier tensor shapes")
    return weight, bias


class ToolHCLClassifierAlignedModel(nn.Module):
    """Frozen LLaMA plus ToolHCL-style cumulative old/new linear classifier.

    This intentionally excludes ToolHCL's prompt pool, router, boxes and
    auxiliary geometry/routing losses. Base trains one classifier. At each CL
    stage every previous row is copied into a frozen old head and only the
    newly appended head is optimized.
    """

    def __init__(
        self,
        model_path,
        total_num_tools,
        old_num_tools=0,
        seed=42,
        device=None,
    ):
        super().__init__()
        self.model_path = str(Path(model_path).resolve())
        self.total_num_tools = int(total_num_tools)
        self.old_num_tools = int(old_num_tools)
        self.new_num_tools = self.total_num_tools - self.old_num_tools
        if self.total_num_tools <= 0 or self.old_num_tools < 0 or self.new_num_tools <= 0:
            raise ValueError("Classifier old/new/total tool counts are invalid")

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
        self.classifier_old = None
        if self.old_num_tools:
            self.classifier_old = nn.Linear(
                hidden_size,
                self.old_num_tools,
                bias=True,
                dtype=torch.float32,
                device=classifier_device,
            )
            initialize_linear(self.classifier_old, seed)
            for parameter in self.classifier_old.parameters():
                parameter.requires_grad = False
        self.classifier_new = nn.Linear(
            hidden_size,
            self.new_num_tools,
            bias=True,
            dtype=torch.float32,
            device=classifier_device,
        )
        initialize_linear(self.classifier_new, int(seed) + 1)
        self.assert_model_contract()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        if self.classifier_old is not None:
            self.classifier_old.eval()
        return self

    def assert_model_contract(self):
        forbidden = ("prompt", "router", "box", "lora")
        offenders = [name for name, _ in self.named_parameters() if any(token in name.lower() for token in forbidden)]
        if offenders:
            raise RuntimeError(f"Classifier-aligned model contains forbidden parameters: {offenders[:10]}")
        if any(parameter.requires_grad for parameter in self.encoder.parameters()):
            raise RuntimeError("Frozen ToolHCL-aligned LLaMA backbone has trainable parameters")
        if self.classifier_old is not None and any(
            parameter.requires_grad for parameter in self.classifier_old.parameters()
        ):
            raise RuntimeError("Old classifier must be frozen")
        if not all(parameter.requires_grad for parameter in self.classifier_new.parameters()):
            raise RuntimeError("New classifier must be trainable")

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            pooled = pool_last_nonpad(output.last_hidden_state, attention_mask)
        logits_new = self.classifier_new(pooled.float())
        if self.classifier_old is None:
            return logits_new
        logits_old = self.classifier_old(pooled.float())
        return torch.cat([logits_old, logits_new], dim=-1)

    def load_previous_as_old(self, classifier_state, expected_previous_total):
        if self.classifier_old is None:
            raise RuntimeError("Base model cannot inherit an old classifier")
        weight, bias = concat_classifier_tensors(classifier_state)
        expected_previous_total = int(expected_previous_total)
        if weight.shape[0] != expected_previous_total:
            raise RuntimeError(
                "CL inheritance error: current old_num_tools must equal previous checkpoint "
                f"total_num_tools; previous rows={weight.shape[0]} expected={expected_previous_total}"
            )
        if self.old_num_tools != expected_previous_total:
            raise RuntimeError(
                "CL inheritance error: current old_num_tools must equal previous checkpoint total_num_tools"
            )
        with torch.no_grad():
            self.classifier_old.weight.copy_(
                weight.to(device=self.classifier_old.weight.device, dtype=self.classifier_old.weight.dtype)
            )
            self.classifier_old.bias.copy_(
                bias.to(device=self.classifier_old.bias.device, dtype=self.classifier_old.bias.dtype)
            )

    def classifier_state(self):
        state = {
            "weight_new": self.classifier_new.weight.detach(),
            "bias_new": self.classifier_new.bias.detach(),
        }
        if self.classifier_old is not None:
            state.update(
                {
                    "weight_old": self.classifier_old.weight.detach(),
                    "bias_old": self.classifier_old.bias.detach(),
                }
            )
        return state

    def parameter_summary(self):
        return {
            "total_parameter_count": int(sum(p.numel() for p in self.parameters())),
            "trainable_parameter_count": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
            "trainable_parameter_names": [name for name, p in self.named_parameters() if p.requires_grad],
            "encoder_trainable": False,
            "old_classifier_trainable": False,
            "new_classifier_trainable": True,
            "uses_lora": False,
            "uses_prompt_pool": False,
            "uses_router": False,
            "uses_boxes": False,
        }
