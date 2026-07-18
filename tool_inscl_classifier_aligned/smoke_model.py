import argparse

import torch
import torch.nn.functional as F

from .model import ToolHCLClassifierAlignedModel, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/data/ptf/models_hf/Meta-Llama-3-8B")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.model_path)
    model = ToolHCLClassifierAlignedModel(
        args.model_path,
        total_num_tools=5,
        old_num_tools=3,
        seed=42,
        device=args.device,
    )
    batch = tokenizer(
        ["Find tomorrow's weather", "Look up a stock price"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32,
    )
    batch = {key: value.to(args.device) for key, value in batch.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
        logits = model(**batch)
        loss = F.cross_entropy(logits.float(), torch.tensor([3, 4], device=args.device))
    loss.backward()
    assert logits.shape == (2, 5)
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert all(parameter.grad is None for parameter in model.classifier_old.parameters())
    assert model.classifier_new.weight.grad is not None
    model.assert_model_contract()
    print(
        "PASS: full frozen LLaMA forward, old classifier frozen, new classifier trainable, "
        "no LoRA/prompt/router/box"
    )


if __name__ == "__main__":
    main()
