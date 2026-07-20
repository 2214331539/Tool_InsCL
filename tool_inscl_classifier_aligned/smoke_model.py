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
    single = tokenizer(
        ["Find tomorrow's weather"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32,
    )
    single = {key: value.to(args.device) for key, value in single.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
        logits = model(**batch)
        single_logits = model(**single)
        loss = F.cross_entropy(logits.float(), torch.tensor([3, 4], device=args.device))
    loss.backward()
    assert logits.shape == (2, 5)
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert all(parameter.grad is None for parameter in model.classifier_old.parameters())
    assert model.classifier_new.weight.grad is not None
    if logits[:1].argmax(dim=-1).item() != single_logits.argmax(dim=-1).item():
        raise AssertionError("Top-1 prediction changed with batch composition")
    torch.testing.assert_close(logits[:1].float(), single_logits.float(), rtol=5e-2, atol=1e-1)
    model.assert_model_contract()
    print(
        "PASS: batch-invariant last-nonpad LLaMA readout, old classifier frozen, "
        "new classifier trainable, no LoRA/prompt/router/box"
    )


if __name__ == "__main__":
    main()
