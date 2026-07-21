import argparse

import torch
import torch.nn.functional as F

from .model import ToolInsCLUnifiedClassifierModel, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/data/ptf/models_hf/Meta-Llama-3-8B")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = ToolInsCLUnifiedClassifierModel(args.model_path, 5, seed=42, device=args.device)
    tokenizer = load_tokenizer(args.model_path)
    batch = tokenizer(
        ["Find tomorrow's weather", "Convert this document to PDF with all formatting preserved"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32,
    )
    single = tokenizer(
        ["Find tomorrow's weather"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32,
    )
    batch = {key: value.to(args.device) for key, value in batch.items()}
    single = {key: value.to(args.device) for key, value in single.items()}
    with torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")
    ):
        logits = model(**batch)
        single_logits = model(**single)
        loss = F.cross_entropy(logits.float(), torch.tensor([1, 4], device=args.device))
    loss.backward()
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert model.classifier.weight.grad is not None
    torch.testing.assert_close(logits[:1].float(), single_logits.float(), rtol=5e-2, atol=1e-1)
    model.assert_model_contract()
    print(
        "PASS: frozen batch-invariant LLaMA features, one fully trainable classifier, "
        "no split head/LoRA/prompt/router/box"
    )


if __name__ == "__main__":
    main()

