"""Train V5 on the V4 recording split and export the best validation model."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from export_torch import export_model
from model import INPUT_SIZE, MOBILENET_V3, MOBILENET_V4, PinchClassifier
from training_metrics import operating_points, summarize


HERE = Path(__file__).resolve().parent
CACHE = HERE / "dataset"
OUTPUT = HERE / "output"


def open_split(split, cache, dataset):
    images = np.load(cache / f"{split}_images.npy", mmap_mode="r")
    targets = np.load(cache / f"{split}_labels.npy")
    capacity = dataset.get("splits", {}).get(split, {}).get("stored_crop_capacity", len(targets))
    if images.shape != (capacity, INPUT_SIZE, INPUT_SIZE) or len(targets) != dataset["samples"][split]:
        raise ValueError(f"Unexpected crop shape for {split}: {images.shape}")
    return images[:len(targets)], targets


def training_batches(images, batch_size, epoch, device):
    # Read small contiguous ranges, then shuffle within a mixture of recordings.
    # This keeps the complete image array on disk and limits random I/O.
    block_size = 1024
    random = np.random.default_rng(129 + epoch)
    starts = random.permutation(np.arange(0, len(images), block_size))
    for group in range(0, len(starts), 8):
        blocks = starts[group:group + 8]
        indices = np.concatenate([np.arange(offset, min(len(images), offset + block_size))
                                  for offset in blocks])
        pixels = np.empty((len(indices), INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
        filled = 0
        for offset in blocks:
            block = images[offset:offset + block_size]
            pixels[filled:filled + len(block)] = block
            filled += len(block)
        chunk = torch.from_numpy(pixels).to(device)
        order = random.permutation(len(indices))
        for batch in np.array_split(order, math.ceil(len(order) / batch_size)):
            yield chunk[torch.from_numpy(batch).to(device), None], indices[batch]


def normalized(images):
    return images.float().mul_(1.0 / 255)


def augment(images):
    n = len(images)
    device = images.device
    angle = torch.empty(n, device=device).uniform_(-0.26, 0.26)
    scale = torch.empty(n, device=device).uniform_(0.90, 1.10)
    mirror = torch.randint(2, (n,), device=device) * 2 - 1
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    shift = torch.empty(2, n, device=device).uniform_(-0.07, 0.07)
    matrix = torch.stack((cosine * mirror, -sine, shift[0],
                          sine * mirror, cosine, shift[1]), dim=1).view(n, 2, 3)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    pixels = F.grid_sample(images, grid, align_corners=False)
    shape = (n, 1, 1, 1)
    gain = torch.empty(shape, device=device).uniform_(0.84, 1.16)
    lift = torch.empty(shape, device=device).uniform_(-0.035, 0.035)
    return pixels.mul_(gain).add_(lift).clamp_(0, 1)


@torch.inference_mode()
def score(model, split, batch_size, device):
    model.eval()
    pixels, targets = split
    scores = []
    for offset in range(0, len(pixels), batch_size):
        batch = torch.from_numpy(pixels[offset:offset + batch_size, None].copy()).to(device)
        scores.append(model(normalized(batch)).float().softmax(dim=1)[:, 1].cpu().numpy())
    return np.concatenate(scores), targets[:, 0], targets[:, 1]


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class Probabilities(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hand):
        return self.model(hand).softmax(dim=1)


def export_onnx(model, images, output):
    import onnxruntime as ort

    model = Probabilities(model.cpu()).eval()
    target = output / "pinch-v5-image.onnx"
    temporary = target.with_suffix(".partial.onnx")
    example = torch.zeros(1, 1, INPUT_SIZE, INPUT_SIZE)
    export_model(model, (example,), temporary, input_names=["hand"],
                 output_names=["image_scores"], opset_version=17,
                 dynamic_axes={"hand": {0: "batch"}, "image_scores": {0: "batch"}})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(temporary.read_bytes(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == ["hand"]
    selected = np.linspace(0, len(images) - 1, 32, dtype=int)
    errors = []
    for batch_indices in selected.reshape(8, 4):
        batch = normalized(torch.from_numpy(images[batch_indices, None].copy()))
        with torch.inference_mode():
            wanted = model(batch).numpy()
        actual = session.run(None, {"hand": batch.numpy()})[0]
        np.testing.assert_allclose(wanted, actual, rtol=2e-4, atol=2e-5)
        errors.append(float(np.max(np.abs(wanted - actual))))
    sample = batch[:1].numpy()
    for _ in range(20):
        session.run(None, {"hand": sample})
    timings = []
    for _ in range(100):
        start = time.perf_counter_ns()
        session.run(None, {"hand": sample})
        timings.append((time.perf_counter_ns() - start) / 1e6)
    temporary.replace(target)
    return {"file": target.name, "bytes": target.stat().st_size, "comparison_samples": 32,
            "max_absolute_score_delta": max(errors), "cpu_single_thread_median_ms": float(np.median(timings))}


def main(args):
    torch.manual_seed(129)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_gpu = device.type == "cuda"
    amp_dtype = torch.bfloat16 if has_gpu and torch.cuda.is_bf16_supported() else torch.float16
    if has_gpu:
        torch.set_float32_matmul_precision("high")
    dataset = json.loads((args.dataset / "summary.json").read_text(encoding="utf-8"))
    training, validation, test = [open_split(split, args.dataset, dataset)
                                 for split in ("train", "validation", "test")]
    output = args.output or (HERE / "output-mobilenetv4" if args.backbone == MOBILENET_V4 else OUTPUT)
    base = args.pretrained
    if base is None and not args.random_init and args.initial_weights is None:
        base = ((HERE / "pretrained" / "mobilenetv4-conv-small-050.safetensors")
                if args.backbone == MOBILENET_V4 else
                Path(torch.hub.get_dir()) / "checkpoints" / "mobilenet_v3_small-047dcff4.pth")
    net = PinchClassifier(None if args.resume else base, backbone=args.backbone).to(
        device, memory_format=torch.channels_last)
    if args.initial_weights is not None and not args.resume:
        initial = torch.load(args.initial_weights, map_location="cpu", weights_only=True)
        if initial["backbone"] != args.backbone:
            raise ValueError("The initial weights use a different backbone")
        net.load_state_dict(initial["state_dict"])
    backbone = [parameter for name, parameter in net.named_parameters() if name.startswith("stage")]
    heads = [parameter for name, parameter in net.named_parameters() if not name.startswith("stage")]
    lr = 0.00016 if args.initial_weights else 0.00035
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": lr},
                                  {"params": heads, "lr": 3 * lr}], weight_decay=0.003, fused=has_gpu)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00003)
    scaler = torch.amp.GradScaler("cuda", enabled=has_gpu and amp_dtype == torch.float16)
    classifications = torch.from_numpy(training[1]).to(device=device, dtype=torch.long)
    targets, modes = classifications.unbind(dim=1)
    strata = 2 * modes + targets
    frequency = torch.bincount(strata, minlength=4).float()
    weighting = (frequency.mean() / frequency.clamp_min(1)).pow(0.25)
    weighting /= (weighting * frequency).sum() / frequency.sum()
    sample_weights = weighting[strata]
    output.mkdir(exist_ok=True)
    best_path = output / "pinch-v5-image.pt"
    last_path = output / "checkpoint-last.pt"
    history = []
    best = -1.0
    best_epoch = 0
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        if args.epochs != state["epochs"]:
            raise ValueError("Use the original epoch budget when resuming")
        if args.backbone != state.get("backbone", MOBILENET_V3):
            raise ValueError("The checkpoint uses a different backbone")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    elif last_path.exists() or best_path.exists():
        raise FileExistsError("A checkpoint already exists; use --resume")
    initial_path = args.initial_weights or base
    initialization = str(initial_path) if initial_path else "random"
    if args.resume:
        initialization = state.get("initialization", initialization)
    print(f"Backbone: {args.backbone}; initialization: {initialization}; "
          f"device: {device} ({amp_dtype if has_gpu else torch.float32}); "
          f"batch size {args.batch_size}; splits {dataset['samples']}", flush=True)
    start = time.monotonic()
    for epoch in range(len(history) + 1, args.epochs + 1):
        net.train()
        epoch_start = time.monotonic()
        loss_sum = torch.zeros((), device=device)
        seen = 0
        for step, (batch, indices) in enumerate(training_batches(training[0], args.batch_size, epoch, device), 1):
            idx = torch.from_numpy(indices).to(device)
            batch = augment(normalized(batch))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=has_gpu):
                logits = net(batch)
                raw = F.cross_entropy(logits, targets[idx], reduction="none", label_smoothing=0.025)
                loss = (raw * sample_weights[idx]).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            seen += len(idx)
            loss_sum += loss.detach() * len(idx)
            if step % 100 == 0:
                if not torch.isfinite(loss_sum).item():
                    raise RuntimeError(f"Training loss diverged at epoch {epoch}, batch {step}")
                rate = seen / (time.monotonic() - epoch_start)
                print(f"Epoch {epoch}/{args.epochs}: {seen:,}/{len(targets):,} samples ({rate:.0f}/s)", flush=True)
        if seen != len(targets):
            raise RuntimeError("The epoch did not cover every training crop")
        scheduler.step()
        validation_scores = score(net, validation, args.batch_size, device)
        thresholds = operating_points(validation_scores)
        summary = summarize(validation_scores, thresholds)
        recall5 = summary["fpr5"]["all"]["recall"]
        recall10 = summary["fpr10"]["all"]["recall"]
        objective = 0.6 * recall5 + 0.4 * recall10
        row = {"epoch": epoch, "training_loss": float(loss_sum.item() / seen),
               "validation": summary, "objective": objective, "seconds": time.monotonic() - epoch_start}
        history.append(row)
        weights = {name: value.detach().cpu() for name, value in net.state_dict().items()}
        if objective > best:
            best, best_epoch = objective, epoch
            save_checkpoint({"state_dict": weights, "thresholds": thresholds, "epoch": epoch,
                             "size": INPUT_SIZE, "architecture": "PinchClassifier", "backbone": args.backbone,
                             "labels": ["未捏合", "捏合"]}, best_path)
        save_checkpoint({"model": weights, "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "history": history, "best": best, "best_epoch": best_epoch,
                         "epochs": args.epochs, "backbone": args.backbone, "initialization": initialization}, last_path)
        write_json(output / "progress.json", {"best_epoch": best_epoch, "history": history})
        print(f"Epoch {epoch}/{args.epochs}: loss {row['training_loss']:.4f}, "
              f"validation recall@5%={recall5:.2%}, @10%={recall10:.2%}, "
              f"{row['seconds']:.0f}s", flush=True)

    selected = torch.load(best_path, map_location="cpu", weights_only=True)
    net.load_state_dict(selected["state_dict"])
    thresholds = selected["thresholds"]
    report = {
        "architecture": "PinchClassifier", "parameters": sum(p.numel() for p in net.parameters()),
        "backbone": args.backbone,
        "inputs": {"hand": [1, 1, INPUT_SIZE, INPUT_SIZE]},
        "dataset": dataset, "best_epoch": selected["epoch"], "epochs": args.epochs,
        "device": torch.cuda.get_device_name(device) if has_gpu else "CPU",
        "backbone_initialization": initialization, "batch_size": args.batch_size,
        "selection_score": "0.6 * validation recall at 5% FPR + 0.4 * validation recall at 10% FPR",
        "seconds": sum(row["seconds"] for row in history), "history": history,
        "v5": {name: summarize(score(net, data, args.batch_size, device), thresholds)
               for name, data in (("validation", validation), ("test", test))},
    }
    write_json(output / "metrics.json", report)
    report["onnx"] = export_onnx(net, test[0], output)
    write_json(output / "metrics.json", report)
    write_json(output / "pinch-v5-image.json",
               {"threshold": thresholds["fpr5"], "thresholds": thresholds, "size": INPUT_SIZE,
                "input": "hand", "output": "image_scores", "backbone": args.backbone,
                "labels": ["未捏合", "捏合"]})
    print(f"Finished. Best epoch {best_epoch}. Test metrics: {json.dumps(report['v5']['test'])}", flush=True)
    print(f"Elapsed this run: {time.monotonic() - start:.1f}s. ONNX: {report['onnx']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dataset", type=Path, default=CACHE)
    parser.add_argument("--backbone", choices=[MOBILENET_V3, MOBILENET_V4], default=MOBILENET_V3)
    parser.add_argument("--output", type=Path)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--pretrained", type=Path)
    init.add_argument("--initial-weights", type=Path)
    init.add_argument("--random-init", action="store_true")
    main(parser.parse_args())
