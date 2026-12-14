"""Fine-tune a wider or monochrome web student against the existing checkpoint."""
import argparse
import json
import math
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from geometry import score
from student_net import Student, decode
from train_student import DEVICE, HERE, augment, confusion, ratio
from train_upright import load_data


def widen(baseline, tier):
    width8, width4 = (64, 96) if tier == "695k" else (48, 72)
    model = Student(width32=32, width16=40, width8=width8, width4=width4)
    expanded = model.state_dict()
    for name, old in baseline.state_dict().items():
        new = expanded[name]
        if old.shape == new.shape:
            new.copy_(old)
        elif old.ndim == 4:
            # Preserve existing channels, with capacity for new features to learn.
            new[:old.shape[0]].zero_()
            new[:old.shape[0], :old.shape[1]].copy_(old)
        else:
            assert old.ndim == 1 and len(new) > len(old)
            new[:len(old)].copy_(old)
    model.load_state_dict(expanded)
    return model


def single_channel(baseline):
    state = baseline.state_dict()
    state["s32.0.0.weight"] = state["s32.0.0.weight"].sum(dim=1, keepdim=True)
    return Student.from_state_dict(state)


def compare_points(points, truth, labels, modes, settings):
    teacher_distance, palm = ratio(truth)
    errors = np.linalg.norm(points - truth, axis=-1) / palm[:, None]
    tips = errors[:, [4, 8]]
    contact = score(points, settings)
    result = dict(count=len(truth), all_mean=float(errors.mean()),
                  tip_median=float(np.median(tips)), tip_p90=float(np.percentile(tips, 90)),
                  both_tips_pck_20=float((tips <= .20).all(1).mean()),
                  normal=confusion(-contact, labels, -settings["threshold"]),
                  strict=confusion(-contact, labels, -settings["strict_threshold"]))
    close = (labels == 0) & (teacher_distance <= .30)
    result["close_non_contact"] = dict(count=int(close.sum()),
                                       false_pos=int((contact[close] >= settings["threshold"]).sum()))
    result["tip_by_mode"] = {mode:float(np.median(tips[modes == mode])) for mode in sorted(set(modes))}
    return result


@torch.inference_mode()
def assess(model, data, settings, drift=False):
    images, targets, labels, modes = data
    model.eval()
    points = torch.cat([decode(model(batch.float()/255)).cpu() for batch in images.split(64)]).numpy()
    result = compare_points(points, targets.cpu().numpy(), labels, modes, settings)
    if drift:
        # Measure sensitivity to controlled ROI errors on the same image.
        samples = []
        for angle, dx, dy in ((-5, 2, -2), (5, -2, 2)):
            angle = math.radians(angle)
            c, s = math.cos(angle), math.sin(angle)
            frame = torch.tensor([[c, -s, dx/64], [s, c, dy/64]],
                                 device=images.device)
            estimates = []
            for batch in images.split(64):
                warp = frame.expand(len(batch), -1, -1)
                grid = F.affine_grid(warp, batch.shape, align_corners=False)
                shifted = F.grid_sample(batch.float()/255, grid, align_corners=False)
                output = decode(model(shifted))
                mapped = ((output+.5)/64-1) @ frame[:, :2].T + frame[:, 2]
                estimates.append(((mapped+1)*64-.5).cpu())
            xy = torch.cat(estimates).numpy()
            samples.append(np.linalg.norm(xy[:, [4, 8]]-points[:, [4, 8]], axis=-1))
        result["roi_tip_drift_p90_px"] = float(np.percentile(samples, 90))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--tier", choices=("435k", "695k", "gray"), default="435k")
    parser.add_argument("--out")
    args = parser.parse_args()
    gray = args.tier == "gray"
    checkpoint = HERE/("web-upright.pt" if args.tier == "435k" else "student-upgrade/best.pt")
    folders = {"435k":"student-upgrade", "695k":"student-695k", "gray":"student-gray"}
    out = HERE / (args.out or folders[args.tier])
    out.mkdir(exist_ok=True)
    torch.manual_seed(43521)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    base = Student.from_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net = single_channel(base) if gray else widen(base, args.tier)
    base.eval()
    net.eval()
    with torch.inference_mode():
        example = torch.rand(2, 1 if gray else 3, 128, 128)
        original_input = example.repeat(1, 3, 1, 1) if gray else example
        torch.testing.assert_close(net(example), base(original_input), atol=3e-5, rtol=3e-5)
    if gray:
        base = single_channel(base)
    print("Warm start verified; loading original upright crops", flush=True)
    data = load_data(gray_only=gray)
    print({key:len(value[0]) for key, value in data.items()}, flush=True)
    base = base.to(DEVICE, memory_format=torch.channels_last)
    net = net.to(DEVICE, memory_format=torch.channels_last)
    settings = json.loads((HERE/"web/models/pinch.json").read_text("utf8"))
    baseline = assess(base, data["validation"], settings)
    print("Baseline validation", baseline, flush=True)
    axis = torch.arange(32, device=DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0002)
    images, points, *_ = data["train"]
    best = float("inf")
    best_epoch = None
    for epoch in range(1, args.epochs+1):
        start = time.monotonic()
        net.train()
        optimizer.param_groups[0]["lr"] = .000025+.000175*(1+math.cos(math.pi*(epoch-1)/args.epochs))/2
        for ids in torch.randperm(len(images), device=DEVICE).split(64):
            x, y = augment(images[ids].float()/255, points[ids])
            delta = y[..., None]/4-axis
            target = (-(delta[:,:,0,None,:].square()+delta[:,:,1,:,None].square())/2.2).flatten(2).softmax(-1)
            weights = ((y >= 0) & (y < 128)).all(-1).float()
            weights[:, [4, 8]] *= 3
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                heat = net(x.contiguous(memory_format=torch.channels_last))
            ce = -(heat.float().flatten(2).log_softmax(-1)*target).sum(-1)
            loss = (ce*weights).sum()/weights.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        metrics = assess(net, data["validation"], settings)
        objective = metrics["all_mean"] + metrics["tip_median"] + .25*metrics["tip_p90"]
        if objective < best:
            best, best_epoch = objective, epoch
            temp = out/"best.tmp"
            torch.save(net.state_dict(), temp)
            temp.replace(out/"best.pt")
        print(epoch, round(time.monotonic()-start, 1), metrics, flush=True)
    net.load_state_dict(torch.load(out/"best.pt", map_location=DEVICE, weights_only=True))
    result = dict(train=len(images), best_epoch=best_epoch, checkpoints={})
    for key, model in (("baseline", base), ("wide", net)):
        result["checkpoints"][key] = {
            split:assess(model, data[split], settings, drift=True) for split in ("validation", "test")
        }
    (out/"comparison.json").write_text(json.dumps(result, indent=2), "utf8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
