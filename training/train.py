"""Train the optional local R6 screen-space estimator on synthetic projections only."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from drawings import draw, K, EDGE

GRID = EDGE // 4


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stack = nn.Sequential(
            conv(width, width), nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width)
        )

    def forward(self, x):
        return torch.relu(x + self.stack(x))


class Pose(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(conv(5, 20, 2), conv(20, 32, 2), Block(32))
        self.middle = nn.Sequential(conv(32, 48, 2), Block(48))
        self.deep = nn.Sequential(conv(48, 80, 2), Block(80), Block(80), Block(80))
        self.lens = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(80, 4))
        self.merge = nn.Sequential(conv(128, 48), Block(48))
        self.points = nn.Sequential(conv(80, 40), Block(40), nn.Conv2d(40, K * 2, 1))

    def forward(self, x):
        a = self.low(x)
        b = self.middle(a)
        c = self.deep(b)
        d = self.merge(torch.cat((b, F.interpolate(c, scale_factor=2)), 1))
        return self.points(torch.cat((a, F.interpolate(d, scale_factor=2)), 1)), self.lens(c)


def batch(rng, n, device, varied=False):
    image, points, view, clue, yes = [torch.from_numpy(x).to(device) for x in draw(rng, n, varied)]
    rgb = image.permute(0, 3, 1, 2).float() / 127.5 - 1
    x = torch.cat((rgb, clue[:, :, None, None].expand(-1, -1, EDGE, EDGE)), 1)
    return x, points, view, yes


def export(net, target):
    import copy

    copy_cpu = copy.deepcopy(net).cpu().eval()
    tmp = target.with_suffix(".part.onnx")
    torch.onnx.export(
        copy_cpu,
        torch.zeros(1, 5, EDGE, EDGE),
        tmp,
        dynamo=False,
        opset_version=13,
        input_names=["image"],
        output_names=["drawings", "view"],
    )
    check = cv2.dnn.readNetFromONNX(str(tmp))
    check.setInput(np.zeros((1, 5, EDGE, EDGE), "f"))
    values = check.forward(["drawings", "view"])
    assert tuple(values[0].shape) == (1, K * 2, GRID, GRID)
    tmp.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=22000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--seed", type=int, default=615)
    p.add_argument(
        "--device",
        default="mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--varied",
        action="store_true",
        help="Extra clothing, foreshortening, inversion and crowding",
    )
    p.add_argument(
        "--uniform", action="store_true", help="Fine-tune on synthetic clothed sports figures"
    )
    p.add_argument(
        "--stride", action="store_true", help="Synthetic alternating support and passing poses"
    )
    opt = p.parse_args()
    if opt.stride:
        opt.varied = "stride"
    if opt.uniform:
        opt.varied = "uniform"
    opt.out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(opt.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    train = np.random.default_rng(opt.seed)
    device = opt.device
    net = Pose().to(device)
    if opt.resume:
        net.load_state_dict(torch.load(opt.resume, map_location=device, weights_only=True))
    optim = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.002 if not opt.resume else 0.0006,
        steps_per_epoch=opt.steps,
        epochs=1,
        pct_start=0.06,
        div_factor=10,
        final_div_factor=5,
    )
    yy, xx = torch.meshgrid(
        *(torch.arange(GRID, device=device, dtype=torch.float32) for _ in range(2)), indexing="ij"
    )
    coords = torch.stack([xx + 0.5, yy + 0.5], -1).reshape(1, 1, -1, 2) / GRID
    tic = time.monotonic()
    for step in range(1, opt.steps + 1):
        net.train()
        data, points, view, yes = batch(train, opt.batch, device, opt.varied)
        heat, lens = net(data)
        h, d = heat.flatten(2).chunk(2, 1)
        diff = coords - points[:, :, :2, None].transpose(2, 3)
        # Normalised heat map targets admit multiple plausible pixels.
        target = torch.softmax(-0.5 * (diff**2).sum(3) * (GRID / 0.65) ** 2, dim=2)
        expected = (torch.softmax(h, dim=2).unsqueeze(3) * coords).sum(2)
        pixel = -(target * F.log_softmax(h, dim=2)).sum(2)
        metric = (expected - points[:, :, :2]).abs().mean(2)
        depth = (target * (d - points[:, :, 2:]).abs()).sum(2)
        angle = (lens[:, :3] - view).abs().mean(1)
        if opt.varied:
            visible = (points[:, :, :2] - 0.5).abs().amax(2) < 0.5
            weight = 0.07 + 0.93 * visible
            base = ((pixel + 5 * metric + 1.6 * depth) * weight).sum(1) / weight.sum(1)
        else:
            base = pixel.mean(1) + 4 * metric.mean(1) + 1.55 * depth.mean(1)
        loss = (yes * (base + 1.8 * angle)).mean()
        loss += 0.24 * F.binary_cross_entropy_with_logits(lens[:, 3], yes)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if step in (4, 50) or step % 250 == 0 or step == opt.steps:
            net.eval()
            with torch.no_grad():
                val, obs, look, keep = batch(np.random.default_rng(92574), 192, device)
                h, lens = net(val)
                prediction = h[:, :K].flatten(2).softmax(2).unsqueeze(3)
                px = (prediction * coords).sum(2)
                ok = keep.cpu().numpy().astype(bool)
                dist = (px - obs[:, :, :2]).norm(dim=2).cpu().numpy()[ok]
                med = np.median(dist, axis=0)
                yaw = F.cosine_similarity(look, lens[:, :3], dim=1).cpu().numpy()[ok]
            print(
                f"step {step}  {time.monotonic() - tic:.1f}s  loss {loss.item():.3f}  median torso {med[:3].mean():.4f} wrist {med[[4, 6]].mean():.4f} ankle {med[[8, 10]].mean():.4f} pck@.05 {(dist < 0.05).mean():.3f} view {np.degrees(np.arccos(np.clip(yaw, -1, 1))).mean():.1f}",
                flush=True,
            )
            if step in (4, 250) or step % 1000 == 0 or step == opt.steps:
                torch.save(net.state_dict(), opt.out / "last.pt")
                export(net, opt.out / "estimator.onnx")


if __name__ == "__main__":
    main()
