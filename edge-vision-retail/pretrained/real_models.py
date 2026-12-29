"""
The quantization and per-store calibration experiments on real pretrained models and
real photographs, instead of the stand-in digit model.

Models (ImageNet-pretrained, from timm on Hugging Face, pinned to a revision):
  mobilenetv3_large_100  depthwise convolutions with batch norm - the textbook case where
                         one INT8 scale per tensor breaks down, and a typical edge model
  resnet18               a plain convolutional network, as a reference

Images: Imagenette (a 10-class subset of ImageNet validation photos), split into a
calibration set of 50 images per class and a disjoint test set of 100 per class. A model's
prediction is the highest of its logits for those 10 ImageNet classes.

Two experiments, both simulated in float ("fake quantization"), as accuracy is evaluated
before compiling for an accelerator:
  quant   batch norm folded into each convolution, then INT8 weights per tensor vs per
          channel, with INT8 activations calibrated on the calibration set; also 4-bit weights
  stores  each "store" is a fixed camera response (gain, offset, sensor noise, blur) applied
          to the photos. Generic model vs the same model with its batch-norm statistics
          re-estimated on 200 unlabelled calibration images seen through that store's camera,
          each in float and in INT8 (per-channel weights, activation ranges from that store's
          images). Labels are used only to score.

Run:  python pretrained/real_models.py --data <imagenette validation .parquet> --out results/real_models.json
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import pathlib
import time

import torch
from torch import nn

MODELS = {   # timm name -> Hugging Face revision
    "mobilenetv3_large_100.ra_in1k": "96f46a1c52932f27492dff66c72378eb99b443a7",
    "resnet18.a1_in1k": "491b427b45c94c7fb0e78b5474cc919aff584bbf",
}
DATA_REVISION = "7436da8254e74379ed1da50c7baec5f45682772b"   # frgfm/imagenette, 160px validation
IMAGENET_IDS = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]  # Imagenette classes in ImageNet-1k
CLASSES = ["tench", "English springer", "cassette player", "chain saw", "church",
           "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]


# --- data and models ------------------------------------------------------------------------
def load_model(name: str) -> tuple[nn.Module, dict]:
    import timm
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(f"timm/{name}", "model.safetensors", revision=MODELS[name])
    model = timm.create_model(name.split(".")[0], pretrained=True,
                              pretrained_cfg_overlay={"file": path}).eval()
    return model, timm.data.resolve_data_config({}, model=model)


def load_images(parquet: str, cfg: dict, per_class_cal: int = 50, per_class_test: int = 100):
    """Pixels in [0, 1] (camera effects are applied before normalisation), plus labels."""
    import pyarrow.parquet as pq
    import timm
    from PIL import Image
    tf = timm.data.create_transform(**{**cfg, "mean": (0, 0, 0), "std": (1, 1, 1)})
    t = pq.read_table(parquet).to_pydict()
    by_class: dict[int, list[int]] = {}
    for i, y in enumerate(t["label"]):
        by_class.setdefault(y, []).append(i)
    cal, test = [], []
    for y in sorted(by_class):
        idx = by_class[y]                     # file order, deterministic
        cal += idx[:per_class_cal]
        test += idx[per_class_cal:per_class_cal + per_class_test]

    def stack(ids):   # stored as 8-bit to keep memory small; scaled to [0, 1] per batch
        x = torch.stack([(tf(Image.open(io.BytesIO(t["image"][i]["bytes"])).convert("RGB")) * 255).round()
                         .to(torch.uint8) for i in ids])
        return x, torch.tensor([t["label"][i] for i in ids])
    return stack(cal), stack(test)


def normalise(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    return (x - mean) / std


def pixels(x: torch.Tensor) -> torch.Tensor:
    return x.float() / 255 if x.dtype == torch.uint8 else x


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cfg: dict, batch: int = 50,
             camera=None, noise_seed: int = 0) -> float:
    """Top-1 over the 10 classes. `camera` is applied batch by batch, with its own noise per batch."""
    model.eval()
    right = 0
    for i in range(0, len(x), batch):
        xb = pixels(x[i:i + batch])
        if camera is not None:
            xb = camera(xb, noise_seed=noise_seed * 100_000 + i)
        logits = model(normalise(xb, cfg))[:, IMAGENET_IDS]
        right += (logits.argmax(1) == y[i:i + batch]).sum().item()
    return right / len(x)


# --- quantization -----------------------------------------------------------------------------
def fold_bn(model: nn.Module) -> nn.Module:
    """Fold every batch norm that directly follows a convolution into that convolution.

    The batch norm stays in place as an exact identity (scale 1, shift 0, mean 0, var 1-eps),
    so any activation fused into it (timm's BatchNormAct2d) keeps working.
    """
    m = copy.deepcopy(model).eval()
    mods = list(m.named_modules())
    pairs = 0
    for (_, a), (_, b) in zip(mods, mods[1:]):
        if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d) and a.out_channels == b.num_features:
            with torch.no_grad():
                factor = b.weight / torch.sqrt(b.running_var + b.eps)
                bias = a.bias if a.bias is not None else torch.zeros_like(b.running_mean)
                a.weight.mul_(factor.view(-1, 1, 1, 1))
                new_bias = (bias - b.running_mean) * factor + b.bias
                if a.bias is None:
                    a.bias = nn.Parameter(new_bias)
                else:
                    a.bias.copy_(new_bias)
                b.weight.fill_(1.0)
                b.bias.zero_()
                b.running_mean.zero_()
                b.running_var.fill_(1.0 - b.eps)
            pairs += 1
    m.folded_pairs = pairs
    return m


def quantize_weight(w: torch.Tensor, bits: int, per_channel: bool) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        scale = w.abs().flatten(1).max(1).values.clamp(min=1e-12) / qmax
        scale = scale.view(-1, *([1] * (w.dim() - 1)))
    else:
        scale = w.abs().max().clamp(min=1e-12) / qmax
    return (w / scale).round().clamp(-qmax, qmax) * scale


class ActQuant:
    """Asymmetric per-tensor activation quantizer on a layer's input, calibrated by min/max."""

    def __init__(self, bits: int = 8):
        self.levels, self.lo, self.hi, self.calibrating = 2 ** bits - 1, None, None, True

    def __call__(self, module, inputs):
        x = inputs[0]
        if self.calibrating:
            lo, hi = x.min().item(), x.max().item()
            self.lo = lo if self.lo is None else min(self.lo, lo)
            self.hi = hi if self.hi is None else max(self.hi, hi)
            return None
        scale = max(self.hi - self.lo, 1e-12) / self.levels
        zero = round(-self.lo / scale)
        q = (x / scale).round().add(zero).clamp(0, self.levels)
        return ((q - zero) * scale,) + tuple(inputs[1:])


def quantized(folded: nn.Module, w_bits: int, per_channel: bool, cal_x: torch.Tensor, cfg: dict,
              a_bits: int | None = 8) -> nn.Module:
    m = copy.deepcopy(folded).eval()
    layers = [mod for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        for mod in layers:
            mod.weight.copy_(quantize_weight(mod.weight, w_bits, per_channel))
    if a_bits:
        quants = [ActQuant(a_bits) for _ in layers]
        for mod, q in zip(layers, quants):
            mod.register_forward_pre_hook(q)
        accuracy(m, cal_x, torch.zeros(len(cal_x), dtype=torch.long), cfg)   # calibration pass
        for q in quants:
            q.calibrating = False
    return m


def channel_spread(folded: nn.Module) -> dict:
    """How unequal the folded per-channel weight ranges are: the reason per-tensor fails."""
    ratios = []
    for mod in folded.modules():
        if isinstance(mod, nn.Conv2d):
            r = mod.weight.detach().abs().flatten(1).max(1).values
            ratios.append((r.max() / r.clamp(min=1e-12).median()).item())
    ratios.sort()
    return {"conv_layers": len(ratios), "median_max_to_median_channel_range": round(ratios[len(ratios) // 2], 1),
            "worst_layer_max_to_median_channel_range": round(ratios[-1], 1)}


def run_quant(name: str, model, cfg, cal, test) -> dict:
    (cal_x, _), (x, y) = cal, test
    folded = fold_bn(model)
    with torch.no_grad():
        drift = (folded(normalise(pixels(x[:20]), cfg)) - model(normalise(pixels(x[:20]), cfg))).abs().max().item()
    acc = {"fp32": accuracy(model, x, y, cfg)}
    for label, wb, pc, ab in [("w8_per_tensor_a8", 8, False, 8), ("w8_per_channel_a8", 8, True, 8),
                              ("w8_per_tensor_weights_only", 8, False, None),
                              ("w8_per_channel_weights_only", 8, True, None),
                              ("w4_per_channel_a8", 4, True, 8)]:
        acc[label] = accuracy(quantized(folded, wb, pc, cal_x, cfg, ab), x, y, cfg)
    return {"model": name, "revision": MODELS[name], "bn_layers_folded": folded.folded_pairs,
            "fold_max_logit_change": float(f"{drift:.2e}"), "channel_spread": channel_spread(folded),
            "test_images": len(y), "accuracy": {k: round(v, 4) for k, v in acc.items()}}


# --- per-store calibration -----------------------------------------------------------------------
def store_camera(seed: int):
    """A random but fixed camera response for one store, applied to pixels in [0, 1]."""
    g = torch.Generator().manual_seed(1000 + seed)
    u = lambda lo, hi: lo + (hi - lo) * float(torch.rand(1, generator=g))   # noqa: E731
    gain, offset, noise, blur = u(0.4, 1.8), u(-0.25, 0.25), u(0.02, 0.10), u(0.0, 0.6)
    tint = [u(0.8, 1.2) for _ in range(3)]                                   # white balance
    k = torch.tensor([[blur / 8] * 3, [blur / 8, 1 - blur, blur / 8], [blur / 8] * 3])
    kernel = k.view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def apply(x: torch.Tensor, noise_seed: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(2000 + 7919 * seed + noise_seed)
        y = nn.functional.conv2d(x, kernel, padding=1, groups=3)
        y = y * gain * torch.tensor(tint).view(1, 3, 1, 1) + offset
        y = y + noise * torch.randn(y.shape, generator=gen)
        return y.clamp(0, 1)                                                  # sensor saturation

    return apply, {"gain": round(gain, 2), "offset": round(offset, 2), "noise": round(noise, 3),
                   "blur": round(blur, 2), "tint_rgb": [round(t, 2) for t in tint]}


@torch.no_grad()
def calibrate_bn(model: nn.Module, unlabelled: torch.Tensor, cfg: dict) -> nn.Module:
    """Re-estimate every batch norm's running mean and variance on store images. No labels."""
    m = copy.deepcopy(model)
    bns = [mod for mod in m.modules() if isinstance(mod, nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None                       # cumulative average over all batches
    m.train()
    for i in range(0, len(unlabelled), 50):
        m(normalise(pixels(unlabelled[i:i + 50]), cfg))
    for bn in bns:
        bn.momentum = 0.1
    return m.eval()


def bn_stat_count(model: nn.Module) -> int:
    return sum(2 * mod.num_features for mod in model.modules() if isinstance(mod, nn.BatchNorm2d))


def run_stores(name: str, model, cfg, cal, test, stores: int, per_store: int) -> dict:
    (cal_x, _), (x, y) = cal, test
    rows = []
    for s in range(stores):
        cam, params = store_camera(s)
        # Each store's calibration images come from the calibration split (disjoint from the
        # test split) with their own sensor noise, so nothing is scored with the noise it was
        # calibrated on.
        pick = torch.randperm(len(cal_x), generator=torch.Generator().manual_seed(s))[:per_store]
        x_cal = cam(pixels(cal_x[pick]), noise_seed=1)
        calibrated = calibrate_bn(model, x_cal, cfg)
        q_generic = quantized(fold_bn(model), 8, True, x_cal, cfg)      # INT8 ranges from this store
        q = quantized(fold_bn(calibrated), 8, True, x_cal, cfg)
        score = lambda m: round(accuracy(m, x, y, cfg, camera=cam, noise_seed=2), 4)   # noqa: E731
        rows.append({"store": s, "camera": params, "generic": score(model), "generic_int8": score(q_generic),
                     "calibrated": score(calibrated), "calibrated_int8": score(q)})
    keys = ("generic", "generic_int8", "calibrated", "calibrated_int8")
    return {"model": name, "stores": stores, "unlabelled_images_per_store": per_store,
            "clean_test_accuracy": round(accuracy(model, x, y, cfg), 4),
            "mean_accuracy": {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys},
            "worst_store_accuracy": {k: min(r[k] for r in rows) for k in keys},
            "per_store_artifact_values": {"calibration": bn_stat_count(model),
                                          "whole_model": sum(p.numel() for p in model.parameters())},
            "per_store": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Imagenette 160px validation parquet")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stores", type=int, default=6)
    ap.add_argument("--per-store", type=int, default=200)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(torch.get_num_threads())
    out = {"data": {"dataset": "frgfm/imagenette 160px validation", "revision": DATA_REVISION,
                    "classes": CLASSES}, "models": []}
    t0 = time.time()
    for name in MODELS:
        model, cfg = load_model(name)
        cal, test = load_images(args.data, cfg)
        out["data"].update(calibration_images=len(cal[1]), test_images=len(test[1]))
        out["models"].append({"quantization": run_quant(name, model, cfg, cal, test),
                              "stores": run_stores(name, model, cfg, cal, test, args.stores, args.per_store)})
        print(json.dumps(out["models"][-1]["quantization"]), flush=True)
        print(json.dumps({k: v for k, v in out["models"][-1]["stores"].items() if k != "per_store"}), flush=True)
    out["wall_clock_s"] = round(time.time() - t0)
    out["cpu_threads"] = torch.get_num_threads()
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
