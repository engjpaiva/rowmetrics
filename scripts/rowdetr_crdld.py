"""Train RowDetr (Cheppally and Sharda, 2025; https://github.com/r4hul77/RowDetr-v2) on CRDLD and
write test predictions in the polyline format read by rowmetrics (fmt "lines").

Run from the root of a RowDetr-v2 checkout, with PYTHONPATH set to it:
  python rowdetr_crdld.py train   --data /content/crdld_rowdetr --work /content/rowdetr_work --epochs 100
  python rowdetr_crdld.py predict --data /content/crdld_rowdetr --work /content/rowdetr_work \
                                  --ckpt <best .pth> --out /content/pred_rowdetr
The model settings follow the authors' train_scripts/run_dist.py (RegNetX-008 backbone, 100
polynomial proposals of degree 2, deformable attention, input 640 x 384, PolyOptLoss + AbsLoss,
AdamW 2e-4); only paths, batch size, workers and the number of epochs are changed.
Prediction output: <out>/<crop>__<stem>.txt, one line per row with confidence > 0.5:
x1 y1 x2 y2 ... normalised to [0, 1], sampled at 20 points along the polynomial.
"""
import argparse, os, json, glob
import numpy as np
import torch

import datasets.row_detection_dataset  # noqa: F401  (registers RowDetection)
from transforms.custom_transforms import *  # noqa: F401,F403
from metrics.poly_distance_metric import *  # noqa: F401,F403
from metrics.classic_metrics import *  # noqa: F401,F403
from metrics.metrics import *  # noqa: F401,F403
from models import *  # noqa: F401,F403
from models.poly_transformer import NeuRowNet  # noqa: F401
from mmengine.runner import Runner, load_checkpoint
from mmengine.config import Config
from mmengine.registry import MODELS, TRANSFORMS

H, W = 384, 640


def build_cfg(data, work, epochs, batch, workers):
    loss = [({"type": "PolyOptLoss"}, 0.99), ({"type": "AbsLoss"}, 0.1)]
    return {
        "model": {"size": (H, W), "type": "NeuRowNet", "backbone": "regnetx_008.tv2_in1k", "n_poly": 100,
                  "n_degree": 2, "data_preprocessor": None, "polylossWithCoeffs": loss,
                  "classLossesWithCoeffs": [({"type": "BCEWithLogitsLoss"}, 0.25)], "viz": False, "frozen": False,
                  "quant": True, "levels": 3, "head_levels": 3, "em_dim": 256, "sampling_points": 3, "num_points": 2,
                  "head": "Decoder", "num_heads": 16, "atten_type": "deform", "use_poly_act": False,
                  "pred_layers": 3, "deform_levels": 3},
        "train_dataloader": {
            "batch_size": batch, "num_workers": workers, "sampler": {"type": "DefaultSampler", "shuffle": True},
            "dataset": {"type": "RowDetection", "dataset_dir": f"{data}/train", "pipeline": [
                {"type": "LoadImageFromFile"},
                {"type": "Normalize", "mean": [123.65, 116.28, 103.936], "std": [58.395, 57.12, 57.375]},
                {"type": "LoadRowDetectionLabel"}, {"type": "CustomToTensor"},
                {"type": "CustomResize", "size": (W, H)},
                {"type": "CustomRandomAffine", "degrees": (-60, 60), "translate": (0.4, 0.4), "scale": (0.8, 1.5),
                 "shear": 45, "p": 0.5},
                {"type": "Kansas", "snow_prob": 0.5, "rain_prob": 0.5},
                {"type": "CustomColorJitter", "brightness": 0.5, "contrast": 0.25, "saturation": 0.05, "hue": 0.15,
                 "p": 0.5},
                {"type": "CustomMotionBlur", "kernel_size": 5, "angle": (-0.5, 0.5), "direction": (-1, 1), "p": 0.5},
                {"type": "CutOut", "scale": (0.5, 0.5), "prob": 0.5, "ratio": (0.3, 0.5)},
                {"type": "NormalizeRowDetectionLabel"}, {"type": "CustomRandomFlip", "prob": 0.25},
                {"type": "FitCurves", "n_degree": 2, "normalize": True}]},
            "collate_fn": {"type": "row_detection_collate"}},
        "val_dataloader": {
            "batch_size": batch, "num_workers": workers, "sampler": {"type": "DefaultSampler", "shuffle": False},
            "dataset": {"type": "RowDetection", "dataset_dir": f"{data}/val", "pipeline": [
                {"type": "LoadImageFromFile"},
                {"type": "Normalize", "mean": [123.65, 116.28, 103.936], "std": [58.395, 57.12, 57.375]},
                {"type": "LoadLabelFromFile"}, {"type": "Resize", "scale": (W, H), "keep_ratio": False},
                {"type": "AddFirstKeyPoint", "normalized": True}, {"type": "CustomToTensor"},
                {"type": "FitCurves", "n_degree": 2, "normalize": True}]},
            "collate_fn": {"type": "row_detection_metrics_collate"}},
        "val_evaluator": {"type": "PolyDistanceEvaluator", "metrics": [
            {"type": "PolyDistanceMetric", "judging_loss_name": "PointWiseLoss", "threshold": 0.5},
            {"type": "ClassicMetrics", "judging_loss_name": "PointWiseLoss", "threshold": 0.5, "H": H, "W": W}]},
        "train_cfg": {"by_epoch": True, "max_epochs": epochs, "val_interval": 5},
        "val_cfg": {"type": "ValLoop"},
        "optim_wrapper": {"type": "AmpOptimWrapper", "dtype": "float32", "optimizer": {"type": "AdamW", "lr": 2e-4},
                          "paramwise_cfg": {"custom_keys": {"backbone": dict(lr_mult=0.1), "encoder": dict(lr_mult=0.1)}}},
        "work_dir": work,
        "default_hooks": {"checkpoint": {"type": "CheckpointHook", "interval": 5, "save_best": "F1 @ 10",
                                         "rule": "greater", "max_keep_ckpts": 3, "save_last": True}},
        "param_scheduler": [
            {"type": "LinearLR", "start_factor": 1e-3, "by_epoch": False, "begin": 0, "end": 60},
            {"type": "CosineAnnealingLR", "by_epoch": True, "T_max": epochs, "eta_min": 1e-7,
             "begin": 5 if epochs > 5 else 0, "end": epochs}],
        "randomness": {"seed": 0},
        "resume": True,             # continue from the last checkpoint in work_dir, if any
    }


def fix_resume_pointer(work):
    """mmengine resumes from the file named in work_dir/last_checkpoint. On Google Drive that file can
    name a checkpoint that was never fully written (a disconnect during saving): point it at the newest
    checkpoint that exists, or remove it."""
    ptr = os.path.join(work, "last_checkpoint")
    if not os.path.exists(ptr):
        return
    target = open(ptr).read().strip()
    if os.path.exists(target) and os.path.getsize(target) > 0:
        return
    ckpts = sorted(glob.glob(os.path.join(work, "epoch_*.pth")),
                   key=lambda f: int(os.path.basename(f)[6:-4]))
    ckpts = [c for c in ckpts if os.path.getsize(c) > 0]
    if ckpts:
        open(ptr, "w").write(ckpts[-1])
        print("resume pointer fixed:", ckpts[-1])
    else:
        os.remove(ptr)
        print("no usable checkpoint: training starts from scratch")


def train(a):
    torch.manual_seed(0)
    fix_resume_pointer(a.work)
    cfg = Config(cfg_dict=build_cfg(a.data, a.work, a.epochs, a.batch, a.workers))
    cfg.dump(os.path.join(a.work, "rowdetr_crdld_config.py")) if os.path.isdir(a.work) else None
    Runner.from_cfg(cfg).train()


@torch.no_grad()
def predict(a):
    cfg = Config(cfg_dict=build_cfg(a.data, a.work, a.epochs, a.batch, a.workers))
    model = MODELS.build(cfg.model)
    # The checkpoint is one this script trained; it also stores mmengine's training log objects,
    # which PyTorch >= 2.6 refuses with weights_only=True. Only the model weights are used.
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {len(sd)} tensors; missing {len(missing)}, unexpected {len(unexpected)}")
    if len(missing) > 0.05 * len(sd):
        raise RuntimeError(f"checkpoint does not match the model: {missing[:5]}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    pipe = [TRANSFORMS.build(t) for t in [
        {"type": "LoadImageFromFile"},
        {"type": "Normalize", "mean": [123.65, 116.28, 103.936], "std": [58.395, 57.12, 57.375]},
        {"type": "Resize", "scale": (W, H), "keep_ratio": False}]]
    os.makedirs(a.out, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(a.images, "*")))
    lam = np.linspace(0, 1, 20)
    nf = os.path.join(a.data, "names.json")
    names = json.load(open(nf)) if os.path.exists(nf) else {}
    for p in imgs:
        d = {"img_path": p}
        for t in pipe:
            d = t(d)
        x = torch.from_numpy(np.ascontiguousarray(d["img"].transpose(2, 0, 1)[None])).float().to(dev)
        polys, conf = model(x, mode="predict")
        conf = conf.cpu().numpy()[0].reshape(-1)
        polys = polys.cpu().numpy()[0]
        lines = []
        for k in np.nonzero(conf > a.conf)[0]:
            xs = np.clip(np.polyval(polys[k, 0], lam), 0, 1)
            ys = np.clip(np.polyval(polys[k, 1], lam), 0, 1)
            pts = " ".join(f"{u:.5f} {v:.5f}" for u, v in zip(xs, ys))
            lines.append(f"{conf[k]:.4f} {pts}" if a.with_conf else pts)
        stem = os.path.splitext(os.path.basename(p))[0]
        stem = names.get(stem, stem)
        open(os.path.join(a.out, f"{stem}.txt"), "w").write("\n".join(lines))
    print("predicted", len(imgs), "images into", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ckpt")
    ap.add_argument("--with-conf", action="store_true",
                    help="prefix each line with its confidence (for choosing the threshold on the val split)")
    ap.add_argument("--images", help="folder of images to predict (default: <data>/test/images)")
    ap.add_argument("--out")
    ap.add_argument("--conf", type=float, default=0.5)
    a = ap.parse_args()
    a.images = a.images or os.path.join(a.data, "test", "images")
    train(a) if a.mode == "train" else predict(a)
