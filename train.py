"""Train and evaluate 3D AxP-Net or a baseline on Duke Liver (DICOM) or CirrMRI600+ (PNG slices).

Every network gets the same input, loss, learning rate, early stopping, subject split and metrics.

Duke layout:      DATA_DIR/<subject>/...any sub-folders.../*.dcm      (each MRI series is one sample)
CirrMRI layout:   DATA_DIR/<subject>/images/*.png                     (each subject is one sample)

Example:
    python train.py --model axpnet --dataset duke --data-dir /path/to/data --out-dir runs/duke_axpnet --slice-step 4
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import pydicom
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize
from tqdm import tqdm

from baselines import (build_denseunet, build_gan_discriminator, build_gan_generator,
                       build_hybridunet, build_unet, build_vae)
from model import build_axpnet

MODELS = {"axpnet": build_axpnet, "vae": build_vae, "gan": build_gan_generator, "unet": build_unet,
          "denseunet": build_denseunet, "hybridunet": build_hybridunet}

VOLUME_SIZE = (64, 128, 128)  # D, H, W


# ---------------------------------------------------------------- data
def find_dicom_series(subject_dir):
    """Group the DICOM files of one subject by SeriesInstanceUID, skipping mask folders."""
    series = defaultdict(list)
    for root, _, files in os.walk(subject_dir):
        if "mask" in os.path.relpath(root, subject_dir).lower():
            continue
        for name in files:
            if name.lower().endswith((".dcm", ".dicom")):
                path = os.path.join(root, name)
                try:
                    header = pydicom.dcmread(path, stop_before_pixels=True)
                except Exception as err:
                    print(f"Skipping {path}: {err}")
                    continue
                series[str(getattr(header, "SeriesInstanceUID", root))].append(path)
    return series


def find_png_slices(subject_dir):
    """Return the PNG slices of one subject in numerical order (slice_2 before slice_10)."""
    folder = os.path.join(subject_dir, "images")
    if not os.path.isdir(folder):
        return {}
    names = [n for n in os.listdir(folder) if n.lower().endswith(".png")]
    names.sort(key=lambda n: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n.lower())])
    return {"images": [os.path.join(folder, n) for n in names]}


def read_dicom_slices(paths):
    """Return the slices of one series sorted by position, or None if a file is not a 2D image."""
    slices = []
    for path in paths:
        ds = pydicom.dcmread(path)
        img = ds.pixel_array.astype(np.float32)
        if img.ndim != 2:
            return None
        img = img * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        position = getattr(ds, "SliceLocation", None)
        if position is None:
            position = getattr(ds, "InstanceNumber", None)
        slices.append((float(position) if position is not None else len(slices), img))
    slices.sort(key=lambda item: item[0])
    return [img for _, img in slices]


def read_png_slices(paths):
    images = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]
    return None if any(img is None for img in images) else [img.astype(np.float32) for img in images]


DATASETS = {"duke": (find_dicom_series, read_dicom_slices), "cirrmri": (find_png_slices, read_png_slices)}


def build_volume(slices):
    """Normalize, resize and stack the slices into a [0, 1] volume of VOLUME_SIZE."""
    out = []
    for img in slices:
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        out.append(cv2.resize(img, (VOLUME_SIZE[2], VOLUME_SIZE[1]), interpolation=cv2.INTER_AREA))
    vol = np.stack(out)
    if vol.shape[0] != VOLUME_SIZE[0]:
        vol = resize(vol, VOLUME_SIZE, order=1, mode="reflect", anti_aliasing=True)
    return vol.astype(np.float32)


def interpolate_slices(vol, step):
    """Keep every `step`-th slice and fill the gaps by linear interpolation in depth."""
    depth = vol.shape[0]
    kept = np.arange(0, depth, step)
    if kept[-1] != depth - 1:
        kept = np.append(kept, depth - 1)
    z = np.arange(depth)
    hi = np.clip(np.searchsorted(kept, z, side="left"), 1, len(kept) - 1)
    lo = hi - 1
    t = ((z - kept[lo]) / (kept[hi] - kept[lo])).astype(np.float32)[:, None, None]
    return (1 - t) * vol[kept[lo]] + t * vol[kept[hi]]


def make_sample(vol, step):
    """Return (input, target). The input is built only from the retained slices."""
    sparse = interpolate_slices(vol, step)
    views = [sparse,
             resize(np.transpose(sparse, (1, 0, 2)), VOLUME_SIZE, order=1),
             resize(np.transpose(sparse, (2, 0, 1)), VOLUME_SIZE, order=1)]
    return np.stack(views, axis=-1).astype(np.float32), vol[..., None]


def make_dataset(samples, step, batch_size, shuffle, seed):
    def generate():
        for _, vol in samples:
            yield make_sample(vol, step)
    ds = tf.data.Dataset.from_generator(generate, output_signature=(
        tf.TensorSpec((*VOLUME_SIZE, 3), tf.float32), tf.TensorSpec((*VOLUME_SIZE, 1), tf.float32)))
    if shuffle:
        ds = ds.shuffle(min(len(samples), 32), seed=seed)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def split_subjects(subjects, val_fraction, test_fraction, seed):
    subjects = list(np.random.default_rng(seed).permutation(subjects))
    n_test = max(1, round(len(subjects) * test_fraction))
    n_val = max(1, round(len(subjects) * val_fraction))
    if len(subjects) < n_test + n_val + 1:
        raise SystemExit("Not enough subjects for a training/validation/test split.")
    return subjects[n_test + n_val:], subjects[n_test:n_test + n_val], subjects[:n_test]


# ---------------------------------------------------------------- loss and metrics
def combined_loss(y_true, y_pred):
    mae = tf.reduce_mean(tf.abs(y_true - y_pred))
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    return mae + 0.5 * (1.0 - ssim) + 0.1 * mse


def discriminator_loss(real, fake):
    bce = tf.keras.losses.BinaryCrossentropy()
    return bce(tf.ones_like(real), real) + bce(tf.zeros_like(fake), fake)


def compute_metrics(target, pred):
    """Metrics for one volume. Dice compares voxels brighter than 0.5; it is not organ segmentation."""
    a, b = target > 0.5, pred > 0.5
    return {"MAE": float(np.mean(np.abs(target - pred))),
            "MSE": float(np.mean((target - pred) ** 2)),
            "PSNR": float(peak_signal_noise_ratio(target, pred, data_range=1.0)),
            "SSIM": float(structural_similarity(target, pred, data_range=1.0)),
            "Dice_0.5": float(2 * np.sum(a & b) / (a.sum() + b.sum() + 1e-8))}


# ---------------------------------------------------------------- GPU power and energy
class PowerMeter:
    """Integrates sampled GPU power over time. Reports None when NVML is unavailable."""

    def __init__(self):
        self.energy_j, self.seconds, self.last, self.handle = 0.0, 0.0, None, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml, self.handle = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            print("NVML not available: GPU power and energy will not be reported.")

    def sample(self):
        if self.handle is None:
            return
        now, watts = time.time(), self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        if self.last is not None:
            dt = now - self.last[0]
            self.energy_j += 0.5 * (watts + self.last[1]) * dt
            self.seconds += dt
        self.last = (now, watts)

    def report(self):
        if self.handle is None or self.seconds == 0:
            return {"energy_MJ": None, "mean_power_W": None}
        return {"energy_MJ": self.energy_j / 1e6, "mean_power_W": self.energy_j / self.seconds}


# ---------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--slice-step", type=int, required=True,
                   help="keep every N-th slice as network input (N >= 2); the full volume is the target")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-slices", type=int, default=16, help="ignore volumes with fewer slices")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.slice_step < 2:
        p.error("--slice-step must be at least 2: with 1, the input contains the target volume itself.")
    return args


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    subjects = sorted(d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d)))
    parts = dict(zip(("train", "val", "test"),
                     split_subjects(subjects, args.val_fraction, args.test_fraction, args.seed)))
    find, read = DATASETS[args.dataset]
    data = {}
    for part, names in parts.items():
        data[part] = []
        for subject in tqdm(names, desc=f"Loading {part}"):
            for uid, paths in find(os.path.join(args.data_dir, subject)).items():
                try:
                    slices = read(paths)
                    if slices is None or len(slices) < args.min_slices:
                        continue
                    vol = build_volume(slices)
                except Exception as err:
                    print(f"Skipping series {uid} of {subject}: {err}")
                    continue
                data[part].append((f"{subject}/{uid}", vol))
        print(f"{part}: {len(names)} subjects, {len(data[part])} volumes")
        if not data[part]:
            raise SystemExit(f"No usable volumes in the {part} set.")
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "split": {k: [str(s) for s in v] for k, v in parts.items()}}, f, indent=2)

    train_ds = make_dataset(data["train"], args.slice_step, args.batch_size, True, args.seed)
    val_ds = make_dataset(data["val"], args.slice_step, args.batch_size, False, args.seed)

    model = MODELS[args.model]((*VOLUME_SIZE, 3))
    print(f"{args.model}: {model.count_params():,} parameters")

    def make_optimizer(**kwargs):
        schedule = tf.keras.optimizers.schedules.ExponentialDecay(args.lr, 1000, 0.96, staircase=True)
        return tf.keras.optimizers.Adam(schedule, clipvalue=1.0, **kwargs)

    if args.model == "gan":
        discriminator = build_gan_discriminator((*VOLUME_SIZE, 1))
        optimizer, d_optimizer = make_optimizer(beta_1=0.5), make_optimizer(beta_1=0.5)

        @tf.function
        def train_step(x, y):
            with tf.GradientTape() as tape:
                d_loss = discriminator_loss(discriminator(y, training=True),
                                            discriminator(model(x, training=False), training=True))
            grads = tape.gradient(d_loss, discriminator.trainable_variables)
            d_optimizer.apply_gradients(zip(grads, discriminator.trainable_variables))
            with tf.GradientTape() as tape:
                pred = model(x, training=True)
                fake = discriminator(pred, training=False)
                adversarial = tf.keras.losses.BinaryCrossentropy()(tf.ones_like(fake), fake)
                loss = combined_loss(y, pred)
                total = adversarial + 10.0 * loss
            grads = tape.gradient(total, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return loss
    else:
        optimizer = make_optimizer()

        @tf.function
        def train_step(x, y):
            with tf.GradientTape() as tape:
                loss = combined_loss(y, model(x, training=True))
                total = loss + tf.add_n(model.losses) if model.losses else loss  # KL term of the VAE
            grads = tape.gradient(total, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return loss

    @tf.function
    def val_step(x, y):
        return combined_loss(y, model(x, training=False))

    weights_path = os.path.join(args.out_dir, "best.weights.h5")
    best, stale, history, meter, start = float("inf"), 0, [], PowerMeter(), time.time()
    for epoch in range(1, args.epochs + 1):
        train_losses = []
        for x, y in tqdm(train_ds, desc=f"Epoch {epoch}", leave=False):
            train_losses.append(float(train_step(x, y)))
            meter.sample()
        val_loss = float(np.mean([float(val_step(x, y)) for x, y in val_ds]))
        meter.sample()
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        pd.DataFrame(history).to_csv(os.path.join(args.out_dir, "history.csv"), index=False)
        print(f"Epoch {epoch}: train {history[-1]['train_loss']:.4f}, val {val_loss:.4f}")
        if val_loss < best:
            best, stale = val_loss, 0
            model.save_weights(weights_path)
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping.")
                break
    train_seconds = time.time() - start

    # Test on held-out subjects with the best weights, next to plain interpolation
    if not np.isfinite(best):
        raise SystemExit("Validation loss was never finite; no weights were saved.")
    model.load_weights(weights_path)
    rows = []
    for name, vol in tqdm(data["test"], desc="Testing"):
        x, _ = make_sample(vol, args.slice_step)
        pred = model(x[None], training=False).numpy()[0, ..., 0]
        rows.append({"volume": name, "method": args.model, **compute_metrics(vol, pred)})
        rows.append({"volume": name, "method": "Linear interpolation", **compute_metrics(vol, x[..., 0])})
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out_dir, "test_results.csv"), index=False)
    print(results.drop(columns="volume").groupby("method").agg(["mean", "std"]).T.to_string())

    with open(os.path.join(args.out_dir, "efficiency.json"), "w") as f:
        json.dump({"model": args.model, "parameters": model.count_params(), "train_time_ks": train_seconds / 1000, **meter.report()},
                  f, indent=2)


if __name__ == "__main__":
    main()
