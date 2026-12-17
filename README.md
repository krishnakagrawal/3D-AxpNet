# 3D AxP-Net

TensorFlow code for **3D AxP-Net: A Lightweight Axial-Attention and Gated Dual-Path Network for 3D MRI Reconstruction**.

![Architecture of 3D AxP-Net](assets/architecture.png)

3D AxP-Net is an encoder-bottleneck-decoder network with 5.21M parameters:

- **GDPA (Gated Dual-Path Aggregation):** two convolutional paths, one with slice-wise channel attention, combined by a voxel-wise gate.
- **MSAA (Multi-Scale Axial Attention):** weighted multi-scale 3D convolutions followed by parallel height and width attention.
- **Asymmetric decoder:** upsamples depth first, then height and width, with additive skip connections.

## Installation

```bash
pip install -r requirements.txt
```

## Build the model

```python
from model import build_axpnet

model = build_axpnet((64, 128, 128, 3))  # D, H, W, channels
model.summary()
```

The output is a `64 x 128 x 128 x 1` volume with values between 0 and 1.

## Networks

| `--model` | Network | Parameters (M) | GMACs |
|---|---|---|---|
| `axpnet` | 3D AxP-Net (proposed) | 5.21 | 227.4 |
| `denseunet` | 3D DenseUNet | 6.84 | 1438.8 |
| `hybridunet` | 3D HybridUNet (convolutions with a transformer bottleneck) | 7.74 | 521.2 |
| `gan` | 3D GAN (generator only; the discriminator adds 11.15M parameters in training) | 22.17 | 49.8 |
| `unet` | 3D UNet | 22.59 | 239.6 |
| `vae` | 3D VAE | 202.16 | 5.5 |

Values are for one `64 x 128 x 128 x 3` input. Run `python model_cost.py` to reproduce them. The baselines are our own implementations, not the original authors' code.

## Data

No data is included in this repository. Obtain the datasets from their authors and follow their terms of use:

- [Duke Liver Dataset](https://zenodo.org/record/7774566) (DICOM)
- CirrMRI600+ (2D PNG slices)

```
Duke:      DATA_DIR/<subject>/(any sub-folders)/*.dcm     each MRI series is one sample
CirrMRI:   DATA_DIR/<subject>/images/*.png                each subject is one sample
```

Duke files in folders with "mask" in their name are ignored.

## Training and testing

```bash
python train.py --model axpnet --dataset duke --data-dir /path/to/duke --out-dir runs/duke_axpnet --slice-step 4
python train.py --model unet --dataset cirrmri --data-dir /path/to/cirrmri/train --out-dir runs/cirrmri_unet --slice-step 4
```

`--slice-step N` sets the task: the network sees only every N-th slice, with the gaps filled by linear interpolation, and must recover the full volume. The three input channels are the axial, coronal and sagittal arrangements of that interpolated volume. `N` must be at least 2.

All networks use the same input, reconstruction loss, learning rate, early stopping and metrics. The GAN adds an adversarial loss and the VAE a KL loss. Subjects are split into training, validation and test sets; with the same `--seed`, `--val-fraction` and `--test-fraction`, every network gets the same split. The best validation weights are tested on the held-out subjects and compared with plain linear interpolation.

| Output file | Content |
|---|---|
| `config.json` | Settings and the subject split |
| `best.weights.h5` | Weights with the lowest validation loss |
| `history.csv` | Training and validation loss |
| `test_results.csv` | MAE, MSE, PSNR, SSIM and Dice for each test volume |
| `efficiency.json` | Parameters, training time, mean GPU power and energy |

`Dice_0.5` compares voxels brighter than 0.5. It does not measure liver segmentation.
