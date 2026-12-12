import os
import shutil
import ssl
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

BBBC038_URL = "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip"
def download_bbbc038(data_dir: Path = Path("/tmp/bbbc038")) -> Path:
    """Download BBBC038 microscopy data and extract it."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "stage1_train.zip"
    extract_dir = data_dir / "stage1_train"

    if not zip_path.exists():
        print("Downloading BBBC038...")
        cafile = os.environ.get("SSL_CERT_FILE")
        if not cafile:
            try:
                import certifi
                cafile = certifi.where()
            except ImportError:
                cafile = None
        ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
        try:
            with urllib.request.urlopen(BBBC038_URL, context=ctx) as resp, open(zip_path, "wb") as f:
                shutil.copyfileobj(resp, f)
        except urllib.error.URLError:
            subprocess.run(["curl", "-fSL", BBBC038_URL, "-o", str(zip_path)], check=True)

    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

    return extract_dir

def load_sample(sample_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read RGB and Cell-ID Mask from a sample folder."""
    img_path = next((sample_dir / "images").glob("*.png"))
    img = np.array(Image.open(img_path))  # reads as RGB unlike OpenCV

    if img.ndim == 2:                    # if the image has 2 channels(gray), convert it to 3 channels
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]                   # remove the 4th channel if it exists so U-Net can accept it

    mask_paths = sorted((sample_dir / "masks").glob("*.png"))
    instance_mask = np.zeros(img.shape[:2], dtype=np.int32)
    for cell_id, mp in enumerate(mask_paths, start=1): 
        instance_mask[np.array(Image.open(mp)) > 0] = cell_id

    return img, instance_mask


def to_three_class(instance_mask: np.ndarray) -> np.ndarray:
    """Convert cell-ID mask to 3 classes: 0=background, 1=inner cell, 2=cell boundary."""
    target = np.zeros(instance_mask.shape, dtype=np.int64)
    target[instance_mask > 0] = 1
    padded = np.pad(instance_mask, 1, mode="edge")
    diff = (
        (instance_mask != padded[:-2, 1:-1])
        | (instance_mask != padded[2:, 1:-1])
        | (instance_mask != padded[1:-1, :-2])
        | (instance_mask != padded[1:-1, 2:])
    )
    target[diff & (instance_mask > 0)] = 2
    return target


def normalise_image(img: np.ndarray) -> np.ndarray:
    """Convert image to float32, normalize it and transpose to (C, H, W)."""
    x = img.astype(np.float32) / 255.0  #x= image that will be fed to u-net
    x = (x - x.mean()) / (x.std() + 1e-6)   #remove the 0 division error
    return x.transpose(2, 0, 1)             #pytorch expects (channel, height, width) not (height,width,channel)

def detect_modality(img: np.ndarray) -> str:
    """Detect the modality of the image based on color and brightness."""
    x = img.astype(np.float32)
    colour_diff = np.abs(x[..., 0] - x[..., 1]).mean() + np.abs(x[..., 1] - x[..., 2]).mean()
    if colour_diff > 5.0:
        return "histology"          # pink/purple stained tissue image
    return "fluorescence" if x.mean() < 100.0 else "brightfield"


def load_all_samples(extract_dir: Path) -> dict[str, dict]:
    """Load and preprocess every BBBC038 sample into memory once."""
    sample_dirs = sorted(p for p in extract_dir.iterdir() if p.is_dir())
    samples = {}

    for sdir in sample_dirs:
        img, instance_mask = load_sample(sdir)
        samples[sdir.name] = {
            "x": normalise_image(img),
            "y": to_three_class(instance_mask),
            "modality": detect_modality(img),
        }

    return samples


def make_splits(samples: dict[str, dict], seed: int = 42) -> dict[str, list[str]]:
    """Split fluorescence into train/val/test_id and hold out histology+brightfield as test_ood."""
    id_ids = sorted(k for k, v in samples.items() if v["modality"] == "fluorescence")
    ood_ids = sorted(k for k, v in samples.items() if v["modality"] != "fluorescence")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(id_ids))
    id_shuffled = [id_ids[i] for i in perm]

    n = len(id_shuffled)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    return {
        "train_id": id_shuffled[:n_train],
        "val_id": id_shuffled[n_train : n_train + n_val],
        "test_id": id_shuffled[n_train + n_val :],
        "test_ood": ood_ids,
    }


class NucleiCropDataset(torch.utils.data.Dataset):
    """Random 256x256 crops with 90-degree rotations and flips for training."""

    def __init__(self, samples: dict[str, dict], ids: list[str], crop_size: int = 256, crops_per_image: int = 4):
        self.samples = samples
        self.ids = ids
        self.crop_size = crop_size
        self.crops_per_image = crops_per_image

    def __len__(self) -> int:
        return len(self.ids) * self.crops_per_image

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[self.ids[idx // self.crops_per_image]]
        x, y = item["x"], item["y"]
        h, w = y.shape

        if h < self.crop_size or w < self.crop_size:
            ph, pw = max(0, self.crop_size - h), max(0, self.crop_size - w)
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="reflect")
            y = np.pad(y, ((0, ph), (0, pw)), mode="constant", constant_values=0)
            h, w = y.shape

        y0 = np.random.randint(0, h - self.crop_size + 1)
        x0 = np.random.randint(0, w - self.crop_size + 1)
        x = x[:, y0 : y0 + self.crop_size, x0 : x0 + self.crop_size]
        y = y[y0 : y0 + self.crop_size, x0 : x0 + self.crop_size]

        k = np.random.randint(4)
        x = np.rot90(x, k, axes=(1, 2))
        y = np.rot90(y, k)
        if np.random.rand() < 0.5:
            x = np.flip(x, axis=2)
            y = np.flip(y, axis=1)

        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def pad_to_multiple(x: np.ndarray, multiple: int = 16) -> tuple[np.ndarray, int, int]:
    """Pad (C, H, W) image so H and W are divisible by 16 for full-image U-Net inference."""
    _, h, w = x.shape
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return x, h, w
    x_pad = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="reflect")
    return x_pad, h, w


def corrupt_image(x: np.ndarray, blur_sigma: float = 2.0, noise_std: float = 0.4, seed: int = 0) -> np.ndarray:
    """Simulate out-of-focus microscope blur and sensor noise (aleatoric degradation)."""
    rng = np.random.default_rng(seed)
    blurred = np.stack([gaussian_filter(x[c], sigma=blur_sigma) for c in range(x.shape[0])], axis=0)
    noisy = blurred + rng.normal(0.0, noise_std, size=blurred.shape).astype(np.float32)
    return noisy.astype(np.float32)