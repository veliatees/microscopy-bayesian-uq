import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from skimage import io as skio

BBBC038_URL = "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip"
def download_bbbc038(data_dir: Path = Path("/tmp/bbbc038")) -> Path:
        """download BBBC038 microscopy data and extract it."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "stage1_train.zip"
    extract_dir = data_dir / "stage1_train"

    if not zip_path.exists():
        print("BBBC038 indiriliyor...")
        urllib.request.urlretrieve(BBBC038_URL, zip_path)

    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

    return extract_dir

def load_sample(sample_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read RGB and Cell-ID Mask from a sample folder."""
    img_path = next((sample_dir / "images").glob("*.png"))
    img = skio.imread(img_path) #reads as RGB unlike OpenCV

    if img.ndim == 2:                    # if the image has 2 channels(gray), convert it to 3 channels
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]                   # remove the 4th channel if it exists so U-Net can accept it

    mask_paths = sorted((sample_dir / "masks").glob("*.png"))
    instance_mask = np.zeros(img.shape[:2], dtype=np.int32)
    for cell_id, mp in enumerate(mask_paths, start=1):  #enumerate the masks and assign a unique ID to each cell
        instance_mask[skio.imread(mp) > 0] = cell_id

    return img, instance_mask