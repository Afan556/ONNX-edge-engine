"""Image preprocessing. Torch-free so the API service stays lean."""

import numpy as np
from PIL import Image

from edgeopt.arraytypes import NDArray

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image(img: Image.Image) -> NDArray:
    """Resize(256) -> CenterCrop(224) -> normalize. Returns float32 (1, 3, 224, 224)."""
    img = img.convert("RGB")
    width, height = img.size
    scale = 256 / min(width, height)
    img = img.resize(
        (max(224, round(width * scale)), max(224, round(height * scale))),
        Image.Resampling.BILINEAR,
    )
    width, height = img.size
    left, top = (width - 224) // 2, (height - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr.transpose(2, 0, 1) - _MEAN) / _STD
    out: NDArray = arr[np.newaxis].astype(np.float32)  
    return out
