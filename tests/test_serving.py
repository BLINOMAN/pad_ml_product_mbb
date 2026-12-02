import io

import numpy as np
import pytest
from PIL import Image

from pad_ml_product_mbb.serving.api import preprocess


def test_training_preprocessing() -> None:
    pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    stats = dict(mean=[0.1, 0.2, 0.3], std=[0.2, 0.3, 0.4])
    actual = preprocess(stream.getvalue(), stats)
    expected = (
        (pixels.astype(np.float32) / 255 - np.array(stats["mean"], dtype=np.float32))
        / np.array(stats["std"], dtype=np.float32)
    ).transpose(2, 0, 1)[None]
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (1, 3, 32, 32)


def test_invalid_image() -> None:
    with pytest.raises(OSError):
        preprocess(b"not an image", dict(mean=[0] * 3, std=[1] * 3))
