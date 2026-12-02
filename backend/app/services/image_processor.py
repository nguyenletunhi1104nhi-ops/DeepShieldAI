"""Decode JPG/PNG, apply EXIF orientation, detect and preprocess one main face."""
import io
from pathlib import Path
import time
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .preprocessing import Detector, MediaError, PreprocessConfig, PreprocessResult, process_frame, validate_file


def decode_image_rgb(path: str | Path, config: PreprocessConfig | None = None) -> np.ndarray:
    """Shared bounded decode; AI-image inference must not require a face crop."""
    config = config or PreprocessConfig()
    path = validate_file(path, {'.jpg', '.jpeg', '.png'}, config.max_image_bytes)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(path.read_bytes())) as image:
                if image.format not in {'JPEG', 'PNG'}:
                    raise MediaError('CONTENT_FORMAT_MISMATCH', 'Noi dung file khong phai JPG/PNG.', 415)
                expected = 'PNG' if path.suffix.lower() == '.png' else 'JPEG'
                if image.format != expected:
                    raise MediaError('CONTENT_FORMAT_MISMATCH', 'Duoi file khong khop noi dung.', 415)
                if image.width * image.height > config.max_pixels:
                    raise MediaError('TOO_MANY_PIXELS', 'Do phan giai vuot gioi han.', 413)
                if getattr(image, 'n_frames', 1) != 1:
                    raise MediaError('ANIMATED_IMAGE', 'Chi ho tro anh tinh.', 415)
                image = ImageOps.exif_transpose(image)
                if 'A' in image.getbands() or 'transparency' in image.info:
                    rgba = image.convert('RGBA')
                    background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
                    image = Image.alpha_composite(background, rgba)
                rgb = np.array(image.convert('RGB'))
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise MediaError('TOO_MANY_PIXELS', 'Do phan giai vuot gioi han.', 413) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        if isinstance(exc, MediaError):
            raise
        raise MediaError('DECODE_ERROR', 'Khong giai ma duoc anh.') from exc
    return rgb


def preprocess_image(path: str | Path, detector: Detector,
                     config: PreprocessConfig | None = None) -> PreprocessResult:
    start=time.perf_counter()
    config=config or PreprocessConfig()
    rgb=decode_image_rgb(path,config)
    sample, record = process_frame(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), detector, config)
    result = PreprocessResult('image', 'READY' if sample else 'INSUFFICIENT_DATA',
                              [sample] if sample else [], [record], frames_sampled=1, frames_expected=1)
    result.processing_ms = (time.perf_counter() - start) * 1000
    return result
