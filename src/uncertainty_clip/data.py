"""Image encoding shared by dataset preparation and compression experiments."""

import io

from PIL import Image, ImageOps


def encode_image(image, *, edge=224, quality=40, format="WEBP", shortest=False, lossless=False):
    """Preserve aspect ratio and EXIF orientation; never upscale during storage."""
    if edge < 1 or not 1 <= quality <= 100:
        raise ValueError("edge must be positive and quality must be between 1 and 100")
    image = ImageOps.exif_transpose(image).convert("RGB")
    if shortest:
        scale = min(1.0, edge / min(image.size))
        image = image.resize(tuple(max(1, round(d * scale)) for d in image.size), Image.Resampling.LANCZOS)
    else:
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format=format, quality=quality, **({"lossless": lossless} if format == "WEBP" else {}))
    return output.getvalue()
