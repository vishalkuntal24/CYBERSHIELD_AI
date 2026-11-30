"""Local QR decoding. The image never leaves the machine; any decoded link is analysed, never opened."""
import io
import cv2, numpy as np
from PIL import Image

MAX_PIXELS = 16_000_000


def decode_qr(data: bytes):
    try:
        Image.open(io.BytesIO(data)).verify()
        im = Image.open(io.BytesIO(data))
    except Exception:
        raise ValueError("File is not a valid image (use PNG, JPG, WEBP or BMP).")
    if im.format not in ("PNG", "JPEG", "WEBP", "BMP", "GIF"):
        raise ValueError("Unsupported image type. Use PNG, JPG, WEBP or BMP.")
    if im.width * im.height > MAX_PIXELS:
        raise ValueError("Image is too large.")
    img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    cands = [img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))]
    if max(h, w) < 600: cands.append(cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    if max(h, w) > 1400:
        k = 1200 / max(h, w); cands.append(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    det = cv2.QRCodeDetector()
    for c in cands:
        val, _, _ = det.detectAndDecode(c)
        if val: return val
    return None
