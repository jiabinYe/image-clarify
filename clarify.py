import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class EnhanceParams:
    denoise_h: int
    sharpen: float
    clahe: float
    scale: float


def _imread_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def _imwrite_bgr(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    elif ext == ".png":
        ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    else:
        ok, buf = cv2.imencode(ext if ext else ".png", bgr)
    if not ok:
        raise ValueError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def _apply_clahe(bgr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clip = float(np.clip(1.0 + strength * 2.0, 1.0, 6.0))
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def _denoise(bgr: np.ndarray, h: int) -> np.ndarray:
    if h <= 0:
        return bgr
    h = int(np.clip(h, 1, 30))
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)


def _sharpen(bgr: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return bgr
    amount = float(np.clip(amount, 0.0, 3.0))
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2, sigmaY=1.2)
    out = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _scale(bgr: np.ndarray, scale: float) -> np.ndarray:
    if scale is None or abs(scale - 1.0) < 1e-6:
        return bgr
    scale = float(np.clip(scale, 0.1, 8.0))
    h, w = bgr.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(bgr, (new_w, new_h), interpolation=interp)


def enhance(bgr: np.ndarray, p: EnhanceParams) -> np.ndarray:
    out = bgr
    out = _scale(out, p.scale)
    out = _apply_clahe(out, p.clahe)
    out = _denoise(out, p.denoise_h)
    out = _sharpen(out, p.sharpen)
    return out


def _iter_images(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    pattern = "**/*" if recursive else "*"
    return [p for p in input_path.glob(pattern) if p.is_file() and p.suffix.lower() in exts]


def _resolve_output_path(in_path: Path, in_root: Path, out_root: Path) -> Path:
    if in_root.is_file():
        return out_root
    rel = in_path.relative_to(in_root)
    return out_root / rel


def main() -> int:
    ap = argparse.ArgumentParser(description="Image clarify/enhance (denoise + sharpen + contrast).")
    ap.add_argument("--input", "-i", required=True, help="Input image path or directory")
    ap.add_argument("--output", "-o", required=True, help="Output image path or directory")
    ap.add_argument("--recursive", action="store_true", help="When input is a directory, scan recursively")
    ap.add_argument("--denoise", type=int, default=8, help="Denoise strength (0-30), default 8")
    ap.add_argument("--sharpen", type=float, default=0.8, help="Sharpen amount (0-3), default 0.8")
    ap.add_argument("--clahe", type=float, default=0.6, help="Local contrast strength (0-2), default 0.6")
    ap.add_argument("--scale", type=float, default=1.0, help="Resize scale (0.1-8), default 1.0")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        raise SystemExit(f"Input not found: {in_path}")

    imgs = _iter_images(in_path, args.recursive)
    if not imgs:
        raise SystemExit("No images found under input path.")

    params = EnhanceParams(
        denoise_h=int(args.denoise),
        sharpen=float(args.sharpen),
        clahe=float(args.clahe),
        scale=float(args.scale),
    )

    in_root = in_path
    ok_count = 0
    for p in imgs:
        try:
            bgr = _imread_bgr(p)
            out = enhance(bgr, params)
            dst = _resolve_output_path(p, in_root, out_path)
            _imwrite_bgr(dst, out)
            ok_count += 1
        except Exception as e:
            print(f"[FAIL] {p}: {e}")

    print(f"Done. {ok_count}/{len(imgs)} images written to {out_path}")
    return 0 if ok_count == len(imgs) else 2


if __name__ == "__main__":
    raise SystemExit(main())
