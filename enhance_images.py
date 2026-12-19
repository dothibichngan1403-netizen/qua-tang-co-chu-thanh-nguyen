#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
enhance_images.py
Tự động khử mờ, cân bằng tương phản cục bộ (CLAHE), làm nét biên nhẹ (Unsharp Mask)
và nâng độ phân giải 2x bằng Lanczos cho các ảnh có chiều rộng < 1000px.
"""

import os
import sys
import subprocess

def ensure_packages():
    missing = []
    for mod, pkg in [("PIL", "pillow"), ("cv2", "opencv-python-headless"), ("numpy", "numpy")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Đang tự động cài đặt: {', '.join(missing)} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageOps

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(SCRIPT_DIR, "assets", "images")
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def read_image_unicode(path: str):
    """Đọc ảnh an toàn với đường dẫn tiếng Việt UTF-8 trên Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def write_jpeg_unicode(path: str, img_bgr, quality: int = 92):
    """Ghi ảnh JPEG chất lượng cao an toàn với đường dẫn tiếng Việt."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Không thể mã hóa ảnh: {path}")
    buf.tofile(path)


def enhance_photo(img_bgr):
    h, w = img_bgr.shape[:2]
    upscaled = False

    # 1. Nâng độ phân giải 2x bằng Lanczos nếu chiều rộng < 1000px
    if w < 1000:
        new_w, new_h = w * 2, h * 2
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        # Làm mịn viền nhẹ giúp hạn chế răng cưa / vỡ hạt
        img_bgr = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=22, sigmaSpace=22)
        upscaled = True

    # 2. Khử nhiễu hạt nhẹ (giữ chi tiết khuôn mặt, không bệt da)
    denoised = cv2.fastNlMeansDenoisingColored(
        img_bgr, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=21
    )

    # 3. Cân bằng tương phản cục bộ dịu (CLAHE) trên kênh sáng L (LAB)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    # Pha trộn dịu 55% CLAHE + 45% gốc để xóa lớp sương mờ tự nhiên
    l_blend = cv2.addWeighted(l_clahe, 0.55, l_ch, 0.45, 0)
    lab_enhanced = cv2.merge((l_blend, a_ch, b_ch))
    contrast_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 4. Tăng độ sắc nét biên vừa phải (Unsharp Mask)
    gaussian = cv2.GaussianBlur(contrast_bgr, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(contrast_bgr, 1.42, gaussian, -0.42, 0)

    # 5. Nhích nhẹ độ tươi ấm tự nhiên (không gắt màu da)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened, (w, h), (sharpened.shape[1], sharpened.shape[0]), upscaled


def main():
    if not os.path.isdir(IMAGES_DIR):
        print(f"Không tìm thấy thư mục ảnh: {IMAGES_DIR}")
        sys.exit(1)

    files = sorted(
        f for f in os.listdir(IMAGES_DIR)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
    )
    if not files:
        print("Không có ảnh nào trong assets/images/ để xử lý.")
        return

    print(f"Bắt đầu làm nét {len(files)} ảnh trong: {IMAGES_DIR}")
    for fname in files:
        fpath = os.path.join(IMAGES_DIR, fname)
        # Sửa hướng xoay EXIF bằng Pillow trước nếu cần
        try:
            with Image.open(fpath) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            img_bgr = read_image_unicode(fpath)

        if img_bgr is None:
            print(f"  [BỎ QUA] Không đọc được: {fname}")
            continue

        out_bgr, (ow, oh), (nw, nh), upscaled = enhance_photo(img_bgr)
        # Lưu ra đúng định dạng JPEG (giữ nguyên tên file nếu là .jpg/.jpeg)
        stem, ext = os.path.splitext(fname)
        out_path = os.path.join(IMAGES_DIR, fname)
        if ext.lower() in {".jpg", ".jpeg"}:
            write_jpeg_unicode(out_path, out_bgr, quality=92)
        elif ext.lower() == ".png":
            ok, buf = cv2.imencode(".png", out_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            if ok:
                buf.tofile(out_path)
        else:
            ok, buf = cv2.imencode(".webp", out_bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 92])
            if ok:
                buf.tofile(out_path)

        tag = " [UPSCALE 2x Lanczos]" if upscaled else ""
        size_kb = os.path.getsize(out_path) / 1024
        print(f"  [OK] {fname}: {ow}x{oh} -> {nw}x{nh}{tag} ({size_kb:.0f} KB)")

    print("Hoàn tất tối ưu & làm nét toàn bộ ảnh!")


if __name__ == "__main__":
    main()
