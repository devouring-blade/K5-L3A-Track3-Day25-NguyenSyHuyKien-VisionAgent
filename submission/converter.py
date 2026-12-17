"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Hai hằng số dưới đây lấy theo KẾT QUẢ đo trong convention_probe.json
(inferred_scale / inferred_order — giả thuyết có mean IoU cao nhất trên 3 ảnh probe).
"""

# Kết quả thăm dò trên endpoint Qwen3-VL (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"  # "norm1000" | "relative01" | "absolute_pixels"
INFERRED_ORDER = "xyxy"      # "xyxy" | "yxyx"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if raw_box is None or len(raw_box) != 4:
        raise ValueError(f"raw_box phải có đúng 4 số, nhận {raw_box!r}")
    a, b, c, d = (float(v) for v in raw_box)
    if INFERRED_ORDER == "yxyx":
        x1, y1, x2, y2 = b, a, d, c
    else:
        x1, y1, x2, y2 = a, b, c, d
    if INFERRED_SCALE == "relative01":
        sx = sy = 1000.0
    elif INFERRED_SCALE == "absolute_pixels":
        sx, sy = 1000.0 / float(img_w), 1000.0 / float(img_h)
    else:
        sx = sy = 1.0
    x1, x2 = sorted((x1 * sx, x2 * sx))
    y1, y2 = sorted((y1 * sy, y2 * sy))

    def clip(v):
        return round(min(1000.0, max(0.0, v)), 1)

    return [clip(x1), clip(y1), clip(x2), clip(y2)]
