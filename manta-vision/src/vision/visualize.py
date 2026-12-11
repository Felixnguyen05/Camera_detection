"""Draw actual mask edges rather than rotated rectangles."""
import cv2
import numpy as np
from .geometry import gray_to_bgr


def render(image, detections, masks, inference_ms=0):
    """Overlay semitransparent masks, outer borders, centroid, PCA axis and class."""
    out = gray_to_bgr(image)
    palette = [(48, 210, 70), (255, 180, 60), (200, 80, 255), (80, 230, 240)]
    for i, (d, m) in enumerate(zip(detections, masks)):
        color = palette[d['class_id'] % len(palette)]
        fg = m.astype(bool)
        if np.any(fg):
            overlay = np.array(color, dtype=np.uint8)
            out[fg] = (out[fg].astype(np.float32) * .76 + overlay.astype(np.float32) * .24).astype(np.uint8)
        outer = np.array(d['outer_contour_px'], dtype=np.int32).reshape(-1, 1, 2)
        if len(outer) >= 3:
            cv2.polylines(out, [outer], True, color, 2, cv2.LINE_AA)
        for hole in d['holes_contours_px']:
            if len(hole) > 2:
                cv2.polylines(out, [np.array(hole, dtype=np.int32)], True, (255, 255, 0), 1)
        x, y = map(int, map(round, d['center_px']))
        cv2.circle(out, (x, y), 5, (0, 0, 255), -1)
        theta = d.get('orientation_deg')
        if theta is not None:
            # PCA axis has 180-degree ambiguity, show a two-ended line.
            # Drawn over the part's real length (axis_extent_px), not a fixed 55 px.
            a = np.deg2rad(theta)
            ux, uy = np.cos(a), np.sin(a)
            lo, hi = d.get('axis_extent_px') or (-55, 55)
            start = (int(round(d['center_px'][0] + lo * ux)), int(round(d['center_px'][1] + lo * uy)))
            end = (int(round(d['center_px'][0] + hi * ux)), int(round(d['center_px'][1] + hi * uy)))
            cv2.line(out, start, end, (255, 0, 255), 2, cv2.LINE_AA)
        label = f"{d['name']} #{i+1} {d['confidence']:.2f} angle={theta if theta is not None else 'N/A'}"
        bx = max(4, int(d['bbox_xyxy_px'][0]))
        by = max(48, int(d['bbox_xyxy_px'][1]) - 8)
        cv2.putText(out, label, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
        r = d.get('robot')
        if r:
            txt = f"X={r['x_mm']:.1f} Y={r['y_mm']:.1f} mm"
            if r.get('tcp_rz_deg') is not None:
                txt += f" Rz={r['tcp_rz_deg']:.1f}"
            if r.get('grip_width_mm') is not None:
                txt += f" w={r['grip_width_mm']:.1f}mm"
            cv2.putText(out, txt, (bx, by + 20), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
            if theta is not None:
                # Finger closing direction (perpendicular to long axis) in image.
                a = np.deg2rad(theta + 90)
                fx, fy = 35 * np.cos(a), 35 * np.sin(a)
                cv2.line(out, (int(x - fx), int(y - fy)), (int(x + fx), int(y + fy)), (0, 200, 255), 2)
                for sgn in (-1, 1):
                    cv2.circle(out, (int(x + sgn * fx), int(y + sgn * fy)), 5, (0, 200, 255), -1)
    cv2.putText(out, f'Instances: {len(detections)} | YOLO {inference_ms:.1f} ms | Q quit | S snapshot',
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (40, 255, 40), 2, cv2.LINE_AA)
    return out
