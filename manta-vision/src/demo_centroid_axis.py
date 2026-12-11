"""Demo: centroid + principal axis of each labelled part, on YOUR real images.

Works today, without a trained model: the masks come from the polygons you drew
with annotate.py. The geometry is the exact function main.py uses on YOLO masks
(vision.geometry.mask_geometry), so this shows the geometry stage of the pipeline:

    image -> mask (now: your label, later: YOLO) -> centroid + principal axis -> calibration -> robot

python src/demo_centroid_axis.py --split train                 # every labelled image in the split
python src/demo_centroid_axis.py --image dataset/images/train/trainA_0004.jpeg
python src/demo_centroid_axis.py --split train --rotation-check   # + proof by known rotations

Writes to output/geometry_demo/:
  <name>_geometry.png    image + mask + centroid (red) + principal axis (magenta) + minor axis (cyan)
  <name>_geometry.json   the numbers (centre, angle, axis ratio, extents, area)
  <name>_rotation_check.png / .csv   (with --rotation-check)
Rotation check: the same mask is rotated by known angles; a correct centroid must
move exactly with the rotation and the axis angle must change by exactly that angle.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from vision.classes import load_classes
from vision.geometry import mask_geometry

ROOT = Path(__file__).resolve().parents[1]
EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}
FILL = [(48, 210, 70), (255, 180, 60), (60, 200, 60), (80, 230, 240)]   # never magenta: that is the axis
AXIS, MINOR, CENTRE = (255, 0, 255), (255, 200, 0), (0, 0, 255)

# Read the label file and convert each line into (class, polygon in pixels)
def load_polygons(label: Path, w: int, h: int):
    """YOLO-seg label -> [(class_id, Nx2 int pixel polygon)]."""
    out = []
    if not label.exists():
        return out
    for row in label.read_text(encoding='utf-8').splitlines():
        bits = row.split()
        if len(bits) < 7:
            continue
        pts = np.array(bits[1:], dtype=np.float64).reshape(-1, 2) * [w, h]
        out.append((int(bits[0]), np.round(pts).astype(np.int32)))
    return out


def polygon_mask(poly, shape):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly], 1)
    return m


def axis_points(g):
    """End points of the principal axis and the minor axis, over the part's extent."""
    cx, cy = g['center_px']
    a = np.deg2rad(g['orientation_deg'])
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    (lo, hi), (mlo, mhi) = g['axis_extent_px'], g['minor_extent_px']
    c = np.array([cx, cy])
    to = lambda p: tuple(int(round(t)) for t in p)
    return to(c + lo * u), to(c + hi * u), to(c + mlo * v), to(c + mhi * v)


def dashed(img, p, q, color, thick=2, dash=10):
    p, q = np.array(p, float), np.array(q, float)
    n = max(1, int(np.linalg.norm(q - p) // dash))
    for k in range(0, n, 2):
        a, b = p + (q - p) * k / n, p + (q - p) * min(k + 1, n) / n
        cv2.line(img, tuple(int(t) for t in a), tuple(int(t) for t in b), color, thick, cv2.LINE_AA)


def text(img, s, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

# (This part is AI)
def draw(gray, items, names, legend=True):
    """items: [(class_id, mask, geometry)]"""
    s = max(1.0, max(gray.shape) / 1300)                   # line/text scale for big frames
    t = max(1, int(round(2 * s)))
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    for i, (cls, m, g) in enumerate(items, 1):
        col = FILL[cls % len(FILL)]
        tint = out.copy()
        tint[m > 0] = col
        out = cv2.addWeighted(tint, 0.30, out, 0.70, 0)
        cv2.polylines(out, [np.array(g['outer_contour_px'], np.int32)], True, col, t, cv2.LINE_AA)
    for i, (cls, m, g) in enumerate(items, 1):
        cx, cy = g['center_px']
        c = (int(round(cx)), int(round(cy)))
        if g['orientation_deg'] is not None:
            a0, a1, b0, b1 = axis_points(g)
            cv2.line(out, a0, a1, AXIS, t + 1, cv2.LINE_AA)
            for e in (a0, a1):
                cv2.circle(out, e, 3 * t, AXIS, -1, cv2.LINE_AA)
            dashed(out, b0, b1, MINOR, t)
        r = int(9 * s)
        cv2.circle(out, c, r, CENTRE, t, cv2.LINE_AA)
        cv2.line(out, (c[0] - 2 * r, c[1]), (c[0] + 2 * r, c[1]), CENTRE, t, cv2.LINE_AA)
        cv2.line(out, (c[0], c[1] - 2 * r), (c[0], c[1] + 2 * r), CENTRE, t, cv2.LINE_AA)
        ang = 'N/A (no clear axis)' if g['orientation_deg'] is None else f"{g['orientation_deg']:.1f} deg"
        lines = [f"#{i} {names.get(cls, cls)}",
                 f"centre ({cx:.1f}, {cy:.1f}) px",
                 f"axis {ang}  ratio {g['axis_variance_ratio']:.1f}"]
        x0 = int(min(max(4, cx + 3 * r), out.shape[1] - 330 * s))
        y0 = int(min(max(30 * s, cy - 3 * r), out.shape[0] - 70 * s))
        for k, ln in enumerate(lines):
            text(out, ln, (x0, int(y0 + k * 24 * s)), 0.55 * s, (255, 255, 255))
    if legend:
        text(out, 'red = centroid   magenta = principal axis (over part length)   cyan dashed = minor axis',
             (int(10 * s), int(28 * s)), 0.55 * s, (230, 230, 230))
    return out


def rotate(img, deg, interp):
    """Rotate counter-clockwise (as displayed) by deg on an enlarged canvas; return image, 2x3 matrix."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=interp, borderValue=0), M


def rotation_check(gray, mask, angles=(0, 30, 60, 90, 120, 150)):
    """Rotate one part by known angles; compare measured vs expected centre and axis."""
    g0 = mask_geometry(mask)
    rows, tiles = [], []
    for deg in angles:
        m, M = rotate(mask, deg, cv2.INTER_NEAREST)
        im, _ = rotate(gray, deg, cv2.INTER_LINEAR)
        g = mask_geometry(m)
        exp_c = M @ np.array([*g0['center_px'], 1.0])
        c_err = float(np.hypot(*(np.array(g['center_px']) - exp_c)))
        a_err = None
        if g0['orientation_deg'] is not None and g['orientation_deg'] is not None:
            exp_a = (g0['orientation_deg'] - deg) % 180        # CCW on screen = smaller clockwise angle
            a_err = float(abs((g['orientation_deg'] - exp_a + 90) % 180 - 90))
        rows.append({'rotation_deg': deg, 'measured_axis_deg': g['orientation_deg'],
                     'expected_axis_deg': None if a_err is None else round((g0['orientation_deg'] - deg) % 180, 2),
                     'axis_error_deg': None if a_err is None else round(a_err, 3),
                     'centre_error_px': round(c_err, 3)})
        tile = draw(im, [(0, m, g)], {0: f'rotated {deg} deg'}, legend=False)
        k = 360 / max(tile.shape[:2])
        tile = cv2.resize(tile, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        canvas = np.full((360, 360, 3), 30, np.uint8)
        canvas[:tile.shape[0], :tile.shape[1]] = tile
        msg = f"rot {deg}: axis err {'-' if a_err is None else f'{a_err:.2f}'} deg, centre err {c_err:.2f} px"
        text(canvas, msg, (6, 350), 0.42, (255, 255, 255))
        tiles.append(canvas)
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.full((360, 360, 3), 30, np.uint8))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    return rows, grid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', choices=['train', 'val'], default='train')
    p.add_argument('--image', type=Path, help='one image; its label is looked up in dataset/labels/<split>/')
    p.add_argument('--label', type=Path, help='explicit label .txt for --image')
    p.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    p.add_argument('--out', type=Path, default=ROOT / 'output' / 'geometry_demo')
    p.add_argument('--rotation-check', action='store_true')
    args = p.parse_args()
    names = load_classes()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.image:
        images = [args.image]
    else:
        folder = args.dataset / 'images' / args.split
        images = sorted(x for x in folder.glob('*') if x.suffix.lower() in EXTS)
    n_parts = 0
    for img_path in images:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print('[SKIP] cannot read', img_path)
            continue
        label = args.label or (args.dataset / 'labels' / args.split / f'{img_path.stem}.txt')
        polys = load_polygons(label, gray.shape[1], gray.shape[0])
        if not polys:
            print(f'[SKIP] {img_path.name}: no polygons in {label.name if label.exists() else "missing label"}')
            continue
        items, report = [], []
        for cls, poly in polys:
            m = polygon_mask(poly, gray.shape)
            g = mask_geometry(m)
            if g is None:
                continue
            items.append((cls, m, g))
            report.append({'class_id': cls, 'name': names.get(cls, str(cls)),
                           **{k: v for k, v in g.items() if k not in ('outer_contour_px', 'holes_contours_px')}})
        cv2.imwrite(str(args.out / f'{img_path.stem}_geometry.png'), draw(gray, items, names))
        (args.out / f'{img_path.stem}_geometry.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        for i, r in enumerate(report, 1):
            ang = 'N/A' if r['orientation_deg'] is None else f"{r['orientation_deg']:.2f} deg"
            print(f"[{img_path.name} #{i}] {r['name']}: centre=({r['center_px'][0]:.1f}, {r['center_px'][1]:.1f}) px "
                  f"axis={ang} ratio={r['axis_variance_ratio']:.2f} reliable={r['axis_reliable']}")
        n_parts += len(report)
        if args.rotation_check:
            for i, (cls, m, g) in enumerate(items, 1):
                rows, grid = rotation_check(gray, m)
                stem = f'{img_path.stem}_part{i}'
                cv2.imwrite(str(args.out / f'{stem}_rotation_check.png'), grid)
                with (args.out / f'{stem}_rotation_check.csv').open('w', newline='', encoding='utf-8') as fh:
                    w = csv.DictWriter(fh, rows[0].keys())
                    w.writeheader()
                    w.writerows(rows)
                worst_a = max((r['axis_error_deg'] or 0) for r in rows)
                worst_c = max(r['centre_error_px'] for r in rows)
                print(f'   rotation check #{i}: worst axis error {worst_a:.3f} deg, worst centre error {worst_c:.2f} px')
    print(f'[DONE] {n_parts} part(s) -> {args.out}')


if __name__ == '__main__':
    main()
