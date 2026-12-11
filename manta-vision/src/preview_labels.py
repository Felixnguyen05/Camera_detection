"""Turn the polygon labels you drew into visible masks, to check them.

python src/preview_labels.py --split train
python src/preview_labels.py --split val

For each image writes:
  output/label_preview/<split>/<name>_overlay.png   image + coloured masks + outlines
  output/label_preview/<split>/<name>_mask.png      black/white mask (all instances)
Nothing in dataset/ is changed.
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from vision.classes import load_classes

ROOT = Path(__file__).resolve().parents[1]
NAMES = load_classes()
_PAL = [(60, 200, 255), (255, 180, 60), (80, 220, 120), (200, 120, 255), (60, 120, 255),
        (255, 120, 200), (200, 200, 60), (120, 255, 255), (160, 160, 255)]
COLORS = {k: _PAL[k % len(_PAL)] for k in NAMES}   # BGR


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=['train', 'val'], default='train')
    p.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    p.add_argument('--out', type=Path, default=ROOT / 'output' / 'label_preview')
    args = p.parse_args()
    images = sorted(x for x in (args.dataset / 'images' / args.split).glob('*')
                    if x.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'})
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print('[SKIP] cannot read', img_path.name)
            continue
        h, w = img.shape[:2]
        label = args.dataset / 'labels' / args.split / f'{img_path.stem}.txt'
        if not label.exists():
            print(f'[NO LABEL] {img_path.name}: run annotate.py and press S')
            continue
        overlay, mask = img.copy(), np.zeros((h, w), np.uint8)
        n = 0
        for row in label.read_text(encoding='utf-8').splitlines():
            bits = row.split()
            if len(bits) < 7:
                continue
            cls = int(bits[0])
            pts = np.array(bits[1:], dtype=np.float64).reshape(-1, 2) * [w, h]
            poly = np.round(pts).astype(np.int32)
            color = COLORS.get(cls, (200, 200, 200))
            cv2.fillPoly(overlay, [poly], color)
            cv2.fillPoly(mask, [poly], 255)
            n += 1
        vis = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
        for row in label.read_text(encoding='utf-8').splitlines():
            bits = row.split()
            if len(bits) < 7:
                continue
            cls = int(bits[0])
            poly = np.round(np.array(bits[1:], dtype=np.float64).reshape(-1, 2) * [w, h]).astype(np.int32)
            cv2.polylines(vis, [poly], True, COLORS.get(cls, (200, 200, 200)), 2, cv2.LINE_AA)
            cv2.putText(vis, NAMES.get(cls, str(cls)), tuple(int(v) for v in poly.min(0)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, COLORS.get(cls, (200, 200, 200)), 2)
        cv2.putText(vis, f'{img_path.name} | instances: {n}', (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (40, 255, 40), 2)
        cv2.imwrite(str(out / f'{img_path.stem}_overlay.png'), vis)
        cv2.imwrite(str(out / f'{img_path.stem}_mask.png'), mask)
        total += n
        print(f'[OK] {img_path.name}: {n} instance(s)')
    print(f'[DONE] {len(images)} image(s), {total} instance(s) -> {out}')


if __name__ == '__main__':
    main()
