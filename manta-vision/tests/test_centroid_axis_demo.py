"""Centroid / principal axis against KNOWN ground truth + the demo's rotation check."""
import sys
from pathlib import Path
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vision.geometry import mask_geometry
from demo_centroid_axis import rotation_check, load_polygons, polygon_mask


def bar(cx, cy, length, width, deg_clockwise, shape=(600, 800)):
    """Filled rectangle whose long side points at deg_clockwise (image y down)."""
    m = np.zeros(shape, np.uint8)
    box = cv2.boxPoints(((cx, cy), (length, width), deg_clockwise))
    cv2.fillPoly(m, [np.round(box).astype(np.int32)], 1)
    return m


class TestGroundTruth(unittest.TestCase):
    def test_rectangle_centre_and_angle(self):
        for deg in (0, 17, 45, 90, 133, 170):
            g = mask_geometry(bar(400, 300, 300, 60, deg))
            self.assertLess(np.hypot(g['center_px'][0] - 400, g['center_px'][1] - 300), 0.6)
            err = abs((g['orientation_deg'] - deg + 90) % 180 - 90)
            self.assertLess(err, 0.5, f'angle {deg}: got {g["orientation_deg"]}')
            lo, hi = g['axis_extent_px']
            self.assertLess(abs((hi - lo) - 300), 4)            # axis drawn over the real length

    def test_known_centroid_of_asymmetric_shape(self):
        m = np.zeros((400, 600), np.uint8)
        m[100:140, 100:400] = 1                                 # 300 x 40 bar, centre (249.5, 119.5)
        m[140:240, 360:400] = 1                                 # 40 x 100 leg, centre (379.5, 189.5)
        a1, a2 = 300 * 40, 40 * 100
        cx = (a1 * 249.5 + a2 * 379.5) / (a1 + a2)
        cy = (a1 * 119.5 + a2 * 189.5) / (a1 + a2)
        g = mask_geometry(m)
        self.assertAlmostEqual(g['center_px'][0], cx, delta=0.01)
        self.assertAlmostEqual(g['center_px'][1], cy, delta=0.01)

    def test_round_part_has_no_axis(self):
        m = np.zeros((300, 300), np.uint8)
        cv2.circle(m, (150, 150), 80, 1, -1)
        g = mask_geometry(m)
        self.assertFalse(g['axis_reliable'])
        self.assertIsNone(g['orientation_deg'])


class TestRotationCheck(unittest.TestCase):
    def test_s_shape_rotates_exactly(self):
        m = np.zeros((500, 700), np.uint8)
        pts = np.array([[80, 250], [250, 250], [250, 150], [400, 150], [400, 320], [620, 320]])
        cv2.polylines(m, [pts], False, 1, 24)
        gray = np.where(m > 0, 40, 200).astype(np.uint8)
        rows, grid = rotation_check(gray, m)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r['axis_error_deg'] < 0.3 for r in rows))
        self.assertTrue(all(r['centre_error_px'] < 0.5 for r in rows))
        self.assertEqual(grid.ndim, 3)

    def test_label_round_trip(self):
        tmp = ROOT / 'output' / '_test_label.txt'
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text('2 0.1 0.1 0.5 0.1 0.5 0.3 0.1 0.3\n', encoding='utf-8')
        polys = load_polygons(tmp, 1000, 500)
        tmp.unlink()
        self.assertEqual(polys[0][0], 2)
        g = mask_geometry(polygon_mask(polys[0][1], (500, 1000)))
        self.assertLess(np.hypot(g['center_px'][0] - 300, g['center_px'][1] - 100), 1.0)
        self.assertLess(abs((g['orientation_deg'] + 90) % 180 - 90), 0.5)   # horizontal


if __name__ == '__main__':
    unittest.main()
