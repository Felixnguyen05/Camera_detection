# Guide: capture images with the Manta camera and run the centroid + principal-axis demo

This guide goes end to end: set up the Python environment, capture component images with the Allied Vision Manta G-125B, label them, and run the demo that shows each component's **position (centroid)**, **principal axis** and **rotation angle**.

The demo **does not need a trained YOLO model**: masks are built from the labels you draw, then go through the exact geometry function that `main.py` uses at run time.

```
Manta camera → raw image → draw labels (polygons) → mask → centroid + principal axis + angle → result image + JSON
```

Run every command below in **PowerShell**, inside the project folder `manta-vision`.

---

## 0. Requirements

| Item | Notes |
|---|---|
| Windows 10/11 | |
| Python 3 (64-bit) | Use a Python version supported by your Vimba X SDK |
| Allied Vision **Vimba X SDK** | Installed, including the GigE driver for the network card connected to the camera |
| Manta G-125B camera | Connected over Ethernet and visible in Vimba X Viewer |
| Project code | Folder `manta-vision` with all updates copied in (see section 1) |

Key folders:

```
manta-vision/
├─ config/classes.json        class list (Busbar, Pyro, Contactor, Sensor)
├─ dataset/
│  ├─ images/train/           training images
│  ├─ images/val/             validation / test images
│  ├─ labels/train/           label .txt files (created when you label)
│  └─ labels/val/
├─ src/
│  ├─ capture_dataset.py      capture images from the camera
│  ├─ annotate.py             draw labels
│  ├─ preview_labels.py       review the drawn masks
│  ├─ audit_dataset.py        check the dataset
│  └─ demo_centroid_axis.py   centroid + principal-axis DEMO
└─ output/                    results
```

---

## 1. Check that the code has all updates

These files must exist in `src\`:

```powershell
dir src\demo_centroid_axis.py, src\annotate.py, src\preview_labels.py, src\remap_labels.py, src\vision\classes.py
```

If any is missing, copy the updates again in **this order** (each later one overwrites the earlier one):

1. `update_busbar_SAM.zip`
2. `annotate.py` (the version with `--only-unlabeled`)
3. `update_centroid_axis_demo.zip`
4. `update_classes_4.zip`

---

## 2. Create the Python environment (venv) — once

### 2.1 Open PowerShell in the project folder

```powershell
cd "C:\Users\Nguyen Hieu\Documents\Smart Solution Semester\Camera_Unit_test\manta-vision"
```

### 2.2 Create the venv

```powershell
py -3.13 -m venv .venv
```

If Python 3.13 is not installed, use the version you have, e.g. `py -3.12 -m venv .venv`. List installed versions with `py -0`.

### 2.3 Activate the venv

```powershell
.\.venv\Scripts\Activate.ps1
```

The prompt now starts with `(.venv)`. **Activate it again every time you open a new PowerShell.**

If you get *"running scripts is disabled on this system"*, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 2.4 Install the libraries

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2.5 Install VmbPy (the camera's Python library)

VmbPy ships with the Vimba X SDK and usually **cannot** be installed from `requirements.txt`. Find the `.whl` file in the Vimba X install folder, usually:

```
C:\Program Files\Allied Vision\Vimba X\api\python\
```

Then install it (replace the file name with the one on your machine):

```powershell
python -m pip install "C:\Program Files\Allied Vision\Vimba X\api\python\vmbpy-<version>.whl"
```

### 2.6 Verify

```powershell
python -c "import cv2, numpy, ultralytics; print('OpenCV', cv2.__version__, '| Ultralytics', ultralytics.__version__)"
python -c "import vmbpy; print('VmbPy OK')"
```

Both commands must print without errors. If `import vmbpy` fails, recheck step 2.5 and the venv's Python version.

---

## 3. Capture images with the camera

### 3.1 Prepare

- **Close Vimba X Viewer.** Two programs cannot use the camera at the same time.
- Place the components under the camera, with the lighting you will use in production.

### 3.2 Start the capture tool

Images for **testing / the demo** go into the `val` split:

```powershell
python src/capture_dataset.py --split val --session valC --exposure-us 5000
```

Images for **training** go into the `train` split:

```powershell
python src/capture_dataset.py --split train --session trainC --exposure-us 5000
```

| Option | Meaning |
|---|---|
| `--split` | `train` or `val`: images are saved to `dataset\images\<split>\` |
| `--session` | Name of the capture session, used as the file-name prefix. **No `_` in it**, and **different** for train and val |
| `--exposure-us` | Exposure time in microseconds. Too dark → increase (8000); glare → decrease (3000) |
| `--interval` | Time between automatic captures, default 1.5 s |

### 3.3 Keys in the camera window

| Key | Action |
|---|---|
| **S** | Capture and save one image |
| **A** | Toggle automatic capture |
| **Q** | Quit |

Images are saved as `valC_<timestamp>_0001.png`: raw frames, with no text or drawings on them.

### 3.4 Capture tips

- **Move and rotate the components a little** between shots; near-identical images add nothing.
- Include: each type on its own, **several components at once**, components **touching each other**, and a few **empty-table** images.
- Check that metal surfaces are not blown out by glare.

---

## 4. Label the images

```powershell
python src/annotate.py --split val --only-unlabeled
```

`--only-unlabeled` opens only images without a label yet. **Click the image window once** before pressing keys.

### 4.1 Select the class

| Key | Class |
|---|---|
| **1** | Busbar (default) |
| **2** | Pyro |
| **3** | Contactor |
| **4** | Sensor |

### 4.2 Three ways to outline a part

| Method | Steps | Use when |
|---|---|---|
| **T** (dark part) | **T** → drag a box tightly around **one** part → **Enter** | Dark part on a light background (black busbar) |
| **SAM** | Click 5–8 points on the part → **A** → drag a box → **Enter** | Difficult or multi-coloured parts |
| **Manual** | Left-click points along the outer edge → **Enter** | When the other two fail |

**Y** works like **T** but for a **bright** part on a dark background. The first time you press **A**, SAM is downloaded (internet needed).

### 4.3 Other keys

| Key | Action |
|---|---|
| Right-click | Remove the last point |
| **U** | Remove the last polygon |
| **M** | Toggle the colour overlay |
| **S** | **Save** the labels |
| **N** / **P** | Next / previous image |
| **Q** | Quit |

### 4.4 Sequence for each image

```
select class → outline → check (wrong? press U) → repeat for the next part → S → N
```

- **One polygon per component**; never outline several parts together.
- Image with no components: press **S**, then **N** (creates an empty label).
- N/P/Q **do not save**; with unsaved changes you get a warning — press **S**, or press the same key again to discard.

---

## 5. Check the labels

```powershell
python src/preview_labels.py --split val
python src/audit_dataset.py
```

- Look at the images in `output\label_preview\val\`: the coloured area must cover each part fully and exactly.
- The audit must report `[AUDIT] 0 issue(s)`.

---

## 6. Run the centroid + principal-axis demo

```powershell
python src/demo_centroid_axis.py --split val --rotation-check
```

Or for a single image:

```powershell
python src/demo_centroid_axis.py --split val --image dataset/images/val/<image_name>.png --rotation-check
```

### 6.1 Console output

```
[valC_..._0001.png #1] Busbar: centre=(523.4, 195.7) px axis=177.62 deg ratio=7.43 reliable=True
   rotation check #1: worst axis error 0.010 deg, worst centre error 0.10 px
```

| Value | Meaning |
|---|---|
| `centre` | **Position**: centroid (x, y) of the part, in pixels |
| `axis` | **Rotation angle** of the principal axis, 0–180°, measured clockwise from horizontal |
| `ratio` | Length versus width; below 1.2 the part is nearly round and the angle is not reliable (`N/A`) |
| `reliable` | Whether the angle can be trusted |
| `rotation check` | Error when the part is rotated by known angles; small means the computation is correct |

### 6.2 Output files in `output\geometry_demo\`

| File | Content |
|---|---|
| `<name>_geometry.png` | Original image + mask (green) + **centroid (red)** + **principal axis (magenta)** + minor axis (cyan, dashed) + values |
| `<name>_geometry.json` | The numbers: centroid, angle, axis ratio, extent along the axes, area |
| `<name>_partN_rotation_check.png` | Grid of 6 rotations (0–150°), each with its error |
| `<name>_partN_rotation_check.csv` | Table of measured angle, expected angle and errors |

### 6.3 Reading the results

- The angle is only 0–180°: it is the **direction of the axis**, without telling which end is which.
- For curved parts such as a busbar, **the centroid can lie on the edge of or outside the metal**. It is a position reference, not a grasp point.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `running scripts is disabled` when activating the venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: vmbpy` | Reinstall the VmbPy wheel (section 2.5) inside the active venv |
| Camera does not open / not found | Close Vimba X Viewer; check the cable and GigE driver; open it once in Viewer, then close Viewer |
| Image too dark / glare | Change `--exposure-us` |
| `invalid class` in the audit | Labels use the old class ids → `python src/remap_labels.py --map 2:0 --apply` |
| `Session name overlap` in the audit | Train and val use the same session name → use different names (e.g. `trainC` / `valC`) |
| Demo prints `[SKIP] ... no polygons` | The image has no label yet, or S was not pressed |
| Keys do nothing in the window | Click the image window once so it receives key presses |

---

## 8. Once a YOLO model is trained

When you have `models\best.pt`, you no longer need to label images to test them — the model creates the masks:

```powershell
python src/main.py --image dataset/images/val/<image_name>.png --weights models/best.pt --imgsz 960
python src/main.py --camera --weights models/best.pt --exposure-us 5000 --imgsz 960 --confidence 0.35
```

The centroid, axis and angle are computed by the same function as in the demo.
