"""Manual multi-instance polygon segmentation annotator, zero cloud service.

python src/annotate.py --split train
  1..9: select class (key 1 = class_id 0, see config/classes.json)
  A: SAM auto-outline - drag a box around ONE object, Enter -> SAM draws the outline
     Tip for thin parts: first left-click 3-6 points ON the part, then A: they guide SAM
  T: dark part on light background - drag a box, Enter -> threshold outline
     (optional: left-click points ON the part first; all pieces they touch are kept)
  Y: bright part on dark background - same as T
  Part that is partly black and partly bare metal: use A with hint clicks on every
  section, or click the outline by hand. T/Y cannot tell bare metal from tray glare.
  Left-click: add polygon vertex | Right-click: undo vertex | Enter: commit
  S: save all labels | N: next image | P: previous | U: remove last polygon | Q: quit
  M: toggle filled-mask view
Opens at the FIRST image without a label file (use --from-start to begin at 0).
N/P/Q with unsaved changes only warns; press the same key again to discard.
On S the masks are also written to output/label_preview/<split>/<name>_mask.png
(black/white) and <name>_overlay.png (image + coloured masks) for checking.

YOLO segmentation labels represent polygons, not topological holes. Label visible
outer component boundaries accurately; internal feature masks require another task.
"""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from vision.classes import load_classes
from vision.geometry import polygons_to_line

ROOT = Path(__file__).resolve().parents[1]
CLASSES = load_classes()
_PALETTE = [(60,200,255),(255,180,60),(80,220,120),(200,120,255),(60,120,255),
            (255,120,200),(200,200,60),(120,255,255),(160,160,255)]
MASK_COLORS = {k:_PALETTE[k % len(_PALETTE)] for k in CLASSES}
_SAM = {}


def sam_outline(image, box, model_name='sam2.1_t.pt', device=None, epsilon=1.0, points=None):
    """Prompt SAM 2 with one box (+ optional positive points ON the object) -> polygon or None.

    Points help a lot for long thin parts (busbar) whose box is mostly background.
    Model is loaded once and cached. First call downloads the weights (internet)."""
    from ultralytics import SAM
    if model_name not in _SAM:
        print(f'[SAM] loading {model_name} (first time may download, please wait)...', flush=True)
        _SAM[model_name] = SAM(model_name)
    x0,y0,x1,y1 = box
    kwargs = dict(source=image, bboxes=[[x0,y0,x1,y1]], verbose=False)
    if points:
        # one object, several positive points: shape (1, K, 2) / labels (1, K)
        kwargs.update(points=[[list(map(int,p)) for p in points]], labels=[[1]*len(points)])
    if device: kwargs['device'] = device
    try:
        result = _SAM[model_name].predict(**kwargs)[0]
    except Exception as exc:
        if not points: raise
        print('[SAM] box+points not accepted by this ultralytics version, using points only:', exc)
        kwargs.pop('bboxes')
        result = _SAM[model_name].predict(**kwargs)[0]
    if result.masks is None: return None
    full = result.masks.data[0].cpu().numpy()
    h,w = image.shape[:2]
    if full.shape[:2] != (h,w):
        full = cv2.resize(full.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST)
    return mask_to_polygon(np.uint8(full>0.5), epsilon)


def threshold_outline(image, box, dark=True, epsilon=1.0, hints=None):
    """Classic segmentation inside the box: everything clearly darker (T) or
    brighter (Y) than the background, where background = the median brightness
    of the box (mostly tray). This keeps a part that is black in one place and
    mid-grey in another (busbar half under a transparent tray layer) as ONE part.
    hints = points clicked ON the part: every blob touching a hint is kept;
    without hints the largest blob is kept. Returns polygon or None."""
    x0,y0,x1,y1 = box
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5,5), 0).astype(np.int16)
    bg = int(np.median(roi))
    delta = max(25, int(0.18 * (bg if dark else 255 - bg)))
    th = np.uint8((roi < bg - delta) if dark else (roi > bg + delta)) * 255
    k = max(3, int(round(min(roi.shape) / 150)) * 2 + 1)
    ko = max(k, int(round(min(roi.shape) / 80)) * 2 + 1)                  # thin tray-edge lines are narrower than the part
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko,ko)))   # drop thin edges/noise
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((k,k), np.uint8))  # bridge small gaps
    n, lab, st, _ = cv2.connectedComponentsWithStats(th)
    if n < 2: return None
    keep = set()
    for hx, hy in (hints or []):
        lx, ly = int(hx) - x0, int(hy) - y0
        if 0 <= lx < lab.shape[1] and 0 <= ly < lab.shape[0]:
            r = lab[max(0,ly-6):ly+7, max(0,lx-6):lx+7]          # tolerate a click just off the edge
            keep.update(int(v) for v in np.unique(r) if v)
    if not keep:
        keep = {1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))}
    part = np.isin(lab, list(keep)).astype(np.uint8)
    if len(keep) > 1:                                             # join the pieces into one outline
        part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3*k,3*k), np.uint8))
    full = np.zeros(gray.shape, np.uint8)
    full[y0:y1, x0:x1] = part
    return mask_to_polygon(full, epsilon)


def mask_to_polygon(mask, epsilon=1.0):
    """Largest outer contour of a binary mask, lightly simplified."""
    contours,_ = cv2.findContours(np.uint8(mask>0)*255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours: return None
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, epsilon, True)[:,0,:]
    return c.tolist() if len(c) >= 3 else None
PREVIEW = ROOT/'output'/'label_preview'


def render_masks(image, completed, alpha=0.4):
    """Return (overlay with filled coloured masks, black/white union mask)."""
    h,w=image.shape[:2]
    colour=image.copy(); mask=np.zeros((h,w),np.uint8)
    for cls,points in completed:
        poly=np.array(points,dtype=np.int32)
        cv2.fillPoly(colour,[poly],MASK_COLORS.get(cls,(200,200,200)))
        cv2.fillPoly(mask,[poly],255)
    return cv2.addWeighted(colour,alpha,image,1-alpha,0), mask


def read_existing(label_path, width, height):
    """Load existing YOLO normalized polygons to avoid accidental label loss."""
    existing=[]
    if not label_path.exists():return existing
    for row in label_path.read_text().splitlines():
        bits=row.split()
        if not bits:continue
        try:
            klass=int(bits[0]); vals=np.array([float(v) for v in bits[1:]], dtype=np.float64)
        except ValueError:continue
        if len(vals)<6 or len(vals)%2:continue
        xy=vals.reshape(-1,2)
        pts=np.column_stack((np.rint(xy[:,0]*width),np.rint(xy[:,1]*height))).astype(int)
        existing.append((klass,pts.tolist()))
    return existing


def annotate_one(path: Path, labels: Path, first_class=0, sam_model='sam2.1_t.pt', sam_device=None, progress=''):
    """Edit one image; returns next/prev/quit action or saves on S."""
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:raise ValueError(f'Cannot open image: {path}')
    h,w=image.shape[:2]
    label_path=labels/f'{path.stem}.txt'
    completed=read_existing(label_path,w,h)
    current=[]
    selected=first_class
    show_mask=True
    dirty=False
    pending=None
    window='Polygon labeling - see console controls'
    cv2.namedWindow(window,cv2.WINDOW_NORMAL)
    def on_mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            current.append([int(x),int(y)])
        if event==cv2.EVENT_RBUTTONDOWN and current:
            current.pop()
    cv2.setMouseCallback(window,on_mouse)
    while True:
        view=render_masks(image,completed)[0] if show_mask else image.copy()
        for idx,(cls,points) in enumerate(completed):
            poly=np.array(points,dtype=np.int32)
            cv2.polylines(view,[poly],True,(20,210,20),2)
            cv2.putText(view,f'{CLASSES.get(cls,cls)} #{idx+1}',tuple(poly[0]),
                        cv2.FONT_HERSHEY_SIMPLEX,.6,(30,240,60),2)
        if current:
            cv2.polylines(view,[np.array(current,np.int32)],False,(0,220,255),2)
            for point in current:cv2.circle(view,tuple(point),3,(0,0,255),-1)
        cv2.putText(view,f'{progress} {path.name} | class {selected} {CLASSES[selected]} | polygons {len(completed)}'+(' | UNSAVED' if dirty else ''),
                    (12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
        cv2.putText(view,'1-9 class | A SAM | T dark / Y bright | Left add | Right undo | Enter commit | S save | M | N/P | U | Q',
                    (12,58),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,255,255),1)
        cv2.imshow(window,view)
        key=cv2.waitKey(30)&255
        if ord('1') <= key <= ord('9') and (key-ord('1')) in CLASSES:
            selected=key-ord('1')
        elif key==ord('a'):
            box=cv2.selectROI(window,image,fromCenter=False,showCrosshair=True)
            x,y,bw,bh=map(int,box)
            if bw>=5 and bh>=5:
                hints=list(current)
                try:
                    poly=sam_outline(image,(x,y,x+bw,y+bh),sam_model,sam_device,points=hints or None)
                except Exception as exc:
                    poly=None
                    print('[SAM ERROR]',exc)
                if poly:
                    completed.append((selected,poly)); dirty=True; current.clear()
                    print(f'[SAM] {CLASSES[selected]}: {len(poly)} points added'+(f' (used {len(hints)} hint clicks)' if hints else '')+' - CHECK it, U to undo, S to save')
                else:
                    print('[SAM] no mask - try a tighter box or click manually')
            cv2.setMouseCallback(window,on_mouse)
        elif key in (ord('t'),ord('y')):
            box=cv2.selectROI(window,image,fromCenter=False,showCrosshair=True)
            x,y,bw,bh=map(int,box)
            if bw>=5 and bh>=5:
                hints=list(current)
                poly=threshold_outline(image,(x,y,x+bw,y+bh),dark=(key==ord('t')),hints=hints or None)
                if poly:
                    completed.append((selected,poly)); dirty=True; current.clear()
                    print(f'[THRESHOLD] {CLASSES[selected]}: {"dark" if key==ord("t") else "bright"} part, {len(poly)} points - CHECK it, U to undo, S to save')
                else:
                    print('[THRESHOLD] nothing found - try the other key (T dark / Y bright) or SAM')
            cv2.setMouseCallback(window,on_mouse)
        elif key in (13,10) and len(current)>=3:
            completed.append((selected,list(current)))
            current.clear(); dirty=True
        elif key==ord('u') and completed:
            completed.pop(); dirty=True
        elif key==ord('m'):
            show_mask=not show_mask
        elif key==ord('s'):
            labels.mkdir(parents=True,exist_ok=True)
            lines=[polygons_to_line(points,h,w,klass) for klass,points in completed]
            label_path.write_text('\n'.join(lines)+'\n' if lines else '',encoding='utf-8')
            preview=PREVIEW/labels.name
            preview.mkdir(parents=True,exist_ok=True)
            over,mask=render_masks(image,completed)
            for cls,points in completed:
                cv2.polylines(over,[np.array(points,np.int32)],True,MASK_COLORS.get(cls,(200,200,200)),2)
            cv2.imwrite(str(preview/f'{path.stem}_overlay.png'),over)
            cv2.imwrite(str(preview/f'{path.stem}_mask.png'),mask)
            print(f'[SAVED] {label_path.name} | {len(lines)} instances | mask -> {preview/(path.stem+"_mask.png")}')
            dirty=False
        elif key in (ord('n'),ord('p'),ord('q'),27):
            if (dirty or current) and pending!=key:
                pending=key
                print(f'[WARN] {path.name} has UNSAVED changes. Press S to save, or {chr(key).upper() if key!=27 else "ESC"} again to discard.')
                continue
            cv2.destroyWindow(window)
            return {ord('n'):1,ord('p'):-1,ord('q'):0,27:0}[key]


def main():
    """Iterate images in chosen split; explicit S saves each image's polygons."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['train','val'],default='train')
    p.add_argument('--class-id',type=int,default=0,help='class selected when an image opens')
    p.add_argument('--sam-model',default='sam2.1_t.pt',help='sam2.1_t.pt (fast) .. sam2.1_b.pt (better)')
    p.add_argument('--sam-device',default=None,help='cpu or 0 (GPU); default auto')
    p.add_argument('--from-start',action='store_true',help='open the first image instead of the first unlabeled one')
    p.add_argument('--only-unlabeled',action='store_true',help='N/P jump only between images that have no label file yet')
    args=p.parse_args()
    if args.class_id not in CLASSES:p.error(f'--class-id must be one of {sorted(CLASSES)}')
    print('[CLASSES]',' | '.join(f'key {k+1} = {v}' for k,v in CLASSES.items()))
    folder=ROOT/'dataset'/'images'/args.split
    labels=ROOT/'dataset'/'labels'/args.split
    images=sorted([x for x in folder.glob('*') if x.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'}])
    if not images:raise SystemExit(f'No images in {folder}. Run capture_dataset.py or copy images first.')
    done=lambda: sum((labels/f'{x.stem}.txt').exists() for x in images)
    i=0
    if not args.from_start:
        todo=[k for k,x in enumerate(images) if not (labels/f'{x.stem}.txt').exists()]
        if not todo:
            print(f'[INFO] all {len(images)} images in {args.split} already have labels; starting at the first one (use P/N to review)')
        else:
            i=todo[0]
    print(f'[START] {images[i].name} ({i+1}/{len(images)}), labeled {done()}/{len(images)}')
    while True:
        step=annotate_one(images[i],labels,args.class_id,args.sam_model,args.sam_device,
                          progress=f'[{i+1}/{len(images)} | labeled {done()}]')
        if step==0:break
        j=i+step
        if args.only_unlabeled:
            while 0<=j<len(images) and (labels/f'{images[j].stem}.txt').exists():
                j+=step
        if j>=len(images):
            print(f'[END] last image reached. labeled {done()}/{len(images)}');break
        if j<0:
            print('[INFO] no earlier image to go back to');j=i
        i=j
    missing=[x.name for x in images if not (labels/f'{x.stem}.txt').exists()]
    print(f'[SUMMARY] {args.split}: labeled {len(images)-len(missing)}/{len(images)}'
          +(f' | not labeled yet: {", ".join(missing[:10])}{" ..." if len(missing)>10 else ""}' if missing else ''))

if __name__=='__main__':main()
