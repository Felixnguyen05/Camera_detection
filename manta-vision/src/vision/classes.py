"""Single source of truth for class ids/names: config/classes.json.

To add/rename a class edit ONLY that file (ids must be 0..N-1, no gaps), then
re-train. annotate.py, sam assist, audit_dataset.py and train.py all read it.
"""
from __future__ import annotations
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / 'config' / 'classes.json'


def load_classes(path: Path = CONFIG) -> dict[int, str]:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    names = {int(c['class_id']): str(c['name']) for c in data['classes']}
    if sorted(names) != list(range(len(names))):
        raise ValueError(f'class_id values in {path} must be 0..{len(names) - 1} without gaps')
    if len(names) > 9:
        raise ValueError('annotate.py keys 1-9 support at most 9 classes')
    return names
