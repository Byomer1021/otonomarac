"""Cizim: ekranda ne gorunuyor, ne gorunmuyor."""

import numpy as np

from perception.detection import Detection
from perception.visualize import RISK_COLORS, draw_detections


def car(box, **more):
    return Detection(xyxy=box, conf=0.8, cls_id=2, **more)


def test_uyari_etiketi_baska_etiketin_altinda_kalmaz():
    """Ornek klipte oluyordu: 42 metredeki aracin etiketi onumuzdekinin suresini kapatiyordu."""
    risky = car((100, 120, 260, 240), track_id=4, distance_m=6.0, ttc=2.2, risk="uyari")
    far = car((120, 118, 150, 132), track_id=32, distance_m=42.0)
    alone, both = np.zeros((300, 400, 3), np.uint8), np.zeros((300, 400, 3), np.uint8)
    draw_detections(alone, [risky])
    draw_detections(both, [risky, far])
    label = np.all(alone == RISK_COLORS["uyari"], axis=2)
    assert label.sum() > 500
    assert np.all(both[label] == RISK_COLORS["uyari"])
