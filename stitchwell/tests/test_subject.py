# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from pathlib import Path
from typing import Any, Callable, List, Optional

import cv2
import numpy as np
import pytest

from stitchwell import native
from stitchwell.digitize import subject
from stitchwell.digitize.faces import Face
from stitchwell.digitize.memory import Memory
from stitchwell.digitize.picture import Picture, read_picture
from stitchwell.model import PictureSettings

WIDTH = 100.0


def mug_photo() -> np.ndarray:
    """RGB, 400 x 300: a red mug with a handle in front of a blurred wall."""
    random = np.random.default_rng(4)
    wall = cv2.resize(random.normal(0, 1, (6, 8)).astype(np.float32), (400, 300), interpolation=cv2.INTER_CUBIC)
    image = np.stack([120 + 10 * wall, 135 + 10 * wall, 150 + 8 * wall], axis=2).astype(np.float32)
    cv2.ellipse(image, (270, 160), (35, 45), 0, 0, 360, (170, 40, 35), 16, cv2.LINE_AA)
    image[80:240, 130:260] = (200, 45, 40)
    image[80:240, 130:260] -= (np.linspace(0, 60, 130)[None, :, None] * (1, 0.4, 0.4)).astype(np.float32)
    cv2.ellipse(image, (195, 80), (65, 14), 0, 0, 360, (240, 225, 215), -1, cv2.LINE_AA)
    return np.clip(image + random.normal(0, 3, image.shape), 0, 255).astype(np.uint8)


def shape_of_mug() -> np.ndarray:
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[70:240, 130:300] = 255
    return mask


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    second = cv2.resize(second.astype(np.uint8), first.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    return float((first & second).sum() / (first | second).sum())


@pytest.fixture
def photo(tmp_path: Path) -> str:
    path = str(tmp_path / "mug.png")
    cv2.imwrite(path, mug_photo()[..., ::-1])
    return path


@pytest.fixture
def looks(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Which ways to look for the subject were used.  The system has no answer."""
    used: List[str] = []
    monkeypatch.setattr(subject, "_known", Memory(12))

    def system(_path: str) -> None:
        used.append("system")

    def network(view: Any, path: str, crop: Any, look: Callable = subject._look) -> Optional[np.ndarray]:
        used.append("network")
        return look(view, path, crop)

    monkeypatch.setattr(native, "subject_mask", system)
    monkeypatch.setattr(subject, "_look", network)
    return used


def find(path: str, crop: Optional[List[float]] = None, **settings: Any) -> subject.Subject:
    return subject.find(read_picture(path, WIDTH, crop), path, PictureSettings(crop=crop, **settings))


def test_system_comes_first(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native, "subject_mask", lambda _path: shape_of_mug())
    found = find(photo)
    assert found.kind == "cut"
    assert overlap(found.mask, shape_of_mug()) > 0.8
    assert looks == []


def test_network_comes_second(photo: str, looks: List[str]) -> None:
    found = find(photo)
    assert looks == ["system", "network"]
    assert found.kind == "cut"
    assert overlap(found.mask, shape_of_mug()) > 0.75
    assert not found.mask[0, 0]


def test_frame_comes_last(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without the network the photo is still stitched."""
    monkeypatch.setattr(subject, "MODEL", tmp_path / "missing.onnx")
    monkeypatch.setattr(subject, "_network", None)
    found = find(photo)
    assert looks == ["system", "network"]
    assert found.kind == "frame"
    assert found.mask[found.mask.shape[0] // 2, found.mask.shape[1] // 2] and not found.mask[0, 0]


@pytest.mark.parametrize("answer", [np.nan, np.inf])
def test_broken_answer_of_the_network(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch, answer: float) -> None:
    monkeypatch.setattr(subject, "_look_once", lambda rgb, _border: np.full(rgb.shape[:2], answer, dtype=np.float32))
    assert find(photo).kind == "frame"


def test_network_is_loaded_when_it_is_needed(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subject, "_network", None)
    found = find(photo, background="keep")
    assert found.kind == "all" and found.mask.all()
    monkeypatch.setattr(native, "subject_mask", lambda _path: shape_of_mug())
    find(photo)
    assert subject._network is None
    assert looks == []


def test_looking_is_silent(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(subject, "_network", None)
    find(photo)
    assert capfd.readouterr() == ("", "")


def test_crop(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The system sees the whole photo, but only a part of it is stitched."""
    monkeypatch.setattr(native, "subject_mask", lambda _path: shape_of_mug())
    found = find(photo, crop=[0.25, 0.1, 1.0, 0.9])
    assert found.kind == "cut"
    assert overlap(found.mask, shape_of_mug()[30:270, 100:400]) > 0.8


def test_mask_with_another_shape_is_not_used(photo: str, looks: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native, "subject_mask", lambda _path: shape_of_mug().T.copy())
    found = find(photo)
    assert looks == ["network"]
    assert overlap(found.mask, shape_of_mug()) > 0.75


@pytest.mark.parametrize("mask", [
    np.zeros((300, 400, 3), dtype=np.uint8), np.full((300, 400), 0.5, dtype=np.float32), np.zeros((0, 0), dtype=np.uint8),
    np.zeros((300, 400), dtype=np.uint8), np.full((300, 400), 255, dtype=np.uint8), np.full(1200, 255, dtype=np.uint8), None])
def test_strange_masks_of_the_system(photo: str, monkeypatch: pytest.MonkeyPatch, mask: Optional[np.ndarray]) -> None:
    monkeypatch.setattr(native, "MAC", True)
    monkeypatch.setattr(native, "_vision_mask", lambda _path: mask)
    assert native.subject_mask(photo) is None
    assert find(photo).kind == "cut"


def test_error_of_the_system(photo: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_path: str) -> np.ndarray:
        raise ValueError("Unknown format of the mask")
    monkeypatch.setattr(native, "MAC", True)
    monkeypatch.setattr(native, "_vision_mask", broken)
    assert native.subject_mask(photo) is None
    assert find(photo).kind == "cut"


def view_with(face: Optional[Face]) -> Any:
    """A gray picture with somebody in a dark shirt."""
    rgb = np.full((480, 360, 3), 200, dtype=np.uint8)
    cv2.ellipse(rgb, (180, 140), (45, 60), 0, 0, 360, (190, 140, 115), -1)
    cv2.ellipse(rgb, (180, 100), (55, 40), 0, 180, 360, (60, 40, 30), -1)
    rgb[195:, 90:270] = (40, 50, 80)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    view = subject._View(Picture(rgb=rgb, lab=lab, opaque=None, pixels_per_mm=3.6, width_mm=100, height_mm=133, kind="photo"))
    view.heads = [face] if face else []
    return view


def test_lost_head_is_repaired() -> None:
    face = Face(140, 95, 80, 100, np.array([[162, 130], [198, 130], [180, 150], [165, 170], [195, 170]], dtype=float), 0.95)
    only_body = np.zeros((480, 360), dtype=np.float32)
    only_body[200:, 90:270] = 1
    assert not subject._cut_out(view_with(None), only_body)[140, 180]
    mask = subject._cut_out(view_with(face), only_body)
    # forehead, chin, neck and shirt, but not the wall
    for y in (100, 185, 205, 400):
        assert mask[y, 180], y
    assert not mask[30, 30] and not mask[140, 330]


def test_islands_and_holes() -> None:
    view = view_with(None)
    likely = np.zeros((480, 360), dtype=np.float32)
    likely[100:400, 60:200] = 1
    # a second person, a crumb and a spot on the shirt
    likely[150:400, 260:340] = 1
    likely[20:32, 300:312] = 1
    mask = likely > 0.5
    mask[200:208, 100:108] = False
    clean = subject._cleaned(view, mask, likely)
    assert clean[300, 300] and clean[204, 104]
    assert not clean[26, 306]


def test_same_photo_as_jpeg(photo: str, looks: List[str], tmp_path: Path) -> None:
    copy = str(tmp_path / "copy.jpg")
    cv2.imwrite(copy, mug_photo()[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert overlap(find(photo).mask, find(copy).mask) > 0.97
