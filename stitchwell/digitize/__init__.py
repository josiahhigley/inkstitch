# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Turn a picture into shapes which can be stitched.

This is a crude placeholder: areas of color without any knowledge about embroidery.
"""

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import Polygon

from ..artwork import Artwork, ArtShape
from ..fabrics import Fabric
from ..model import PictureSettings


def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((400, 400))
    width = width or 100.0
    scale = width / image.width
    pixels = cv2.medianBlur(np.array(image), 7)
    _error, labels, centers = cv2.kmeans(pixels.reshape(-1, 3).astype(np.float32), settings.color_count, None,
                                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(pixels.shape[:2])
    background = np.bincount(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).argmax()
    shapes = []
    for index in np.argsort(-np.bincount(labels.ravel())):
        if index == background and settings.background != "keep":
            continue
        color = "#%02x%02x%02x" % tuple(int(channel) for channel in centers[index])
        contours, hierarchy = cv2.findContours((labels == index).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for number, contour in enumerate(contours):
            if hierarchy[0][number][3] < 0 and len(contour) > 20:
                ring = (contour[:, 0] - (image.width / 2, image.height / 2)) * scale
                area = Polygon(ring).buffer(0).simplify(0.2)
                for part in getattr(area, "geoms", [area]):
                    if part.area > 4:
                        path_data = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in part.exterior.coords) + " Z"
                        shapes.append(ArtShape(color, path_data, "fill", part))
    return Artwork(width, image.height * scale, shapes)
