from typing import TYPE_CHECKING, Annotated

import numpy as np
from magicclass import MagicTemplate, magicclass, vfield
from magicgui.widgets import FloatRangeSlider

if TYPE_CHECKING:
    from cylindra.widgets import CylindraMainWidget


@magicclass(record=False)
class TomogramPlaneClip(MagicTemplate):
    def __init__(self, ui: "CylindraMainWidget"):
        self._ui = ui
        self._normal = np.zeros(3)
        self._center = np.zeros(3)

    def __post_init__(self):
        self["x"].enabled = False

    @property
    def layer(self):
        return self._ui._reserved_layers.image

    x = vfield(tuple[float, float], widget_type=FloatRangeSlider)

    @x.connect
    def _update_x(self):
        xmin, xmax = self.x
        xmin_plane = self.layer.experimental_clipping_planes[0]
        xmax_plane = self.layer.experimental_clipping_planes[1]
        xmin_plane.position = self._center + self._normal * xmin
        xmax_plane.position = self._center + self._normal * xmax

    def build_plane_clip(
        self,
        width: Annotated[float, {"label": "Width (nm)"}] = 400,
    ):
        """Build a plane clip based on the selected points.

        Put at least three points in "Drawing Layer" to define a plane. Clipping planes
        will be created parallel to the defined plane.
        """
        points = self._ui._reserved_layers.work.data
        if points.shape[0] < 3:
            raise ValueError("Insufficient points to build a plane.")

        # Fit a plane to the points using SVD
        centroid = np.mean(points, axis=0)
        _, _, vh = np.linalg.svd(points - centroid)
        normal = vh[2, :]

        self._normal = normal
        self._center = centroid

        self._ui._reserved_layers.image.experimental_clipping_planes = [
            {
                "position": tuple(centroid),
                "normal": tuple(normal),
                "enabled": True,
            },
            {
                "position": tuple(centroid),
                "normal": tuple(-normal),
                "enabled": True,
            },
        ]

        self["x"].enabled = True
        self["x"].range = (-width / 2, width / 2)
        self.x = -width / 2, width / 2
        self._ui._reserved_layers.work.data = None

    def remove_plane_clip(self):
        self._ui._reserved_layers.image.experimental_clipping_planes = []
        self["x"].enabled = False
