"""Bound RoboDojo capture resources across soft resets of one native task.

Upstream reset appends CameraViews, while step always reads the first num_cams.
Keep that same capture set alive instead of allocating unreachable extra views.
This does not bypass camera pose randomization in CameraManager.reset.
"""


def install_capture_reset(capture_type):
    """Install before constructing the environment, in its isolated worker only."""
    original = capture_type.reset
    if getattr(original, "_apollo_capture_reset", False):
        return

    def reset(self):
        if not self.tiled_cameras:
            original(self)
            self._apollo_capture_geometry = tuple(
                tuple((c.prim_path, tuple(c._resolution)) for c in row)
                for row in self.cameras
            )
            return
        geometry = tuple(
            tuple((c.prim_path, tuple(c._resolution)) for c in row)
            for row in self.cameras
        )
        if (
            geometry != getattr(self, "_apollo_capture_geometry", None)
            or len(self.tiled_cameras) != self.num_cams
            or len(self.tiled_render_products) != self.num_cams
            or len(self.annotator_type) != self.num_cams
        ):
            raise RuntimeError("RoboDojo capture topology changed; a new worker is required")

    reset._apollo_capture_reset = True
    capture_type.reset = reset
