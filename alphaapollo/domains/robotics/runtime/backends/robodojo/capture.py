"""Bound RoboDojo capture resources across soft resets of one native task.

Upstream reset appends CameraViews, while step always reads the first num_cams.
Keep that same capture set alive instead of allocating unreachable extra views.
This does not bypass camera pose randomization in CameraManager.reset.
"""


def install_capture_reset(capture_type, *, enable_depth=False, enable_calibration=False):
    """Install before constructing the environment, in its isolated worker only."""
    original = capture_type.reset
    if getattr(original, "_apollo_capture_reset", False):
        return

    def reset(self):
        if not self.tiled_cameras:
            if enable_depth:
                from omegaconf import open_dict

                # Configure the same tiled products used for the planner's RGB.
                for name in self.camera_names[0]:
                    annotators = self.config.annotator.get(name, self.config.annotator.common)
                    with open_dict(annotators):
                        annotators.metric_depth = {"type": "depth", "device": "cpu"}
            original(self)
            if enable_depth or enable_calibration:
                import omni.replicator.core as rep

                self._apollo_projection = []
                for product in self.tiled_render_products:
                    reader = rep.AnnotatorRegistry.get_annotator("CameraParams")
                    self._apollo_projection.append(reader)
                    reader.attach(product.path)
            self._apollo_capture_geometry = tuple(
                tuple((c.prim_path, tuple(c._resolution)) for c in row) for row in self.cameras
            )
            return
        geometry = tuple(
            tuple((c.prim_path, tuple(c._resolution)) for c in row) for row in self.cameras
        )
        if (
            geometry != getattr(self, "_apollo_capture_geometry", None)
            or len(self.tiled_cameras) != self.num_cams
            or len(self.tiled_render_products) != self.num_cams
            or len(self.annotator_type) != self.num_cams
        ):
            raise RuntimeError("RoboDojo capture topology changed; a new worker is required")

    if enable_depth or enable_calibration:
        original_destroy = capture_type.destroy

        def destroy(self):
            try:
                for reader in getattr(self, "_apollo_projection", ()):
                    reader.detach()
            finally:
                self._apollo_projection = []
                original_destroy(self)

        capture_type.destroy = destroy

    reset._apollo_capture_reset = True
    capture_type.reset = reset
