"""Bound RoboDojo capture resources across soft resets of one native task.

Pre-v1.1 upstream reset appended CameraViews while step always read the first
``num_cams``. RoboDojo v1.1 added ``_can_reuse_tiled_cameras()`` to reuse views
natively while refreshing ``cameras``/``camera_names`` from ``camera_manager``.
This wrapper keeps the same capture set alive across both versions, fails closed
if capture topology changes, and owns optional depth/calibration annotators.
"""


def _refresh_camera_refs(capture):
    manager = getattr(capture, "camera_manager", None)
    if manager is None:
        return
    if hasattr(manager, "cameras"):
        capture.cameras = manager.cameras
    if hasattr(manager, "camera_names"):
        capture.camera_names = manager.camera_names


def _capture_geometry(capture):
    return tuple(tuple((c.prim_path, tuple(c._resolution)) for c in row) for row in capture.cameras)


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
            self._apollo_capture_geometry = _capture_geometry(self)
            return
        _refresh_camera_refs(self)
        geometry = _capture_geometry(self)
        if (
            geometry != getattr(self, "_apollo_capture_geometry", None)
            or len(self.tiled_cameras) != self.num_cams
            or len(self.tiled_render_products) != self.num_cams
            or len(self.annotator_type) != self.num_cams
        ):
            raise RuntimeError("RoboDojo capture topology changed; a new worker is required")
        # Delegate to RoboDojo v1.1 native reuse when available so upstream
        # refreshes any internal camera references without reallocating views.
        can_reuse = getattr(self, "_can_reuse_tiled_cameras", None)
        if callable(can_reuse) and can_reuse():
            original(self)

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
