"""Metric depth and optical calibration from the same single-slot tiled RGB capture."""

import numpy as np
from scipy.spatial.transform import Rotation

from alphaapollo.domains.robotics.runtime.backends.robodojo.observation import CAMERAS


def depth_frames(env, vision):
    capture = env.capture_manager
    manager = env.camera_manager
    # Core reports points in world; named-arm commands use environment_origin.
    # The supported single-slot evaluation has coincident origins.
    if not np.allclose(env.env_origins[0].cpu().numpy(), 0, atol=1e-7):
        return {}
    frames = {}
    for i, name in enumerate(manager.camera_names[0]):
        public = CAMERAS.get("cam_high" if name == "cam_head" else name)
        if public is None or name not in vision:
            continue
        height, width = vision[name]["color"].shape[:2]
        depth = None
        if "depth" in vision[name]:
            depth = np.asarray(vision[name]["depth"])
            if depth.shape == (height, width, 1):
                depth = depth[..., 0]
            if depth.shape != (height, width):
                continue
        params = capture._apollo_projection[i].get_data()
        if tuple(params.get("renderProductResolution", ())) != (
            width,
            height,
        ):
            continue
        matrix = np.asarray(params.get("cameraProjection", []))
        if params.get("cameraModel") != "pinhole" or matrix.size != 16:
            continue
        matrix = matrix.reshape(4, 4)
        # A perspective projection can carry principal point offsets at [2,0:2].
        # Skew or an oblique projection requires a different unprojection model.
        zero_terms = (matrix[0, 1:], matrix[1, [0, 2, 3]], matrix[3, [0, 1, 3]])
        if (
            not np.isfinite(matrix).all()
            or not np.allclose(np.concatenate(zero_terms), 0, atol=1e-8)
            or not np.isclose(matrix[2, 3], -1)
            or min(matrix[0, 0], matrix[1, 1]) <= 0
        ):
            continue
        # USD row-vector NDC to upright integer pixel centres.
        intrinsics = [
            [width * matrix[0, 0] / 2, 0, width * (1 - matrix[2, 0]) / 2 - 0.5],
            [0, height * matrix[1, 1] / 2, height * (1 + matrix[2, 1]) / 2 - 0.5],
            [0, 0, 1],
        ]
        position, wxyz = manager.cameras[0][i].get_world_pose(camera_axes="ros")
        optical = np.eye(4)
        optical[:3, :3] = Rotation.from_quat(np.roll(np.asarray(wxyz), -1)).as_matrix()
        optical[:3, 3] = np.asarray(position)
        frames[public] = (
            depth,
            dict(width=width, height=height, intrinsics=intrinsics, extrinsics=optical.tolist()),
        )
    return frames


def tabletop_objects(
    depth, calibration, *, min_height_m=0.003, max_height_m=0.12, min_pixels=30, max_objects=32
):
    """Segment surfaces standing on the dominant horizontal plane of one depth view.

    Uses only the public metric depth and calibration of the current frame: no
    simulator object state. Each connected region above the support plane is
    reported with its pixel footprint and measured world extent. Regions are
    surfaces, not identified objects; touching or stacked things merge. Anything
    taller than ``max_height_m`` (a raised arm, a tall stack) is left out, which
    also keeps an object beside a gripper from merging with it.
    """
    from scipy import ndimage

    depth = np.asarray(depth, dtype=np.float64)
    height, width = depth.shape
    intrinsics = np.asarray(calibration["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(calibration["extrinsics"], dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() < 100:
        return {"error": "no usable metric depth in this view"}
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    z = np.where(valid, depth, 0.0)
    optical = np.stack(
        [
            (u - intrinsics[0, 2]) / intrinsics[0, 0] * z,
            (v - intrinsics[1, 2]) / intrinsics[1, 1] * z,
            z,
        ],
        axis=-1,
    )
    world = optical @ extrinsics[:3, :3].T + extrinsics[:3, 3]
    world_z = world[..., 2]
    # The support plane is the most populated 2 mm height slab in view.
    samples = world_z[valid]
    low, high = np.percentile(samples, [1, 99])
    if high - low < 0.004:
        return {"error": "the view shows a single flat surface"}
    counts, edges = np.histogram(samples, bins=max(8, int((high - low) / 0.002)), range=(low, high))
    peak = int(np.argmax(counts))
    slab = samples[(samples >= edges[peak] - 0.002) & (samples <= edges[peak + 1] + 0.002)]
    plane_z = float(np.median(slab))
    above = world_z - plane_z
    mask = valid & (above > min_height_m) & (above < max_height_m)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    _join_across_thin_occluders(labels, valid & (above >= max_height_m), world, width)
    regions = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        member = labels[box] == index
        pixels = int(member.sum())
        if pixels < min_pixels:
            continue
        rows, cols = np.nonzero(member)
        rows, cols = rows + box[0].start, cols + box[1].start
        points = world[rows, cols]
        heights = above[rows, cols]
        centre = points[:, :2].mean(axis=0)
        top = float(np.percentile(heights, 95))
        # An oblique view also sees the side facing the camera, which pulls the mean
        # of all points towards the camera by centimetres on tall round objects.
        # The crown (points near the top) sits over the object's own axis.
        crown = heights >= 0.7 * top
        top_centre = points[crown, :2].mean(axis=0) if crown.sum() >= 5 else centre
        offsets = points[:, :2] - centre
        covariance = offsets.T @ offsets / max(len(offsets) - 1, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        major = eigenvectors[:, 1]
        along = offsets @ major
        across = offsets @ eigenvectors[:, 0]
        length = float(np.percentile(along, 98) - np.percentile(along, 2))
        breadth = float(np.percentile(across, 98) - np.percentile(across, 2))
        on_top = _resting_on_top(
            member, rows, cols, points, heights, centre, plane_z, min_pixels=max(8, min_pixels // 3)
        )
        regions.append(
            dict(
                pixel=[int(round(cols.mean())), int(round(rows.mean()))],
                bbox=[int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
                pixels=pixels,
                # A low base carrying something taller keeps its own footprint centre.
                centre_xyz=[
                    *(float(v) for v in (centre if on_top else top_centre)),
                    plane_z + top,
                ],
                height_m=top,
                length_m=length,
                width_m=breadth,
                long_axis_yaw_rad=float(np.arctan2(major[1], major[0])),
                **({"on_top": on_top} if on_top else {}),
                touches_image_edge=bool(
                    cols.min() == 0
                    or rows.min() == 0
                    or cols.max() == width - 1
                    or rows.max() == height - 1
                ),
            )
        )
    regions.sort(key=lambda item: -item["pixels"])
    regions = sorted(regions[:max_objects], key=lambda item: (item["pixel"][0], item["pixel"][1]))
    for number, region in enumerate(regions, start=1):
        region["id"] = number
    return dict(
        support_plane_z_m=plane_z,
        image_size=dict(width=width, height=height),
        regions=regions,
        regions_found=count,
    )


# Parts of one object seen on both sides of a thin occluder in front of it (a gripper
# finger at its reset pose cut a T1 pepper in two) are joined when together they stay
# this short; two whole objects side by side are longer.
_JOINED_MAX_LENGTH_M = 0.08


def _join_across_thin_occluders(labels, occluder, world, width):
    """Relabel regions connected only through a thin strip of too-tall pixels as one."""

    from scipy import ndimage

    # Thin: removed by an opening about 1/32 of the image wide (a 15 px finger at
    # 640 px stays thin, a raised arm or a tall stack does not).
    side = max(3, width // 32)
    thin = occluder & ~ndimage.binary_opening(occluder, structure=np.ones((side, side), dtype=bool))
    bridged, count = ndimage.label((labels > 0) | thin, structure=np.ones((3, 3), dtype=bool))
    for component in range(1, count + 1):
        inside = bridged == component
        parts = np.unique(labels[inside & (labels > 0)])
        if len(parts) < 2:
            continue
        points = world[np.isin(labels, parts)][:, :2]
        offsets = points - points.mean(axis=0)
        major = np.linalg.eigh(offsets.T @ offsets)[1][:, 1]
        along = offsets @ major
        if np.percentile(along, 98) - np.percentile(along, 2) <= _JOINED_MAX_LENGTH_M:
            labels[np.isin(labels, parts[1:])] = parts[0]


def _resting_on_top(member, rows, cols, points, heights, centre, plane_z, *, min_pixels):
    """Find things resting on a low, flat region (an object on a pad or mat).

    A thin support and what lies on it form one connected surface. When most of a
    region is a low plateau, the clearly higher pixels are reported separately, with
    their offset from the region's footprint centre, so a placement can be checked.
    """
    from scipy import ndimage

    base = float(np.percentile(heights, 20))
    if base > 0.012:
        return []
    upper = heights > base + 0.006
    if upper.sum() < min_pixels or upper.mean() > 0.7:
        return []
    grid = np.zeros(member.shape, dtype=bool)
    grid[rows - rows.min(), cols - cols.min()] = upper
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    found = []
    for index in range(1, count + 1):
        part = labels[rows - rows.min(), cols - cols.min()] == index
        if part.sum() < min_pixels:
            continue
        xy = points[part, :2]
        middle = xy.mean(axis=0)
        offsets = xy - middle
        covariance = offsets.T @ offsets / max(len(offsets) - 1, 1)
        _, vectors = np.linalg.eigh(covariance)
        along, across = offsets @ vectors[:, 1], offsets @ vectors[:, 0]
        found.append(
            dict(
                centre_xyz=[
                    float(middle[0]),
                    float(middle[1]),
                    plane_z + float(np.percentile(heights[part], 95)),
                ],
                offset_xy_m=[float(middle[0] - centre[0]), float(middle[1] - centre[1])],
                length_m=float(np.percentile(along, 98) - np.percentile(along, 2)),
                width_m=float(np.percentile(across, 98) - np.percentile(across, 2)),
                height_above_support_m=float(np.percentile(heights[part], 95) - base),
                long_axis_yaw_rad=float(np.arctan2(vectors[1, 1], vectors[0, 1])),
            )
        )
    return found
