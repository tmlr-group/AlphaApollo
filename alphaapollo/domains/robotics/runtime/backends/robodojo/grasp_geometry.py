"""Pinned X5 pad geometry and the approach policy qualified by component probes."""

from alphaapollo.domains.robotics.runtime.grasp_geometry import ParallelJawGraspGeometry

X5_GRASP_GEOMETRY = ParallelJawGraspGeometry(
    profile_id="dual_arx_x5.parallel_jaw.v1",
    arm_names=("left", "right"),
    camera="fixed_camera",
    tool_point_local_m=(0.1493, 0, -0.00085),
    approach_axis_local=(1, 0, 0),
    jaw_axis_local=(0, 1, 0),
    up_world=(0, 0, 1),
    preferred_forward_world=(0, 1, 0),
    approach_angles_deg=(55, 80),
    span_limits_m=(0.004, 0.076),
    planning_opening_m=0.08,
    gripper_steps=12,
    opening_clearance_m=0.008,
    pregrasp_clearance_m=0.065,
    test_lift_m=0.05,
    position_tolerance_m=0.008,
    max_edge_tilt_deg=45,
    empty_jaw_gap_m=0.003,
    empty_min_width_m=0.012,
    stationary_tolerance_m=0.003,
)
