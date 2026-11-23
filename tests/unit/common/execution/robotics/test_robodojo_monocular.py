import numpy as np

from alphaapollo.domains.robotics.runtime.backends.robodojo.monocular import gripper_scale

K = [[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]]
# Camera at z=1 looking straight down (optical z = -world z).
EXT = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.0], [0, 0, 0, 1]]


def test_gripper_points_fix_the_scale_of_a_predicted_depth_map():
    truth = np.full((80, 100), 1.0)
    grippers = [[0.1, 0.05, 0.4], [-0.1, -0.05, 0.3]]  # 0.6 m and 0.7 m from the camera
    for x, y, z in grippers:
        u, v = int(round(100 * x / (1 - z) + 50)), int(round(-100 * y / (1 - z) + 40))
        truth[v - 3 : v + 4, u - 3 : u + 4] = 1 - z
    scale = gripper_scale(truth * 1.25, K, EXT, grippers)
    assert abs(scale - 0.8) < 1e-9


def test_no_visible_gripper_gives_no_scale():
    behind = [[0.0, 0.0, 1.5]]  # above the camera
    outside = [[5.0, 0.0, 0.4]]  # projects outside the image
    assert gripper_scale(np.ones((80, 100)), K, EXT, behind + outside) is None
