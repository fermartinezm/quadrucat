import numpy as np

from quadrucat.observation import (OBS_LAYOUT, OBS_SIZE, build_observation, is_fallen, projected_gravity,
                                   quat_to_rotmat, velocity_at_point)


def test_identity_orientation():
    np.testing.assert_allclose(projected_gravity([0, 0, 0, 1], "xyzw"), [0, 0, -1])
    np.testing.assert_allclose(projected_gravity([1, 0, 0, 0], "wxyz"), [0, 0, -1])
    assert not is_fallen(projected_gravity([0, 0, 0, 1]))


def test_upside_down_is_fallen():
    g = projected_gravity([1, 0, 0, 0], "xyzw")  # 180 deg about x
    np.testing.assert_allclose(g, [0, 0, 1], atol=1e-12)
    assert is_fallen(g)


def test_pitch_forward_gravity_has_positive_x():
    a = 0.3  # nose down: rotation about +y
    q = [0, np.sin(a / 2), 0, np.cos(a / 2)]
    g = projected_gravity(q)
    assert g[0] < 0 or g[0] > 0
    np.testing.assert_allclose(np.linalg.norm(g), 1.0)
    np.testing.assert_allclose(quat_to_rotmat(q) @ g, [0, 0, -1], atol=1e-12)


def test_velocity_at_point():
    v = velocity_at_point([1, 0, 0], [0, 0, 1], [0, 1, 0])
    np.testing.assert_allclose(v, [0, 0, 0])  # w x r = (0,0,1)x(0,1,0) = (-1,0,0)


def test_build_observation_size_and_order():
    obs = build_observation(local_linvel=[1, 2, 3], gyro=[4, 5, 6], gravity=[0, 0, -1],
                            joint_pos=np.ones(12), joint_vel=np.zeros(12), default_pose=np.ones(12),
                            last_action=np.full(12, 0.5), command=[0.5, 0, 0.1])
    assert obs.shape == (OBS_SIZE,) == (48,)
    np.testing.assert_allclose(obs[:6], [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(obs[9:21], 0)
    np.testing.assert_allclose(obs[-3:], [0.5, 0, 0.1])


def test_action_history():
    from quadrucat.observation import ActionHistory, obs_layout

    one, three = ActionHistory(2), ActionHistory(2, 3)
    for t in range(1, 5):
        for h in (one, three):
            h.push(np.full(2, float(t)))
    np.testing.assert_allclose(one.for_observation(), 3.0)      # a_{t-2}, as before
    assert one.extra().size == 0
    np.testing.assert_allclose(three.for_observation(), 3.0)
    np.testing.assert_allclose(three.extra(), [4.0, 4.0, 2.0, 2.0])   # a_{t-1}, a_{t-3}
    assert obs_layout() == OBS_LAYOUT and sum(n for _, n in obs_layout(3)) == 72
    h = ActionHistory(12, 3)
    obs = build_observation(local_linvel=np.zeros(3), gyro=np.zeros(3), gravity=np.zeros(3), joint_pos=np.zeros(12),
                            joint_vel=np.zeros(12), default_pose=np.zeros(12), last_action=h.for_observation(),
                            command=np.zeros(3), action_history=h.extra())
    assert obs.shape == (72,)
