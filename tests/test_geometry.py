import math

import numpy as np
import pytest

from biobuzz import geometry as geo

HL, HW = 9.0, 9.0
LIMIT = math.radians(60)


def test_wrap():
    assert float(geo.wrap(3 * math.pi / 2)) == pytest.approx(-math.pi / 2)
    assert float(geo.wrap(-3 * math.pi / 2)) == pytest.approx(math.pi / 2)


def test_bezier_ends_and_derivative():
    b = geo.Bezier(np.array([0.0, 0.0]), np.array([10.0, 0.0]), np.array([20.0, 10.0]), np.array([30.0, 10.0]))
    assert np.allclose(b.point(0.0), [0, 0])
    assert np.allclose(b.point(1.0), [30, 10])
    t, h = 0.37, 1e-5
    numeric = (b.point(t + h) - b.point(t - h)) / (2 * h)
    assert np.allclose(b.deriv(t), numeric, atol=1e-4)
    numeric2 = (b.deriv(t + h) - b.deriv(t - h)) / (2 * h)
    assert np.allclose(b.deriv2(t), numeric2, atol=1e-3)


def test_robot_corners_front_faces_heading():
    c = geo.robot_corners(np.array([0.0, 0.0]), math.pi / 2, 18, 18)
    # front-left and front-right are the first two corners; heading is +y
    assert c[0][1] == pytest.approx(9) and c[1][1] == pytest.approx(9)


def test_circle_rect_overlap():
    assert geo.circle_rect_overlap(11.0, 0.0, HL, HW, 2.5)
    assert not geo.circle_rect_overlap(12.0, 0.0, HL, HW, 2.5)
    assert not geo.circle_rect_overlap(11.0, 11.0, HL, HW, 2.5)   # past the corner


def test_head_on_ball_is_collected():
    assert geo.classify_contact(11.0, 0.0, -30.0, 0.0, HL, HW, LIMIT) == "collect"


def test_side_and_back_are_knocks():
    assert geo.classify_contact(0.0, 11.0, 0.0, -30.0, HL, HW, LIMIT) == "knock"
    assert geo.classify_contact(-11.0, 0.0, 30.0, 0.0, HL, HW, LIMIT) == "knock"


def test_pure_strafe_into_front_ball_is_a_knock():
    # ball on the front face but the robot is sliding sideways past it
    assert geo.classify_contact(11.0, 0.0, 0.0, 30.0, HL, HW, LIMIT) == "knock"


@pytest.mark.parametrize("deg,expected", [(0, "collect"), (45, "collect"), (59, "collect"),
                                           (61, "knock"), (90, "knock")])
def test_intake_angle_threshold(deg, expected):
    a = math.radians(deg)
    assert geo.classify_contact(11.0, 0.0, -30 * math.cos(a), 30 * math.sin(a), HL, HW, LIMIT) == expected


def test_front_corner_is_a_knock():
    assert geo.classify_contact(10.0, 10.0, -30.0, 0.0, HL, HW, LIMIT) == "knock"


def test_contact_normal():
    assert np.allclose(geo.contact_normal(11.0, 0.0, HL, HW), [1, 0])
    assert np.allclose(geo.contact_normal(0.0, -11.0, HL, HW), [0, -1])


def test_edge_margin_narrows_the_front_face():
    # 8 in off centre is on the 9 in half-width face, but not with a 2 in margin
    assert geo.classify_contact(11.0, 8.0, -30.0, 0.0, HL, HW, LIMIT) == "collect"
    assert geo.classify_contact(11.0, 8.0, -30.0, 0.0, HL, HW, LIMIT, edge_margin=2.0) == "knock"
    assert geo.classify_contact(11.0, 6.5, -30.0, 0.0, HL, HW, LIMIT, edge_margin=2.0) == "collect"


def test_bezier_sample_matches_the_formulas():
    c = geo.Bezier(*(np.array(q, dtype=float) for q in ((0, 0), (10, 30), (40, -5), (60, 20))))
    t = np.linspace(0, 1, 18)
    pts, d1, d2 = c.sample(17)
    assert np.allclose(pts, c.point(t)) and np.allclose(d1, c.deriv(t)) and np.allclose(d2, c.deriv2(t))
