import math

import numpy as np

from biobuzz.grid import Grid

# one vertical wall in the middle of a 144 in field
WALL = np.array([[71.0, 40.0, 73.0, 104.0]])


def make(inflate=12.0, cell=3.0, rects=WALL):
    return Grid(144.0, rects, cell, inflate)


def test_blocked_cells_cover_wall_and_edges():
    g = make()
    assert g.is_blocked_point([72, 72])
    assert g.is_blocked_point([72 + 10, 72])        # inside the inflation
    assert not g.is_blocked_point([72 + 16, 72])
    assert g.is_blocked_point([5, 72])              # field edge
    assert g.is_blocked_point([-1, 72])             # outside


def test_straight_line_when_clear():
    g = make()
    r = g.route([30, 20], [120, 20])
    assert len(r) == 2


def test_route_goes_round_the_wall():
    g = make()
    a, b = np.array([40.0, 72.0]), np.array([104.0, 72.0])
    assert not g.line_of_sight(a, b)
    r = g.route(a, b)
    assert np.allclose(r[0], a) and np.allclose(r[-1], b)
    assert len(r) >= 3
    for p, q in zip(r[:-1], r[1:]):
        assert g.line_of_sight(p, q)
    assert g.route_length(a, b) > 64.0
    # every corner is a real corner: outside the wall's blocked band
    for p in r[1:-1]:
        assert not g.is_blocked_point(p)


def test_string_pull_keeps_only_corners():
    g = make()
    cells = g.astar(g.to_cell([40, 72]), g.to_cell([104, 72]))
    pts = [g.centre(r, c) for r, c in cells]
    pulled = g.string_pull(pts)
    assert len(pulled) < len(pts) / 3


def test_astar_does_not_cut_between_blocked_cells():
    g = make(inflate=0.1, rects=np.zeros((0, 4)))
    g.blocked[:] = False
    # two blocked cells touching only at a corner
    g.blocked[10, 11] = True
    g.blocked[11, 10] = True
    cells = g.astar((10, 10), (11, 11))
    assert cells is not None
    for (r0, c0), (r1, c1) in zip(cells[:-1], cells[1:]):
        if r0 != r1 and c0 != c1:
            assert not g.blocked[r1, c0] and not g.blocked[r0, c1]
    assert len(cells) > 2      # the direct diagonal step is not allowed


def test_no_route_when_sealed_off():
    full = np.array([[71.0, 0.0, 73.0, 144.0]])
    g = make(rects=full)
    assert g.route([30, 72], [110, 72]) is None
    assert math.isinf(g.route_length([30, 72], [110, 72]))


def test_route_from_point_near_wall_has_no_tiny_first_segment():
    g = make()
    a, b = np.array([28.4, 60.6]), np.array([110.0, 80.0])
    r = g.route(a, b)
    assert np.hypot(*(r[1] - r[0])) > g.cell


def test_distance_map():
    g = make()
    d = g.distance_map([30, 72])
    r, c = g.to_cell([110, 72])
    assert d[r, c] > 80.0                 # has to go round
    assert math.isinf(d[g.to_cell([72, 72])])


def test_astar_finds_the_shortest_path():
    # compare with a plain Dijkstra search over the same moves
    import heapq
    rng = np.random.default_rng(5)
    g = Grid(144.0, np.array([[47.0, 52.0, 49.0, 91.0], [95.0, 52.0, 97.0, 91.0]]), 3.0, 14.0)
    free = np.argwhere(~g.blocked)

    def cost(cells):
        return sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(cells[:-1], cells[1:]))

    for _ in range(15):
        a, b = (tuple(int(q) for q in free[k]) for k in rng.integers(len(free), size=2))
        best = {a: 0.0}
        heap = [(0.0, a)]
        while heap:
            d, (r, c) = heapq.heappop(heap)
            if (r, c) == b:
                break
            if d > best[(r, c)]:
                continue
            for q, step in g._neighbours(r * g.n + c):
                rc = divmod(q, g.n)
                if d + step < best.get(rc, np.inf) - 1e-12:
                    best[rc] = d + step
                    heapq.heappush(heap, (d + step, rc))
        cells = g.astar(a, b)
        assert cells[0] == a and cells[-1] == b
        assert not any(g.blocked[r, c] for r, c in cells)
        assert np.isclose(cost(cells), best[b])
