"""Occupancy grid, A* and corner finding.

Adapted from the FRC Pathfinder (A* on an 8-connected grid, then string pulling
to find corners), without the corridor logic. Differences:
  * diagonal moves may not cut between two blocked cells,
  * no simplify pass after string pulling (it could remove a corner and leave a
    chord through a wall),
  * routes are cached per pair of cells because the planner asks for the same
    legs many times.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
_DIRS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]


class Grid:
    def __init__(self, field_size: float, wall_rects: np.ndarray, cell: float, inflate: float):
        """wall_rects: (n, 4) xmin, ymin, xmax, ymax. A cell is blocked when its
        centre is within `inflate` of a wall or of the field edge."""
        self.size = float(field_size)
        self.cell = float(cell)
        self.inflate = float(inflate)
        self.n = int(math.ceil(self.size / self.cell))
        centres = (np.arange(self.n) + 0.5) * self.cell
        cx, cy = np.meshgrid(centres, centres)  # [row = y][col = x]
        blocked = ((cx < inflate) | (cx > self.size - inflate)
                   | (cy < inflate) | (cy > self.size - inflate))
        for xmin, ymin, xmax, ymax in np.asarray(wall_rects, dtype=float).reshape(-1, 4):
            dx = np.maximum(np.maximum(xmin - cx, cx - xmax), 0.0)
            dy = np.maximum(np.maximum(ymin - cy, cy - ymax), 0.0)
            blocked |= (dx * dx + dy * dy) < inflate * inflate
        self.blocked = blocked
        self._route_cache: dict = {}   # (cell a, cell b) -> corner points of the A* path
        self._point_cache: dict = {}   # (point a, point b) -> finished route
        self._free_cells = np.argwhere(~blocked)

    # ---- cell helpers ----------------------------------------------------
    def to_cell(self, p) -> tuple[int, int]:
        c = min(max(int(p[0] / self.cell), 0), self.n - 1)
        r = min(max(int(p[1] / self.cell), 0), self.n - 1)
        return r, c

    def centre(self, r: int, c: int) -> np.ndarray:
        return np.array([(c + 0.5) * self.cell, (r + 0.5) * self.cell])

    def is_blocked_point(self, p) -> bool:
        if not (0.0 <= p[0] <= self.size and 0.0 <= p[1] <= self.size):
            return True
        r, c = self.to_cell(p)
        return bool(self.blocked[r, c])

    def points_blocked(self, pts: np.ndarray) -> np.ndarray:
        """Vectorised blocked test for an (n, 2) array of points."""
        pts = np.asarray(pts, dtype=float)
        outside = ((pts[:, 0] < 0) | (pts[:, 0] > self.size)
                   | (pts[:, 1] < 0) | (pts[:, 1] > self.size))
        c = np.clip((pts[:, 0] / self.cell).astype(int), 0, self.n - 1)
        r = np.clip((pts[:, 1] / self.cell).astype(int), 0, self.n - 1)
        return outside | self.blocked[r, c]

    def nearest_free(self, r: int, c: int) -> tuple[int, int]:
        if not self.blocked[r, c]:
            return r, c
        if len(self._free_cells) == 0:
            raise RuntimeError("grid has no free cells; reduce wall_margin or grid_size")
        d = (self._free_cells[:, 0] - r) ** 2 + (self._free_cells[:, 1] - c) ** 2
        rr, cc = self._free_cells[int(np.argmin(d))]
        return int(rr), int(cc)

    # ---- line of sight ---------------------------------------------------
    def line_of_sight(self, a, b) -> bool:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        dist = float(np.hypot(*(b - a)))
        samples = max(2, int(dist / (self.cell * 0.5)))
        t = (np.arange(samples + 1) / samples)[:, None]
        pts = a + (b - a) * t
        if (pts.min() < 0.0) or (pts.max() > self.size):
            return False
        idx = (pts / self.cell).astype(int)
        np.minimum(idx, self.n - 1, out=idx)
        return not bool(self.blocked[idx[:, 1], idx[:, 0]].any())

    # ---- A* ----------------------------------------------------------------
    def astar(self, start_cell: tuple[int, int], goal_cell: tuple[int, int]):
        """List of cells from start to goal, or None if there is no route."""
        n = self.n
        blocked = self.blocked
        sr, sc = start_cell
        gr, gc = goal_cell
        if blocked[sr, sc] or blocked[gr, gc]:
            return None
        g = {(sr, sc): 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        closed = set()

        def h(r, c):
            dr, dc = abs(r - gr), abs(c - gc)
            return (dr + dc) + (SQRT2 - 2.0) * min(dr, dc)  # octile distance

        open_heap = [(h(sr, sc), 0.0, sr, sc)]
        while open_heap:
            _, gcur, r, c = heapq.heappop(open_heap)
            if (r, c) in closed:
                continue
            if (r, c) == (gr, gc):
                cells = [(r, c)]
                while cells[-1] != (sr, sc):
                    cells.append(parent[cells[-1]])
                cells.reverse()
                return cells
            closed.add((r, c))
            for dr, dc, cost in _DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n and 0 <= nc < n) or blocked[nr, nc]:
                    continue
                # no cutting a corner between two blocked cells
                if dr != 0 and dc != 0 and (blocked[r + dr, c] or blocked[r, c + dc]):
                    continue
                ng = gcur + cost
                if ng < g.get((nr, nc), math.inf):
                    g[(nr, nc)] = ng
                    parent[(nr, nc)] = (r, c)
                    heapq.heappush(open_heap, (ng + h(nr, nc), ng, nr, nc))
        return None

    def string_pull(self, pts: list[np.ndarray]) -> list[np.ndarray]:
        """Keep only the corners: walk from an anchor and, when a point is no
        longer in line of sight, the previous point becomes a corner and the
        new anchor."""
        if len(pts) < 3:
            return list(pts)
        out = [pts[0]]
        anchor = 0
        for i in range(2, len(pts)):
            if not self.line_of_sight(pts[anchor], pts[i]):
                out.append(pts[i - 1])
                anchor = i - 1
        out.append(pts[-1])
        return out

    # ---- routes ------------------------------------------------------------
    def route(self, a, b) -> list[np.ndarray] | None:
        """Points [a, corner..., b] for a collision-free polyline, or None.

        A straight line is used when it is clear. Otherwise A* runs between the
        cells of a and b (snapped to the nearest free cell) and string pulling
        reduces the result to corner points.
        """
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        key2 = (round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2), round(float(b[1]), 2))
        hit = self._point_cache.get(key2, 0)
        if hit != 0:
            return hit
        out = self._route_uncached(a, b)
        if len(self._point_cache) > 100000:
            self._point_cache.clear()
        self._point_cache[key2] = out
        return out

    def _route_uncached(self, a: np.ndarray, b: np.ndarray):
        if self.line_of_sight(a, b):
            return [a, b]
        ca = self.nearest_free(*self.to_cell(a))
        cb = self.nearest_free(*self.to_cell(b))
        key = (*ca, *cb)
        if key not in self._route_cache:
            cells = self.astar(ca, cb)
            if cells is None:
                self._route_cache[key] = None
            else:
                # Corners of the cell path, found once and reused for every pair
                # of points that falls in these two cells. The centres of the
                # start and goal cells themselves are left out: the real points
                # replace them.
                centres = [self.centre(r, c) for r, c in cells]
                self._route_cache[key] = (centres, self.string_pull(centres)[1:-1])
        cached = self._route_cache[key]
        if cached is None:
            return None
        centres, corners = cached
        pts = self.string_pull([a] + corners + [b])
        # The corners were found from the cell centres, so from the real points
        # a segment can just clip a blocked cell. If the ends are in free space
        # and that happens, redo the pull from the full cell path.
        if not (self.is_blocked_point(a) or self.is_blocked_point(b)):
            if not all(self.line_of_sight(p, q) for p, q in zip(pts[:-1], pts[1:])):
                pts = self.string_pull([a] + centres[1:-1] + [b])
        return pts

    def route_length(self, a, b) -> float:
        """Length of route(a, b); inf if there is none."""
        pts = self.route(a, b)
        if pts is None:
            return math.inf
        return float(sum(np.hypot(*(q - p)) for p, q in zip(pts[:-1], pts[1:])))

    def distance_map(self, start) -> np.ndarray:
        """Shortest grid distance (inches) from `start` to every cell; inf where
        unreachable. Only used by the viewer's travel-time overlay."""
        n = self.n
        dist = np.full((n, n), math.inf)
        sr, sc = self.nearest_free(*self.to_cell(start))
        dist[sr, sc] = 0.0
        heap = [(0.0, sr, sc)]
        while heap:
            d, r, c = heapq.heappop(heap)
            if d > dist[r, c]:
                continue
            for dr, dc, cost in _DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n and 0 <= nc < n) or self.blocked[nr, nc]:
                    continue
                if dr != 0 and dc != 0 and (self.blocked[r + dr, c] or self.blocked[r, c + dc]):
                    continue
                nd = d + cost * self.cell
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    heapq.heappush(heap, (nd, nr, nc))
        return dist
