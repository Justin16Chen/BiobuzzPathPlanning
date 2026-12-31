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
        self._nb: dict = {}            # cell -> its free neighbours
        self._rows = None              # self.blocked as plain lists, built on first use

    def rows(self) -> list:
        """The blocked array as nested lists: much faster than numpy for the
        one-cell-at-a-time lookups in A* and line_of_sight. Do not change
        `blocked` after the first search."""
        if self._rows is None:
            self._rows = self.blocked.tolist()
        return self._rows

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
        ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
        size = self.size
        if min(ax, ay, bx, by) < 0.0 or max(ax, ay, bx, by) > size:
            return False
        rows, cell, top = self.rows(), self.cell, self.n - 1
        dx, dy = bx - ax, by - ay
        samples = max(2, int(math.hypot(dx, dy) / (cell * 0.5)))
        for i in range(samples + 1):
            f = i / samples
            c = int((ax + dx * f) / cell)
            r = int((ay + dy * f) / cell)
            if rows[r if r < top else top][c if c < top else top]:
                return False
        return True

    # ---- A* ----------------------------------------------------------------
    def warm_up(self) -> None:
        """Find every free cell's neighbours now instead of during the first plan."""
        for r, c in self._free_cells.tolist():
            self._neighbours(r * self.n + c)

    def _neighbours(self, i: int) -> list:
        """Free neighbours of cell number i (= row * n + column) as (cell, cost),
        without cutting a corner between two blocked cells. Kept once found."""
        nb = self._nb.get(i)
        if nb is None:
            n, blocked = self.n, self.rows()
            r, c = divmod(i, n)
            nb = []
            for dr, dc, cost in _DIRS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n and 0 <= nc < n) or blocked[nr][nc]:
                    continue
                if dr != 0 and dc != 0 and (blocked[nr][c] or blocked[r][nc]):
                    continue
                nb.append((nr * n + nc, cost))
            self._nb[i] = nb
        return nb

    def astar(self, start_cell: tuple[int, int], goal_cell: tuple[int, int]):
        """List of cells from start to goal, or None if there is no route."""
        n = self.n
        blocked = self.rows()
        sr, sc = start_cell
        gr, gc = goal_cell
        if blocked[sr][sc] or blocked[gr][gc]:
            return None
        start, goal = sr * n + sc, gr * n + gc
        g = {start: 0.0}
        parent: dict[int, int] = {}
        closed = set()
        push, pop = heapq.heappush, heapq.heappop
        neighbours, known = self._neighbours, self._nb
        # Many cells tie on a grid. Weighting the distance left a hair above 1
        # makes the tied cell nearest the goal go first, which explores far
        # fewer cells (and cannot lengthen the path by more than 0.0001%).
        weight, diag = 1.000001, SQRT2 - 2.0
        open_heap = [(0.0, start)]
        while open_heap:
            _, i = pop(open_heap)
            if i in closed:
                continue
            if i == goal:
                cells = [i]
                while cells[-1] != start:
                    cells.append(parent[cells[-1]])
                return [divmod(q, n) for q in reversed(cells)]
            closed.add(i)
            gcur = g[i]
            for q, cost in known.get(i) or neighbours(i):
                ng = gcur + cost
                if ng < g.get(q, math.inf) - 1e-9:
                    g[q] = ng
                    parent[q] = i
                    r, c = divmod(q, n)
                    dr, dc = abs(r - gr), abs(c - gc)
                    h = dr + dc + diag * (dr if dr < dc else dc)   # octile distance
                    push(open_heap, (ng + weight * h, q))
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
        back = self._route_cache.get((*cb, *ca))
        if key not in self._route_cache and back is not None:
            self._route_cache[key] = (back[0][::-1], back[1][::-1])   # same path the other way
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
