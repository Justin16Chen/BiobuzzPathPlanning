# BioBuzz ball collection planner

A path planner for a mecanum robot that collects up to four balls and then
drives to a target within a time limit, plus a small Python simulation for
testing and tuning it. Only path planning is simulated: the planner is told
exactly where every ball is.

Positions in the JSON, the viewer and the exported path are measured from the
**centre of the field**: x right, y up, edges at ±72 in.

Units are inches and seconds, except `speed_table`, `accel_table` and
`max_ball_speed` in the JSON, which are in m/s and m/s². Angles are degrees in the JSON. Exported target
speeds are in in/s.

## Running it

Needs Python 3.10+, numpy, matplotlib and pytest.

```bash
cd ~/robotics/biobuzz_ball_collection
python3 -m biobuzz.viewer config/default.json                 # animated viewer
python3 -m biobuzz.batch config/default.json --runs 50 --compare-greedy
python3 -m pytest -q                                          # tests
```

Viewer keys: `space` pause, `right` / `left` step forwards / backwards (`shift` for 10 steps), `r` back to the start of the run (keeps ball edits), `shift+r` restart from the JSON, `b` randomize ball positions, `l` reload the JSON
and replan the current moment, `t` refinement on/off, `g` refinement grid, `m` travel-time map,
`e` write the current plan to `plan_export.json`. With
`show_bar_graph` on, click a row in the candidate chart to draw that candidate on the field.

Mouse on the field: drag a ball to move it, hold `v` and drag a ball to set its
velocity arrow, left click empty space to add a
ball, right click a ball to remove it. The robot replans at once. `r` puts the robot back at its start and keeps the edits, `shift+r` restores
the layout from the JSON. `inputs.txt` lists every input in full.

Without a window:

```bash
python3 -m biobuzz.viewer config/default.json --save frame.png --grid grid.png --at 2.0
```

Parameter sweep (pixel grid of a metric over two parameters):

```bash
python3 -m biobuzz.batch config/default.json --runs 20 --sweep planner.commit_distance=12:36:4 planner.confidence_length=10:80:4 --metric balls --out sweep.png
```

Metrics: `balls`, `deadline`, `time`, `knocks`, `plan_ms`.

## How the planner works

1. **Predict the balls.** Each ball rolls with constant deceleration and bounces
   off the field edges and walls.
2. **Coarse search.** Every order of up to (capacity - held) balls is scored
   with a cheap time estimate. Moving balls are aimed at their intercept point.
3. **Full evaluation** of the best few orders of each length, longest first:
   - a route between pickups (straight, or A* plus corner finding if a wall is
     in the way),
   - cubic Bezier curves through the pickups,
   - a speed profile from the robot limits,
   - a walk along the timed path to see what the robot body touches.
4. **Rejection.** An order is dropped if the body hits a wall, if it misses or
   knocks a ball it wanted, or if it reaches the target after the max time.
5. **Refinement** of the top orders: per ball, a halving step search over the
   approach direction, the curve handle length and the heading offset.
6. **Ranking** by confidence sum (in steps of `confidence_resolution`), then by
   total time. Going straight to the target is always a candidate and is used
   when nothing else fits.

Contact rules, shared by the planner and the sim:

- A ball is **collected** if it first touches the front face while coming in
  within `intake_angle_deg` of straight-on, and the robot is not full.
- Any other touch is a **knock**. The planner drops a knocked ball from the rest
  of that plan. It first tries to curve round the ball, accepting up to
  `max_detour_time` extra seconds.
- In the sim a knocked ball bounces away and keeps rolling. From the next
  pickup on it is planned for as an ordinary moving ball again.

Replanning: the sim plans at the start and then only when a ball is picked up
(also a ball it was not aiming at). In between it drives the plan it has, even if
a ball turns out to be somewhere else. Moving, adding or removing a ball by hand
replans too. Set `replan_only_on_pickup` to false in the `sim` section to also
replan every `replan_period` and after every knock.

If a replan happens within `commit_distance` of the ball it is driving at (centre to centre),
the
current leg is frozen and only what follows is replanned. The order only
changes if the new one beats the old by `switch_margin_time`.

## Output format

`Plan.export()` (key `e` in the viewer) writes a list of cubic Bezier curves.
Each has four control points, `velocity_targets` and `heading_targets_deg`, both
lists of `[t, value]` with `t` the Bezier parameter, spaced about
`target_spacing` inches apart. Keep that at 2 in or less: with wider spacing a robot
that interpolates between the targets drifts from the checked path and can clip a wall.

The speed target at the start of a path from rest is 0, so a follower that only
interpolates targets will not move off. It needs a minimum speed or its own
acceleration ramp.

## Files

| file | what it holds |
|---|---|
| `config/default.json` | every parameter |
| `biobuzz/config.py` | JSON loading |
| `biobuzz/geometry.py` | Bezier curves, robot rectangle, contact classification |
| `biobuzz/grid.py` | occupancy grid, A*, corner finding (adapted from the FRC Pathfinder, no corridors) |
| `biobuzz/ballmodel.py` | rolling and bouncing balls, confidence |
| `biobuzz/profile.py` | speed profile and time along a path |
| `biobuzz/planner.py` | the planner |
| `biobuzz/sim.py` | the simulation loop |
| `biobuzz/viewer.py` | viewer and cost views |
| `biobuzz/batch.py` | batch runs, greedy comparison, sweeps |

## Main parameters

**field**: `size`, and `walls` as `{x, y, length, thickness, orientation}` with
(x, y) the centre and orientation `"x"` or `"y"` for the long axis.

**robot**

| name | meaning |
|---|---|
| `speed_table` | max speed (m/s) vs dot(travel direction, direction from centre to collector); 1 forward, 0 strafe, -1 reverse; linearly interpolated |
| `accel_table` | max acceleration (m/s²) vs the same dot product; shared by speeding up, braking and cornering |
| `max_spin_deg_s` | spin rate in place; translation speed shrinks by `spin rate / max_spin` |
| `spin_accel_deg_s2` | angular acceleration |
| `intake_angle_deg` | largest angle between travel direction and heading that still collects |
| `capacity` | balls it can hold |

**scenario**: `start`, `target`, `max_time`, `held`, and either an explicit
`balls` list of `{x, y, vx, vy}` or `random` (`seed`, `count`,
`moving_fraction`, `max_ball_speed` in m/s).

**planner**

| name | meaning |
|---|---|
| `strategy` | `enumerate`, or `greedy` (baseline: best single ball, one at a time) |
| `valid_collect_region` | a list of `{x1, y1, x2, y2}` boxes, each two opposite corners measured from the field centre. Boxes may overlap. The robot only aims for balls whose centre is inside at least one box at the predicted pickup, so a rolling ball counts if it will be inside by then. The path itself may leave the boxes. Balls outside are steered round like any other, or may be scooped up in passing: they then take up space in the robot but add nothing to a plan's score. If a route that fills the robot passes an outside ball it could scoop up with one more space, the inside ball that costs the most time is left out and the outside one is taken instead. `null` or leaving it out means the whole field; an empty list means no balls are aimed for |
| `grid_size` | A* cell size |
| `wall_margin` | extra clearance on top of the robot's half-diagonal |
| `model_decel` | ball deceleration the planner believes |
| `use_confidence` | `true`: a rolling ball is worth less the further it rolls before pickup. `false`: every ball is worth the same, so only ball count and time decide. Rolling balls are still aimed at where they will be |
| `confidence_length` | a ball predicted to roll this far before pickup is worth 1/e of a stationary one |
| `confidence_resolution` | confidence sums closer than this count as equal, so time decides |
| `overdrive` | how far the front face drives past the ball centre |
| `intake_angle_margin_deg`, `intake_edge_margin` | safety margins: the planner only counts on a pickup that is this far inside the real intake angle and this far in from the corners of the collector |
| `commit_distance`, `switch_margin_time`, `max_detour_time` | see above |
| `deadline_margin` | orders with balls must finish this many seconds before the max time |
| `knock_clearance` | gap left when curving round a ball |
| `cusp_angle_deg` | sharper direction changes than this at a ball become a stop |
| `handle_fraction` | Bezier handle length as a fraction of the segment |
| `heading_settle_dist` | the turn finishes this far before a pickup |
| `beam_width` | how many partial orders of each length are grown further (0 = all) |
| `face_path` | also try the second turning style on each leg: snap to the path tangent, then follow it (`false` = one even turn only) |
| `snap_factor` | length of that snap, 1 = as quick as the robot can turn |
| `refine` | fine-tune the best plans (`true` / `false`); `t` in the viewer toggles it |
| `eval_top`, `refine_top`, `refine_rounds`, `refine_*_step` | how much searching to do |
| `drop_top` | how many of the best orders are checked for balls that need no aiming because the robot collects them anyway (default 1, 0 turns it off) |

**sim**: `dt`, `true_decel` (the real ball deceleration, different from
`model_decel` on purpose), `replan_only_on_pickup` (default
true), `replan_period` (only used when that is false), `knock_cooldown`.

**viewer**: `show_bar_graph` (candidate orders) and `show_speed_chart` (planned
speed and its limits) show or hide the two charts on the right. Both are off by
default. After changing them, press `l` in the viewer or restart it.

**ball**: `radius`, `wall_restitution`, `robot_restitution`.

## What to measure on the real robot

- Top speed forward, strafing, diagonal and reverse (the speed table).
- Hardest launch and stop without wheel slip, forward and strafing (the accel table).
- Top spin rate in place and angular acceleration.
- Ball rolling deceleration: roll at speed v, measure stopping distance d,
  deceleration = v^2 / (2 d).
- The largest off-axis angle at which the intake still takes a ball.

## Limits of the model

- The simulated robot follows the plan perfectly.
- A gap narrower than the robot's diagonal plus twice `wall_margin` (about
  28.5 in by default) is treated as closed. Depending on how the cells line up,
  gaps up to about 34.5 in can be too (31.5 in with 3 in cells).
- Balls pass through each other.
- Planning takes about 0.04 s per call in Python on a PC, and rarely over 0.1 s with
  eight balls on the field. It takes longer if the PC is busy.
