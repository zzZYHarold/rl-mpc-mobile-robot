"""Offline pose-lattice reference; never a controller or a dynamics rollout."""
from heapq import heappop, heappush
import math

import numpy as np

from rl_mpc.controllers.mpc_controller import SamplingMPCController
from rl_mpc.envs.world_generator import CircleObstacle


def angle_delta(a, b):
    return (np.asarray(b) - a + np.pi) % (2 * np.pi) - np.pi


def directions(fine=False):
    seeds = [(1, 0), (1, 1), (2, 1)] + ([(3, 1), (3, 2)] if fine else [])
    pairs = {(sx * x, sy * y) for a, b in seeds for x, y in ((a, b), (b, a))
             for sx in (-1, 1) for sy in (-1, 1)}
    return np.array(sorted(pairs, key=lambda p: math.atan2(p[1], p[0])), dtype=int)


class PoseReference:
    """Forward-only directed lattice with checked continuous query connectors.

    shortcut: rotate/straight primitives omit curved motion and actuator lag;
    use only as a reward reference, revisit before interpreting feasibility.
    """
    _turn_cost_per_rad = .5

    def __init__(self, scene, config, *, spacing=.05, fine=False, goal_tolerance=.15,
                 check=lambda: None, certification_mode='subdivision_v1'):
        if certification_mode not in ('subdivision_v1', 'fixed_heading_envelope_v1'):
            raise ValueError('unknown certification mode')
        self.certification_mode = certification_mode
        self.check = check
        self.scene = scene
        self.geometry = SamplingMPCController(config)
        if self.geometry.footprint_type != 'rectangle':
            raise ValueError('reference requires the configured rectangle')
        self.bounds = np.asarray(scene['bounds'], dtype=float)
        self.goal = np.asarray(scene['goal'], dtype=float)
        self.obstacles = [CircleObstacle(*o) for o in scene['obstacles']]
        self.buffer = float(config['hard_safety_buffer_m'])
        self.radius = math.hypot(self.geometry.footprint_half_length_m,
                                 self.geometry.footprint_half_width_m)
        self.h = float(spacing)
        self.goal_tolerance = float(goal_tolerance)
        if (not np.isfinite(self.bounds).all() or not np.isfinite(self.goal).all()
                or self.goal.shape != (2,) or self.bounds.shape != (4,)
                or self.bounds[0] >= self.bounds[1] or self.bounds[2] >= self.bounds[3]
                or not math.isfinite(self.h) or self.h <= 0
                or not math.isfinite(self.goal_tolerance) or self.goal_tolerance <= 0
                or not math.isfinite(self.buffer) or self.buffer < 0
                or any(not np.isfinite([o.x, o.y, o.radius]).all() or o.radius <= 0
                       for o in self.obstacles)):
            raise ValueError('invalid reference geometry')
        self.moves = directions(fine)
        self.angles = np.arctan2(self.moves[:, 1], self.moves[:, 0])
        self.xs = np.arange(self.bounds[0], self.bounds[1] + 1e-9, self.h)
        self.ys = np.arange(self.bounds[2], self.bounds[3] + 1e-9, self.h)
        self.nx, self.ny, self.na = len(self.xs), len(self.ys), len(self.angles)
        self.nxy = self.nx * self.ny
        self.stats = dict(clearance_poses=0, swept_segments=0, search_pops=0,
                          search_relaxations=0, queries=0, finite_nodes=0, sweep_peak_batch=0,
                          sweep_peak_pending_segments=0, sweep_batches=0)
        self.distance = None

    def clearance(self, poses):
        self.check()
        p = np.asarray(poses, dtype=float).reshape(-1, 3)
        if not np.isfinite(p).all():
            raise ValueError('nonfinite pose')
        self.stats['clearance_poses'] += len(p)
        c = self.geometry._boundary_clearance(p[:, 0], p[:, 1], p[:, 2], self.bounds)
        for obstacle in self.obstacles:
            c = np.minimum(c, self.geometry._obstacle_clearance(
                p[:, 0], p[:, 1], p[:, 2], obstacle))
        if not np.isfinite(c).all():
            raise ValueError('nonfinite clearance')
        return c

    def _fixed_heading_lower_bound(self, starts, ends):
        """Swept body-frame rectangle envelope; callers supply equal raw yaws."""
        self.check()
        self.stats['envelope_segments'] = self.stats.get('envelope_segments', 0) + len(starts)
        self.stats['envelope_obstacle_checks'] = self.stats.get('envelope_obstacle_checks', 0) + len(starts)*len(self.obstacles)
        mid = (starts[:, :2] + ends[:, :2]) / 2
        delta = ends[:, :2] - starts[:, :2]
        c, s = np.cos(starts[:, 2]), np.sin(starts[:, 2])
        half_x = self.geometry.footprint_half_length_m + np.abs(c*delta[:, 0]+s*delta[:, 1])/2
        half_y = self.geometry.footprint_half_width_m + np.abs(-s*delta[:, 0]+c*delta[:, 1])/2
        lower = np.minimum(self.geometry._boundary_clearance(
            starts[:, 0], starts[:, 1], starts[:, 2], self.bounds),
            self.geometry._boundary_clearance(ends[:, 0], ends[:, 1], ends[:, 2], self.bounds))
        for obstacle in self.obstacles:
            self.check()
            dx, dy = obstacle.x-mid[:, 0], obstacle.y-mid[:, 1]
            qx, qy = np.abs(c*dx+s*dy)-half_x, np.abs(-s*dx+c*dy)-half_y
            clearance = (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
                         + np.minimum(np.maximum(qx, qy), 0) - obstacle.radius)
            lower = np.minimum(lower, clearance)
        if not np.isfinite(lower).all():
            raise ValueError('nonfinite swept envelope bound')
        return lower

    def safe_segments(self, starts, ends, *, diagnostics=None):
        """Same depth-16 certificate, with <=4096 segments per clearance batch.

        Depth-first traversal keeps only pending siblings instead of materializing
        an entire binary-tree level. A failed sibling rejects its original segment.
        """
        a, b = np.broadcast_arrays(np.asarray(starts, float), np.asarray(ends, float))
        a, b = a.reshape(-1, 3), b.reshape(-1, 3)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('nonfinite segment')
        self.stats['swept_segments'] += len(a)
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.extend(dict(status='certified', sampled_min_clearance_m=None,
                                    sampled_poses=0, max_depth=-1, witness=None) for _ in a)
            if self.certification_mode != 'subdivision_v1':
                for row in diagnostics:
                    row.update(certification_method='subdivision_v1', swept_clearance_lower_bound_m=None)

        def record(ids, poses, values, depth, reason=None):
            if diagnostics is None:
                return
            for root in np.unique(ids):
                selected = np.flatnonzero(ids == root)
                j = selected[np.argmin(values[selected])]
                row = diagnostics[int(root)]
                if reason is None:
                    old = row['sampled_min_clearance_m']
                    row['sampled_min_clearance_m'] = float(values[j]) if old is None else min(old, float(values[j]))
                    row['sampled_poses'] += len(selected)
                    row['max_depth'] = max(row['max_depth'], depth)
                if reason is not None and row['status'] == 'certified':
                    row.update(status=reason, witness=dict(pose=poses[j].tolist(),
                               clearance_m=float(values[j]), depth=depth))

        good = np.zeros(len(a), dtype=bool)
        for offset in range(0, len(a), 4096):
            self.check()
            aa, bb = a[offset:offset+4096], b[offset:offset+4096].copy()
            bb[:, 2] = aa[:, 2] + angle_delta(aa[:, 2], bb[:, 2])
            self.stats['sweep_peak_batch'] = max(self.stats['sweep_peak_batch'], len(aa))
            ca, cb = self.clearance(aa), self.clearance(bb)
            valid = (ca >= self.buffer - 1e-10) & (cb >= self.buffer - 1e-10)
            if diagnostics is not None:
                roots = np.arange(offset, offset+len(aa))
                record(roots, aa, ca, -1); record(roots, bb, cb, -1)
                for pp, cc in ((aa, ca), (bb, cb)):
                    bad_end = cc < self.buffer - 1e-10
                    record(roots[bad_end], pp[bad_end], cc[bad_end], -1, 'buffer_violation')
            ids = np.flatnonzero(valid) + offset
            good[ids] = True
            if self.certification_mode == 'fixed_heading_envelope_v1':
                # Compare raw yaw: wrapped subtraction can erase tiny real rotations.
                fixed = valid & (aa[:, 2] == b[offset:offset+len(aa), 2])
                local = np.flatnonzero(fixed)
                lower = self._fixed_heading_lower_bound(aa[local], bb[local])
                certified = lower >= self.buffer - 1e-10
                if diagnostics is not None:
                    for j, bound, accepted in zip(local, lower, certified):
                        row = diagnostics[offset+int(j)]
                        row['swept_clearance_lower_bound_m'] = float(bound)
                        if accepted:
                            row['certification_method'] = 'fixed_heading_envelope_v1'
                valid[local[certified]] = False
                ids = np.flatnonzero(valid) + offset
            stack = [(0, ids, aa[valid], bb[valid])]
            while stack:
                self.check()
                self.stats['sweep_peak_pending_segments'] = max(
                    self.stats['sweep_peak_pending_segments'], sum(len(x[1]) for x in stack))
                depth, ids, left, right = stack.pop()
                active = good[ids]
                ids, left, right = ids[active], left[active], right[active]
                if not len(ids):
                    continue
                self.stats['sweep_batches'] += 1
                self.stats['sweep_peak_batch'] = max(self.stats['sweep_peak_batch'], len(ids))
                mid = (left + right) / 2
                c = self.clearance(mid)
                if diagnostics is not None:
                    record(ids, mid, c, depth)
                bound = (np.linalg.norm(right[:, :2] - left[:, :2], axis=1)
                         + self.radius * np.abs(right[:, 2] - left[:, 2])) / 2
                bad = c < self.buffer - 1e-10
                good[ids[bad]] = False
                if diagnostics is not None:
                    record(ids[bad], mid[bad], c[bad], depth, 'buffer_violation')
                uncertain = (~bad) & (c - bound < self.buffer - 1e-10) & good[ids]
                if depth == 16:
                    good[ids[uncertain]] = False
                    if diagnostics is not None:
                        record(ids[uncertain], mid[uncertain], c[uncertain], depth, 'unresolved_depth_limit')
                    continue
                if uncertain.any():
                    ii, ll, mm, rr = ids[uncertain], left[uncertain], mid[uncertain], right[uncertain]
                    # Merge siblings before splitting so small batches grow instead of branching.
                    child_ids = np.concatenate((ii, ii))
                    child_left = np.concatenate((ll, mm))
                    child_right = np.concatenate((mm, rr))
                    for begin in range(0, len(child_ids), 4096):
                        end = begin + 4096
                        stack.append((depth+1, child_ids[begin:end],
                                      child_left[begin:end], child_right[begin:end]))
        return good

    def build(self):
        """Reverse Dijkstra: a forward edge u->v relaxes u from settled v."""
        if self.distance is not None:
            raise RuntimeError('distance field already built')
        xx, yy = np.meshgrid(self.xs, self.ys)
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        free = np.zeros((self.na, self.nxy), dtype=bool)
        forward = np.zeros_like(free)
        rotation = np.zeros_like(free)  # k -> (k+1)%na; reverse edge is identical sweep
        for k, theta in enumerate(self.angles):
            self.check()
            a = np.column_stack((xy, np.full(self.nxy, theta)))
            free[k] = self.clearance(a) >= self.buffer - 1e-10
            b = a.copy(); b[:, :2] += self.h * self.moves[k]
            valid = np.flatnonzero(free[k])
            forward[k, valid] = self.safe_segments(a[valid], b[valid])
            b = a.copy(); b[:, 2] = self.angles[(k + 1) % self.na]
            rotation[k, valid] = self.safe_segments(a[valid], b[valid])
        goal_xy = np.linalg.norm(xy - self.goal, axis=1) <= self.goal_tolerance
        targets = np.flatnonzero((free & goal_xy[None, :]).ravel())
        dist = np.full(self.na * self.nxy, np.inf)
        dist[targets] = 0.
        heap = [(0., int(i)) for i in targets]  # all equal keys, valid heap
        move_cost = self.h * np.linalg.norm(self.moves, axis=1)
        rotation_cost = self._turn_cost_per_rad * np.abs(angle_delta(self.angles, np.roll(self.angles, -1)))
        while heap:
            value, node = heappop(heap)
            if value != dist[node]:
                continue
            self.stats['search_pops'] += 1
            if self.stats['search_pops'] % 2048 == 0:
                self.check()
            k, cell = divmod(node, self.nxy)
            row, col = divmod(cell, self.nx)
            dx, dy = self.moves[k]
            pr, pc = row - int(dy), col - int(dx)
            predecessors = []
            if 0 <= pr < self.ny and 0 <= pc < self.nx:
                previous_cell = pr * self.nx + pc
                if forward[k, previous_cell]:
                    predecessors.append((k * self.nxy + previous_cell, move_cost[k]))
            before, after = (k - 1) % self.na, (k + 1) % self.na
            if rotation[before, cell]:
                predecessors.append((before * self.nxy + cell, rotation_cost[before]))
            if rotation[k, cell]:
                predecessors.append((after * self.nxy + cell, rotation_cost[k]))
            for other, cost in predecessors:
                proposed = value + cost
                if proposed < dist[other]:
                    dist[other] = proposed
                    self.stats['search_relaxations'] += 1
                    heappush(heap, (proposed, int(other)))
        self.distance = dist.reshape(self.na, self.nxy)
        self.stats['finite_nodes'] = int(np.isfinite(dist).sum())
        self.check()
        return self

    def query(self, pose, *, radius_m=None, allow_straight_turn_straight=False, details=None, search_all=False):
        """Defaults preserve v1; search_all removes spatial/leg-length cutoffs.

        Global search is exact over the existing connector families and finite
        lattice nodes, not a continuous-space shortest-path guarantee.
        """
        if self.distance is None:
            raise RuntimeError('build reference first')
        radius = 2 * self.h if radius_m is None else float(radius_m)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError('connector radius must be positive and finite')
        if details is None:
            details = {}
        else:
            details.clear()
        details.update(radius_m=radius, winner=None, initial_turn_pass=0,
                       straight_pass=0, rtr_complete=0, sts_candidates=0, sts_complete=0)
        p = np.asarray(pose, float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError('query requires finite x,y,yaw')
        self.stats['queries'] += 1
        if self.clearance([p])[0] < self.buffer - 1e-10:
            return dict(status='invalid_pose', distance_m=None, reference_time_s=None)
        goal_delta = self.goal - p[:2]
        length = np.linalg.norm(goal_delta)
        if length <= self.goal_tolerance:
            details['winner'] = 'goal'
            return dict(status='ok', distance_m=0., reference_time_s=0.)
        best = math.inf
        bearing = math.atan2(goal_delta[1], goal_delta[0])
        rotated = np.r_[p[:2], bearing]
        entry = np.r_[p[:2] + goal_delta * ((length - self.goal_tolerance) / length), bearing]
        if self.safe_segments([p], [rotated])[0] and self.safe_segments([rotated], [entry])[0]:
            best = self._turn_cost_per_rad * abs(float(angle_delta(p[2], bearing))) + length - self.goal_tolerance
            details['winner'] = 'direct_goal'
        cols = np.flatnonzero(np.abs(self.xs - p[0]) <= radius + 1e-10)
        rows = np.flatnonzero(np.abs(self.ys - p[1]) <= radius + 1e-10)
        rr, cc = np.meshgrid(rows, cols, indexing='ij')
        cells = (rr.ravel() * self.nx + cc.ravel())
        xy = np.column_stack((self.xs[cc.ravel()], self.ys[rr.ravel()]))
        if search_all:
            # Euclidean displacement plus net angular change is a lower bound
            # for both RTR and forward STS, before adding the graph cost.
            cells = np.arange(self.nxy)
            xy = np.column_stack((self.xs[cells % self.nx], self.ys[cells // self.nx]))
            lower = np.linalg.norm(xy-p[:2], axis=1) + np.min(
                self.distance + self._turn_cost_per_rad*np.abs(angle_delta(p[2], self.angles))[:, None], axis=0)
            order = np.argsort(lower, kind='stable')
            examined = 0
            for offset in range(0, len(order), 64):
                self.check()
                batch = order[offset:offset+64]
                # Conservative slack protects against floating-point pruning.
                batch = batch[np.isfinite(lower[batch]) & (lower[batch] <= best+1e-10)]
                if not len(batch):
                    break
                examined += len(batch)
                best = self._connect_anchors(p, cells[batch], xy[batch], math.inf,
                    best, allow_straight_turn_straight, details)
            details.update(search_all=True, examined_anchors=examined,
                           total_anchors=self.nxy, search_complete=True)
        else:
            best = self._connect_anchors(p, cells, xy, radius, best,
                allow_straight_turn_straight, details)
        if not math.isfinite(best):
            return dict(status='no_reference_path', distance_m=None, reference_time_s=None)
        return dict(status='ok', distance_m=best, reference_time_s=best / .05)

    def query_position(self, position):
        """Best fixed starting heading, not a path from the robot's actual yaw."""
        p = np.asarray(position, dtype=float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError('position query requires finite x,y')
        if self.distance is None:
            raise RuntimeError('build reference first')
        best = math.inf
        for theta in self.angles:
            result = self.query([p[0], p[1], theta], search_all=True,
                                allow_straight_turn_straight=True)
            if result['status'] == 'ok':
                value = result['distance_m']
                if value is None or not math.isfinite(value) or value < 0:
                    raise ValueError('invalid position reference distance')
                best = min(best, value)
            elif result['status'] not in ('invalid_pose', 'no_reference_path'):
                raise ValueError('unknown pose reference status')
        # Keep the geometry identity with the value so endpoints cannot mix fields.
        reference = dict(bounds=self.bounds.tolist(), goal=self.goal.tolist(),
                         obstacles=[[o.x, o.y, o.radius] for o in self.obstacles],
                         half_length_m=self.geometry.footprint_half_length_m,
                         half_width_m=self.geometry.footprint_half_width_m,
                         buffer_m=self.buffer, spacing_m=self.h,
                         angles=sorted(self.angles.tolist()),
                         goal_tolerance_m=self.goal_tolerance,
                         certification_mode=self.certification_mode)
        return dict(schema='position_reference_v1', reference=reference,
                    status='ok' if math.isfinite(best) else 'no_reference_path',
                    distance_m=float(best) if math.isfinite(best) else None)

    def _connect_anchors(self, p, cells, xy, radius, best, allow_straight_turn_straight, details):
        delta = xy - p[:2]
        lengths = np.linalg.norm(delta, axis=1)
        bearings = np.where(lengths < 1e-12, p[2], np.arctan2(delta[:, 1], delta[:, 0]))
        starts = np.tile(p, (len(xy), 1))
        turned = np.column_stack((starts[:, :2], bearings))
        arrived = np.column_stack((xy, bearings))
        turn_good = self.safe_segments(starts, turned)
        straight_good = self.safe_segments(turned, arrived)
        details.update(anchors=len(cells), initial_turn_pass=int(turn_good.sum()),
                       straight_pass=int(straight_good.sum()),
                       finite_nodes_in_window=int(np.isfinite(self.distance[:, cells]).sum()))
        good = turn_good & straight_good
        details['rtr_first_two_legs_pass'] = int(good.sum())
        # Keep the unchanged anchor set for the independent extra connector family.
        all_cells, all_xy = cells, xy
        if good.any():
            cells, arrived, bearings, lengths = cells[good], arrived[good], bearings[good], lengths[good]
            base = lengths + self._turn_cost_per_rad * np.abs(angle_delta(p[2], bearings))
            cost = self.distance[:, cells].T + base[:, None] + self._turn_cost_per_rad * np.abs(
                angle_delta(bearings[:, None], self.angles[None, :]))
            i, k = np.nonzero(np.isfinite(cost) & (cost < best))
            if len(i):
                end = arrived[i].copy(); end[:, 2] = self.angles[k]
                valid = self.safe_segments(arrived[i], end)
                details['rtr_complete'] = int(valid.sum())
                if valid.any():
                    choice = np.argmin(cost[i[valid], k[valid]])
                    ai, ak = i[valid][choice], k[valid][choice]
                    best = float(cost[ai, ak])
                    details.update(winner='rtr', winner_node=[int(cells[ai]), int(ak)])
        if allow_straight_turn_straight:
            candidate, node, counts = self._straight_turn_straight(p, all_xy, all_cells, radius, best)
            details.update(counts)
            if candidate < best:
                best = candidate
                details.update(winner='sts', winner_node=node)
        return best

    def _straight_turn_straight(self, pose, xy, cells, radius, best):
        """Intersect a forward ray with the backward extension of a node heading.

        Both legs are forward and bounded by radius. No sideways move, reverse,
        interpolation through obstacles, historical future pose or new rollout.
        """
        initial = np.array([math.cos(pose[2]), math.sin(pose[2])])
        headings = np.column_stack((np.cos(self.angles), np.sin(self.angles)))
        delta = xy - pose[:2]
        determinant = initial[0]*headings[:, 1] - initial[1]*headings[:, 0]
        nonparallel = np.abs(determinant) > 1e-10
        first = np.full((len(xy), self.na), np.nan)
        last = np.full_like(first, np.nan)
        first[:, nonparallel] = (delta[:, 0, None]*headings[None, nonparallel, 1]
                                  - delta[:, 1, None]*headings[None, nonparallel, 0]) / determinant[nonparallel]
        last[:, nonparallel] = (initial[0]*delta[:, 1, None] - initial[1]*delta[:, 0, None]) / determinant[nonparallel]
        eligible = (first >= -1e-10) & (last >= -1e-10) & (first <= radius+1e-10) & (last <= radius+1e-10)
        first = np.maximum(first, 0); last = np.maximum(last, 0)
        cost = self.distance[:, cells].T + first + last + self._turn_cost_per_rad*np.abs(angle_delta(pose[2], self.angles))
        i, k = np.nonzero(eligible & np.isfinite(cost) & (cost < best))
        counts = dict(sts_candidates=len(i), sts_complete=0)
        if not len(i):
            return math.inf, None, counts
        start = np.tile(pose, (len(i), 1))
        corner = start.copy(); corner[:, :2] += first[i, k, None]*initial
        turned = corner.copy(); turned[:, 2] = self.angles[k]
        end = np.column_stack((xy[i], self.angles[k]))
        # This assertion checks the analytic intersection independently of collision checks.
        if not np.allclose(turned[:, :2]+last[i, k, None]*headings[k], end[:, :2], rtol=0, atol=1e-8):
            raise ValueError('connector intersection inconsistency')
        valid = (self.safe_segments(start, corner) & self.safe_segments(corner, turned)
                 & self.safe_segments(turned, end))
        counts['sts_complete'] = int(valid.sum())
        if not valid.any():
            return math.inf, None, counts
        choice = np.argmin(cost[i[valid], k[valid]])
        ai, ak = i[valid][choice], k[valid][choice]
        return float(cost[ai, ak]), [int(cells[ai]), int(ak)], counts


class PositionPathReference(PoseReference):
    """Position-only path length, with swept rectangle geometry and free turns.

    shortcut: fixed headings and RTR/STS connectors can miss feasible paths;
    validate coverage and precision before using this candidate for training.
    """
    _turn_cost_per_rad = 0.

    def __init__(self, scene, config, *, spacing=.05, fine=False, goal_tolerance=.15,
                 check=lambda: None):
        super().__init__(scene, config, spacing=spacing, fine=fine,
                         goal_tolerance=goal_tolerance, check=check,
                         certification_mode='fixed_heading_envelope_v1')

    def query_position(self, position):
        result = super().query_position(position)
        result['schema'] = 'position_path_reference_v1'
        result['reference']['cost_metric'] = 'translation_length_v1'
        return result


def _command_change(command, previous):
    command, previous = np.asarray(command), np.asarray(previous)
    if command.shape != (2,) or previous.shape != (2,):
        raise ValueError('commands must have two components')
    for a in (command, previous):
        if not np.isfinite(a).all() or np.any(a < [0., -.1]) or np.any(a > [.05, .1]):
            raise ValueError('command outside envelope')
    return float(np.sum(np.abs(command-previous) / [.05, .1]))


def reward_parts(before, after, initial, command, previous, event, config):
    """No termination is inferred from an interrupted analysis or missing distance."""
    if event not in ('ongoing', 'goal', 'collision', 'timeout'):
        raise ValueError('unknown task event')
    values = np.r_[before, after, initial, command, previous]
    if not np.isfinite(values).all() or min(before, after, initial) < 0:
        raise ValueError('invalid reward inputs')
    command_change = _command_change(command, previous)
    terminal = event != 'ongoing'
    phi0 = -before / config['map_scale_m']
    phi1 = 0. if terminal else -after / config['map_scale_m']
    return dict(time=-config['step_cost'],
                task=config['success'] if event == 'goal' else -config['collision'] if event == 'collision' else 0.,
                timeout=config['timeout_cap'] * float(np.clip((initial-after)/max(initial, 1e-6), -1, 1)) if event == 'timeout' else 0.,
                shaping=config['beta'] * (config['gamma'] * phi1 - phi0),
                command_change=command_change)


def _validate_position_records(initial_position, final_position, event, schema):
    for record in (initial_position, final_position):
        if record is None:
            if event == 'timeout':
                raise ValueError('timeout requires both position references')
            continue
        if (not isinstance(record, dict) or record.get('schema') != schema
                or record.get('status') != 'ok' or not isinstance(record.get('reference'), dict)
                or not record['reference']):
            raise ValueError('invalid or missing position reference')
        value = record.get('distance_m')
        if (not isinstance(value, (int, float, np.integer, np.floating))
                or isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0):
            raise ValueError('invalid position reference distance')
    if initial_position is not None and final_position is not None:
        if initial_position['reference'] != final_position['reference']:
            raise ValueError('position reference configurations differ')


def reward_parts_position_v1(before, after, initial, command, previous, event, config,
                             *, initial_position, final_position):
    """Candidate reward; position records are mandatory at a true task timeout.

    Sampling cuts use ongoing; cancelled/error prefixes must not be settled.
    The caller emits each real task event once and ends goal-at-reset episodes.
    """
    _validate_position_records(initial_position, final_position, event, 'position_reference_v1')
    parts = reward_parts(before, after, initial, command, previous, event, config)
    parts['schema'] = 'reward_position_timeout_v1'
    parts['timeout'] = 0.
    if event == 'timeout':
        start, end = initial_position['distance_m'], final_position['distance_m']
        if start == 0:
            raise ValueError('initial position already at goal; end task at reset')
        parts['timeout'] = 10. * float(np.clip((start-end)/max(start, 1e-6), -1., 1.))
    return parts


def reward_parts_path_v1(command, previous, event, config, *, initial_position, final_position):
    """Unshaped candidate; caller settles each real terminal event exactly once."""
    if event not in ('ongoing', 'goal', 'collision', 'timeout'):
        raise ValueError('unknown task event')
    _validate_position_records(initial_position, final_position, event, 'position_path_reference_v1')
    for record in (initial_position, final_position):
        if record is not None and record['reference'].get('cost_metric') != 'translation_length_v1':
            raise ValueError('position reference must use translation length')
    for name in ('step_cost', 'success', 'collision'):
        if not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError('invalid reward weight')
    parts = dict(schema='reward_path_timeout_v1', time=-config['step_cost'],
                 task=config['success'] if event == 'goal' else -config['collision'] if event == 'collision' else 0.,
                 timeout=0., shaping=0., command_change=_command_change(command, previous))
    if event == 'timeout':
        start, end = initial_position['distance_m'], final_position['distance_m']
        if start == 0:
            raise ValueError('initial position already at goal; end task at reset')
        parts['timeout'] = 10. * float(np.clip((start-end)/max(start, 1e-6), -1., 1.))
    return parts
