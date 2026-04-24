import numpy as np
import math
from config import *


def angle_wrap(a):
    """Wrap angle to [-π, π]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def rot2(theta):
    """2×2 rotation matrix for angle theta."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])

def bgra_to_gray(img_bytes, width, height):
    """
    Convert Webots camera BGRA bytes to (H, W) uint8 grayscale numpy array.
    Webots camera.getImage() returns raw BGRA bytes, row-major.
    """
    arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape((height, width, 4))
    # ITU-R BT.601 luma weights:  0.114·B + 0.587·G + 0.299·R
    gray = (0.114 * arr[:, :, 0].astype(np.float32)
          + 0.587 * arr[:, :, 1].astype(np.float32)
          + 0.299 * arr[:, :, 2].astype(np.float32)).astype(np.uint8)
    return gray

def scan_to_points(ranges, angle_min, angle_inc, r_min=0.10, r_max=10.0):
    """Convert LiDAR range list → (N,2) numpy array of (x,y) in robot frame.

    Robot frame convention: x = forward, y = left (ROS/standard math).
    Webots LiDAR: index 0 = angle_min = -fov/2 (right side of robot),
                  angle increases counter-clockwise toward +fov/2 (left side).
    angle_inc must be positive (set from getFov()/(npts-1) in _init_devices).
    """
    n = len(ranges)
    angles = angle_min + np.arange(n, dtype=np.float32) * angle_inc
    r = np.asarray(ranges, dtype=np.float32)
    valid = np.isfinite(r) & (r > r_min) & (r < r_max)
    r, a = r[valid], angles[valid]
    return np.column_stack([r * np.cos(a), r * np.sin(a)])

def transform_pts(pts, pose):
    """Transform (N,2) points from robot frame → world frame via pose [x,y,θ]."""
    R = rot2(pose[2])
    return (R @ pts.T).T + pose[:2]

def local_pts(world_pts, pose):
    """Transform (N,2) world-frame points → robot frame via pose [x,y,θ]."""
    R = rot2(pose[2])
    return (R.T @ (world_pts - pose[:2]).T).T


# LUCAS-KANADE SPARSE OPTICAL FLOW  (from scratch)

class LKOpticalFlow:
    """
    Sparse Lucas-Kanade optical flow, pure numpy, no OpenCV.

    For each point on a regular pixel grid, solves the 2×2 system:
        A · v = b
    where  A = [[ΣIx²,  ΣIxIy],      b = [−ΣIx·It,
                [ΣIxIy, ΣIy²]]             −ΣIy·It]
    Ix, Iy = spatial image gradients (central difference)
    It     = temporal gradient (frame difference)

    Ego-motion  = median of all valid flow vectors (background = majority).
    Dynamic px  = |point_flow − ego_flow| > FLOW_DYN_THRESH.
    """

    def __init__(self):
        self.prev_gray = None

    @staticmethod
    def _spatial_gradients(gray_f32):
        """Central-difference spatial gradients — no library needed."""
        Ix = np.zeros_like(gray_f32)
        Iy = np.zeros_like(gray_f32)
        Ix[:, 1:-1] = (gray_f32[:, 2:] - gray_f32[:, :-2]) * 0.5
        Iy[1:-1, :] = (gray_f32[2:, :] - gray_f32[:-2, :]) * 0.5
        return Ix, Iy

    def compute(self, curr_gray):
        """
        Call every frame with the new grayscale image.

        return
        dynamic_mask : (H, W) bool  — True where pixel motion is anomalous
        ego_flow     : (2,)          — median (u, v) camera ego-motion in px
        """
        h, w = curr_gray.shape
        zero_flow = np.zeros(2, dtype=np.float32)
        empty_mask = np.zeros((h, w), dtype=bool)

        if self.prev_gray is None or self.prev_gray.shape != curr_gray.shape:
            self.prev_gray = curr_gray.copy()
            return empty_mask, zero_flow

        prev = self.prev_gray.astype(np.float32)
        curr = curr_gray.astype(np.float32)

        Ix, Iy = self._spatial_gradients(prev)
        It = curr - prev                       # temporal gradient

        wh = FLOW_WIN_HALF
        pts_xy = []
        flow_uv = []

        # Sample on a regular grid, avoiding borders
        for cy in range(wh + 1, h - wh - 1, FLOW_GRID_STEP):
            for cx in range(wh + 1, w - wh - 1, FLOW_GRID_STEP):
                r0, r1 = cy - wh, cy + wh + 1
                c0, c1 = cx - wh, cx + wh + 1

                Ix_w = Ix[r0:r1, c0:c1].ravel()
                Iy_w = Iy[r0:r1, c0:c1].ravel()
                It_w = It[r0:r1, c0:c1].ravel()

                # Structure tensor  A = Jᵀ J
                Ixx = float(np.dot(Ix_w, Ix_w))
                Ixy = float(np.dot(Ix_w, Iy_w))
                Iyy = float(np.dot(Iy_w, Iy_w))

                det = Ixx * Iyy - Ixy * Ixy
                if abs(det) < 1.0:             # poorly conditioned — skip
                    continue

                # Cramer's rule  v = A⁻¹ b
                bx = float(-np.dot(Ix_w, It_w))
                by = float(-np.dot(Iy_w, It_w))
                u  = (Iyy * bx - Ixy * by) / det
                v  = (Ixx * by - Ixy * bx) / det

                if u * u + v * v > 2500:       # > 50 px — implausible, skip
                    continue

                pts_xy.append((cx, cy))
                flow_uv.append((u, v))

        self.prev_gray = curr_gray.copy()

        if len(flow_uv) < 5:
            return empty_mask, zero_flow

        flow_arr = np.array(flow_uv, dtype=np.float32)      # (N, 2)

        # Ego-motion = median flow (static background = majority vote)
        ego = np.median(flow_arr, axis=0)

        # Per-point residual magnitude
        residual_mag = np.linalg.norm(flow_arr - ego, axis=1)

        # Paint dynamic regions onto the mask (expand each sample to its cell)
        dynamic_mask = np.zeros((h, w), dtype=bool)
        half = FLOW_GRID_STEP // 2
        for k, (cx, cy) in enumerate(pts_xy):
            if residual_mag[k] > FLOW_DYN_THRESH:
                r0 = max(0,     cy - half)
                r1 = min(h - 1, cy + half)
                c0 = max(0,     cx - half)
                c1 = min(w - 1, cx + half)
                dynamic_mask[r0:r1, c0:c1] = True

        return dynamic_mask, ego


# DYNAMIC OBJECT FILTER

class DynamicFilter:
    """
    Combines LK optical flow mask + depth frame-difference mask,
    projects the union onto each LiDAR ray, and removes flagged points.

    Pipeline per frame:
      1. LK flow  →  flow_mask  (2D image)
      2. |depth_t − depth_{t-1}| > threshold  →  depth_mask  (2D image)
      3. dynamic_mask = flow_mask | depth_mask
      4. For each LiDAR ray, project ray endpoint into image coordinates;
         if that pixel is in dynamic_mask → set range to inf (remove point)
    """

    def __init__(self, cam_w, cam_h, cam_fov, depth_w, depth_h):
        self.lk = LKOpticalFlow()

        # Camera pinhole intrinsics (derived from FOV)
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.fx = cam_w  / (2.0 * math.tan(cam_fov / 2.0))
        self.fy = self.fx
        self.cx = cam_w  / 2.0
        self.cy = cam_h  / 2.0

        self.depth_w   = depth_w
        self.depth_h   = depth_h
        self.prev_depth = None


    def _depth_mask(self, depth):
        # Flag pixels where depth changed
        dh, dw = depth.shape
        if self.prev_depth is None or self.prev_depth.shape != depth.shape:
            self.prev_depth = depth.copy()
            return np.zeros((self.cam_h, self.cam_w), dtype=bool)

        valid = (np.isfinite(depth) & np.isfinite(self.prev_depth)
                 & (depth > 0.1) & (self.prev_depth > 0.1))
        diff  = np.zeros_like(depth)
        diff[valid] = np.abs(depth[valid] - self.prev_depth[valid])
        mask_d = np.zeros_like(valid)
        mask_d[valid] = diff[valid] > DEPTH_DYN_THRESH
        self.prev_depth = depth.copy()

        # Nearest neighbour resize to camera resolution (no scipy needed)
        if mask_d.shape != (self.cam_h, self.cam_w):
            ri = (np.arange(self.cam_h) * dh / self.cam_h).astype(int)
            ci = (np.arange(self.cam_w) * dw / self.cam_w).astype(int)
            mask_d = mask_d[np.ix_(ri, ci)]
        return mask_d

    def _lidar_to_pixel(self, r, angle):
        """
        Approximate projection: LiDAR 2D plane → camera image plane.
        LiDAR frame: x=forward, y=left
        Camera frame: x=right, y=down, z=forward
        """
        lx = r * math.cos(angle)
        ly = r * math.sin(angle)

        x_cam = -ly
        y_cam = -CAM_HEIGHT_ABOVE_LIDAR
        z_cam =  lx + CAM_FORWARD_OFFSET

        if z_cam < 0.05:
            return None

        u = int(self.fx * x_cam / z_cam + self.cx)
        v = int(self.fy * y_cam / z_cam + self.cy)

        if 0 <= u < self.cam_w and 0 <= v < self.cam_h:
            return u, v
        return None

    def filter_scan(self, ranges, angle_min, angle_inc, gray, depth):
        # Returns a new ranges list with dynamic points set to inf.

        flow_mask, _ = self.lk.compute(gray)
        depth_mask   = self._depth_mask(depth) if depth is not None \
                       else np.zeros((self.cam_h, self.cam_w), dtype=bool)
        dynamic      = flow_mask | depth_mask

        filtered = list(ranges)
        for i, r in enumerate(ranges):
            if not (np.isfinite(r) and r > 0.05):
                continue
            angle = angle_min + i * angle_inc
            pix   = self._lidar_to_pixel(r, angle)
            if pix is not None and dynamic[pix[1], pix[0]]:
                filtered[i] = float('inf')

        return filtered


class ICPMatcher:
    """
    Iterative Closest Point for 2D point clouds.
    No external libraries — only numpy.

    Each iteration:
      1. Find nearest neighbour in target for each source point (brute-force).
      2. Reject pairs farther than ICP_MAX_DIST.
      3. Compute optimal (R, t) via SVD on centred point sets.
      4. Apply transform, repeat.

    Returns (R 2×2, t 2, fitness_score).
    """

    @staticmethod
    def _nn(src, tgt):
        """Brute-force nearest neighbours. (M,2)→(N,2) → (M,) indices, dists."""
        diff = src[:, np.newaxis, :] - tgt[np.newaxis, :, :]   # (M,N,2)
        dist = np.sqrt((diff ** 2).sum(axis=2))                 # (M,N)
        idx  = np.argmin(dist, axis=1)                          # (M,)
        return idx, dist[np.arange(len(src)), idx]

    def match(self, source, target):
        if len(source) < 5 or len(target) < 5:
            return np.eye(2), np.zeros(2), 1e9

        src = source.astype(np.float32).copy()
        R_total = np.eye(2, dtype=np.float32)
        t_total = np.zeros(2,  dtype=np.float32)

        for _ in range(ICP_ITERATIONS):
            idx, dists = self._nn(src, target)

            good = dists < ICP_MAX_DIST
            if good.sum() < 5:
                break

            s = src[good]
            t = target[idx[good]]

            s_c = s.mean(axis=0)
            t_c = t.mean(axis=0)
            H   = (s - s_c).T @ (t - t_c)

            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:          # handle reflection
                Vt[-1, :] *= -1
                R = Vt.T @ U.T

            t_step  = t_c - R @ s_c
            src     = (R @ src.T).T + t_step
            R_total = R @ R_total
            t_total = R @ t_total + t_step

            if float(np.linalg.norm(t_step)) < ICP_TOLERANCE:
                break

        _, final_d = self._nn(src, target)
        in_range  = final_d < ICP_MAX_DIST
        fitness   = float(final_d[in_range].mean()) if in_range.any() else 1e9

        return R_total, t_total, fitness


# POSE GRAPH
class PoseGraph:
    """
    The factor graph.

    nodes       : list of np.array([x, y, θ])    — one per robot pose keyframe
    scan_robot  : list of (N,2) point clouds      — scan in robot frame (for ICP)
    edges       : list of (i, j, z_ij, Ω_ij, is_loop)
                  z_ij  = np.array([dx, dy, dθ])  measured relative transform
                  Ω_ij  = 3×3 information matrix   (inverse covariance)
    """

    def __init__(self):
        self.nodes      = []
        self.scan_robot = []
        self.edges      = []

    def add_node(self, pose, scan_pts_robot_frame):
        self.nodes.append(pose.copy())
        self.scan_robot.append(scan_pts_robot_frame.copy()
                               if scan_pts_robot_frame is not None
                               else np.empty((0, 2)))
        return len(self.nodes) - 1

    def add_edge(self, i, j, z, omega, is_loop=False):
        # Prevent duplicate loop-closure edges between the same node pair
        if is_loop:
            for (ei, ej, _, _, el) in self.edges:
                if el and ((ei == i and ej == j) or (ei == j and ej == i)):
                    return  # already have a loop edge here
        self.edges.append((i, j, z.copy(), omega.copy(), is_loop))


# GAUSS-NEWTON OPTIMIZER

class GaussNewtonOptimizer:
    """
    Least-squares pose graph optimization.

    Implements the linearised error minimization from the tutorial:
      H Δx = −b
    where H and b are assembled from per-edge Jacobians A_ij and B_ij
    (equations 32, 33 in the tutorial appendix).
    """

    @staticmethod
    def _edge(xi, xj, zij):
        """
        Compute error e_ij (3,) and Jacobians A_ij, B_ij (3×3).
        Based on the 2D case in the tutorial appendix (eq. 30, 32, 33).

        Error:
          e[:2] = R_ij^T ( R_i^T (t_j − t_i) − t_ij )
          e[2]  = wrap( θ_j − θ_i − θ_ij )

        Jacobians:
          A = [[ −R_ij^T R_i^T ,   R_ij^T dR_i^T/dθ_i (t_j−t_i) ],
               [  0  0         ,  −1                              ]]
          B = [[  R_ij^T R_i^T ,   0  ],
               [  0  0         ,   1  ]]
        """
        ti, ui = xi[:2], xi[2]
        tj     = xj[:2]
        tij, uij = zij[:2], zij[2]

        Ri  = rot2(ui)
        Rij = rot2(uij)

        dt  = Ri.T @ (tj - ti)      # predicted relative translation

        # Error vector
        e    = np.empty(3)
        e[:2] = Rij.T @ (dt - tij)
        e[2]  = angle_wrap(xj[2] - xi[2] - uij)

        # dR_i^T / dθ_i
        dRiT = np.array([[-math.sin(ui),  math.cos(ui)],
                         [-math.cos(ui), -math.sin(ui)]])

        # Jacobian A
        A = np.zeros((3, 3))
        A[:2, :2] = -(Rij.T @ Ri.T)
        A[:2,  2] =   Rij.T @ dRiT @ (tj - ti)
        A[2,   2] = -1.0

        # Jacobian B
        B = np.zeros((3, 3))
        B[:2, :2] = Rij.T @ Ri.T
        B[2,   2] = 1.0

        return e, A, B

    def optimize(self, graph, max_iter=10):
        """Run Gauss-Newton and update graph.nodes in-place."""
        n = len(graph.nodes)
        if n < 3 or not graph.edges:
            return

        x = np.array(graph.nodes, dtype=np.float64)

        for _it in range(max_iter):
            sz = 3 * n
            H  = np.zeros((sz, sz))
            b  = np.zeros(sz)

            for (i, j, zij, Omega, _) in graph.edges:
                e, A, B = self._edge(x[i], x[j], zij)
                ii = slice(3*i, 3*i+3)
                jj = slice(3*j, 3*j+3)

                # Accumulate H and b  — Algorithm 1, Grisetti 2010
                H[ii, ii] += A.T @ Omega @ A
                H[ii, jj] += A.T @ Omega @ B
                H[jj, ii] += B.T @ Omega @ A
                H[jj, jj] += B.T @ Omega @ B
                b[ii]     += A.T @ Omega @ e
                b[jj]     += B.T @ Omega @ e

            # Fix first node (remove gauge freedom)
            H[:3, :3] += np.eye(3) * 1e6

            try:
                dx = np.linalg.solve(H, -b)
            except np.linalg.LinAlgError:
                break

            for i in range(n):
                x[i]    += dx[3*i: 3*i+3]
                x[i, 2]  = angle_wrap(x[i, 2])

            if np.linalg.norm(dx) < 1e-4:
                break

        for i in range(n):
            graph.nodes[i] = x[i]


class MapDisplay:
    """
    Renders the pose graph on a Webots Display device.

    Pose node  → filled triangle pointing in heading direction
    Odom edge  → green line
    Loop edge  → red line
    Scan cloud → white pixel dots (world frame, from all nodes)
    """

    C_BG        = 0x1A1A2E
    C_GRID      = 0x252540
    C_SCAN      = 0xCCCCCC
    C_EDGE_SEQ  = 0x00CC66
    C_EDGE_LOOP = 0xFF4444
    C_NODE      = 0x4488FF
    C_CURR      = 0xFFDD00

    def __init__(self, display):
        self.d = display
        self.W = display.getWidth()
        self.H = display.getHeight()

    def _w2d(self, wx, wy):
        """World (x,y) in metres → Display (col, row) integers."""
        px = int(self.W // 2 + wx * MAP_SCALE)
        py = int(self.H // 2 + wy * MAP_SCALE)   # +Y = up on screen
        return px, py

    def _triangle(self, wx, wy, theta, size, color):
        """Draw a filled triangle at world pos (wx,wy), tip pointing at theta."""
        cx, cy = self._w2d(wx, wy)

        # Three vertices in display space  (Y increases downward on screen)
        tip_x  = cx + int(size       * math.cos(theta))
        tip_y  = cy + int(size       * math.sin(theta))
        bl_x   = cx + int(size * 0.5 * math.cos(theta + 2.5))
        bl_y   = cy + int(size * 0.5 * math.sin(theta + 2.5))
        br_x   = cx + int(size * 0.5 * math.cos(theta - 2.5))
        br_y   = cy + int(size * 0.5 * math.sin(theta - 2.5))

        self.d.setColor(color)
        self.d.fillPolygon([tip_x, bl_x, br_x],
                           [tip_y, bl_y, br_y])

    def render(self, graph, curr_pose):
        d = self.d
        W, H = self.W, self.H
        cx, cy = W // 2, H // 2
        step   = int(MAP_SCALE)

        # Background
        d.setColor(self.C_BG)
        d.fillRectangle(0, 0, W, H)

        # Grid
        d.setColor(self.C_GRID)
        for k in range(-W // step - 1, W // step + 2):
            d.drawLine(cx + k * step, 0, cx + k * step, H)
        for k in range(-H // step - 1, H // step + 2):
            d.drawLine(0, cy + k * step, W, cy + k * step)

        # LiDAR point cloud (world frame, recomputed after optimization)
        d.setColor(self.C_SCAN)
        for idx, pose in enumerate(graph.nodes):
            rpts = graph.scan_robot[idx]
            if rpts is None or len(rpts) == 0:
                continue
            wpts = transform_pts(rpts, pose)     # re-transform with optimized pose
            for pt in wpts[::4]:                 # draw every 4th point for speed
                px, py = self._w2d(float(pt[0]), float(pt[1]))
                if 0 <= px < W and 0 <= py < H:
                    d.drawPixel(px, py)

        # Edges
        for (i, j, _, _, is_loop) in graph.edges:
            xi, xj = graph.nodes[i], graph.nodes[j]
            x1, y1 = self._w2d(xi[0], xi[1])
            x2, y2 = self._w2d(xj[0], xj[1])
            d.setColor(self.C_EDGE_LOOP if is_loop else self.C_EDGE_SEQ)
            d.drawLine(x1, y1, x2, y2)

        # Pose nodes (triangles)
        # Draw all committed nodes except the very last in blue;
        # the live position (curr_pose) is drawn separately below in yellow.
        for i, pose in enumerate(graph.nodes[:-1]):   # skip last node
            self._triangle(pose[0], pose[1], pose[2],
                           NODE_SIZE, self.C_NODE)

        # Live robot position (current odometry pose, yellow)
        if curr_pose is not None:
            self._triangle(curr_pose[0], curr_pose[1], curr_pose[2],
                           NODE_SIZE + 3, self.C_CURR)

        # HUD
        d.setColor(0xFFFFFF)
        loops = sum(1 for e in graph.edges if e[4])
        d.drawText(f"Nodes: {len(graph.nodes)}", 5, 5)
        d.drawText(f"Edges: {len(graph.edges)}", 5, 20)
        d.drawText(f"Loops: {loops}", 5, 35)
        if curr_pose is not None:
            d.drawText(
                f"x={curr_pose[0]:.2f}m  y={curr_pose[1]:.2f}m  "
                f"h={math.degrees(curr_pose[2]):.1f}deg",
                5, 50)
