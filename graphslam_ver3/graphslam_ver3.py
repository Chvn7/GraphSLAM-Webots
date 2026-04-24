from controller import Robot, Motor, PositionSensor, Lidar, Camera, RangeFinder, Display
import numpy as np
import math

from config import *
from slam_algorithms import (
    angle_wrap, rot2, bgra_to_gray, scan_to_points, transform_pts, local_pts,
    LKOpticalFlow, DynamicFilter, ICPMatcher, PoseGraph, GaussNewtonOptimizer,
    MapDisplay,
)


# EXPLORATION DRIVER  (ported from easy_slam_rosbot.py)

class ExplorationDriver:
    """
    Simple state-machine navigation from easy_slam_rosbot.py.
    States:  START_PAUSE → DRIVING ↔ TURNING → POST_TURN_PAUSE → DRIVING …
    Returns (left_wheel_speed, right_wheel_speed) in rad/s.
    """

    STATE_START_PAUSE    = 0
    STATE_DRIVING        = 1
    STATE_TURNING        = 2
    STATE_POST_TURN_PAUSE = 3

    def __init__(self):
        self.state       = self.STATE_START_PAUSE
        self.pause_timer = 80      # ~2.5 s warm-up pause at start

    def compute(self, ranges, angle_min, angle_inc, robot_xy):
        """
        ranges     : raw LiDAR range list
        angle_min  : start angle (rad)
        angle_inc  : angle increment per ray (rad)
        robot_xy   : unused (kept for API compatibility)

        Returns (left_speed, right_speed) in rad/s.
        """
        n = len(ranges)
        fov = angle_inc * (n - 1)
        res = n

        # Front cone obstacle distance (±20° window)
        vision_window = int(res * (40.0 / 360.0))
        mid_idx = res // 2
        start_idx = max(0, mid_idx - vision_window // 2)
        end_idx   = min(res, mid_idx + vision_window // 2)

        front_dists = [r for r in ranges[start_idx:end_idx]
                       if r != float('inf') and r > 0.05]
        min_front = min(front_dists) if front_dists else float('inf')

        # movement state
        if self.state == self.STATE_START_PAUSE:
            self.pause_timer -= 1
            if self.pause_timer <= 0:
                self.state = self.STATE_DRIVING

        elif self.state == self.STATE_DRIVING:
            if min_front < 0.7:
                self.state = self.STATE_TURNING

        elif self.state == self.STATE_TURNING:
            if min_front > 1.2:
                self.state = self.STATE_POST_TURN_PAUSE
                self.pause_timer = 45

        elif self.state == self.STATE_POST_TURN_PAUSE:
            self.pause_timer -= 1
            if self.pause_timer <= 0:
                self.state = self.STATE_DRIVING

        # move motor
        if self.state == self.STATE_TURNING:
            return (-MAX_SPEED * 0.5, MAX_SPEED * 0.5)
        elif self.state == self.STATE_DRIVING:
            return (MAX_SPEED * 0.7, MAX_SPEED * 0.7)
        else:   # START_PAUSE or POST_TURN_PAUSE
            return (0.0, 0.0)


# MAIN SLAM CONTROLLER

class SLAMController:
    """
    Ties every module together. One call to step() per Webots simulation step.

    Data flow each step:
      odometry  →  pose estimate
      LiDAR raw scan
      camera + depth  →  DynamicFilter  →  filtered LiDAR
      filtered LiDAR  →  ICPMatcher (refined pose)
      pose + filtered scan  →  PoseGraph (new node when threshold met)
      PoseGraph  →  GaussNewtonOptimizer (every OPTIM_INTERVAL nodes)
      raw LiDAR  →  ExplorationDriver  →  wheel speeds
      PoseGraph  →  MapDisplay (when dirty)
    """

    def __init__(self, robot):
        self.robot = robot
        self._init_devices()

        self.pose      = np.zeros(3, dtype=np.float64)  # [x, y, theta]
        self.enc_prev  = None                            # previous encoder values

        self.graph   = PoseGraph()
        self.icp     = ICPMatcher()
        self.optim   = GaussNewtonOptimizer()
        self.driver  = ExplorationDriver()
        self.map_vis = MapDisplay(self.disp) if self.disp else None

        self.prev_robot_scan = None    # robot-frame scan at last node (for ICP)
        self.node_counter    = 0
        self.display_dirty   = True

        print("[SLAM] Initialized.")
        print(f"[SLAM] LiDAR: {self.lidar_fov:.0f} deg FOV, "
              f"{self.lidar_npts} rays, "
              f"angle_min={math.degrees(self.lidar_a_min):.1f} deg")
        cam_str = (f"{self.cam.getWidth()}x{self.cam.getHeight()}"
                   if self.cam else "not found")
        dep_str = (f"{self.depth.getWidth()}x{self.depth.getHeight()}"
                   if self.depth else "not found")
        print(f"[SLAM] Camera: {cam_str}   Depth: {dep_str}")

    # intialize
    def _init_devices(self):
        r  = self.robot
        dn = DEVICE_NAMES

        # Motors (velocity-controlled)
        self.motors = []
        for key in ('motor_fl', 'motor_fr', 'motor_rl', 'motor_rr'):
            m = r.getDevice(dn[key])
            m.setPosition(float('inf'))
            m.setVelocity(0.0)
            self.motors.append(m)

        # Wheel position sensors
        self.enc = []
        for key in ('sensor_fl', 'sensor_fr', 'sensor_rl', 'sensor_rr'):
            s = r.getDevice(dn[key])
            s.enable(TIMESTEP)
            self.enc.append(s)

        # LiDAR
        self.lidar = r.getDevice(dn['lidar'])
        self.lidar.enable(TIMESTEP)
        fov   = abs(self.lidar.getFov())          # always positive
        npts  = self.lidar.getHorizontalResolution()
        self.lidar_a_min  = -fov / 2.0
        self.lidar_a_inc  =  fov / max(npts - 1, 1)  # always positive → CCW scan
        self.lidar_fov    =  math.degrees(fov)
        self.lidar_npts   =  npts

        # RGB camera
        self.cam = r.getDevice(dn['camera'])
        if self.cam:
            self.cam.enable(TIMESTEP)
        else:
            print("[SLAM] Warning: camera not found — dynamic filter disabled")

        # Depth (RangeFinder)
        self.depth = r.getDevice(dn['depth'])
        if self.depth:
            self.depth.enable(TIMESTEP)
        else:
            print("[SLAM] Warning: depth camera not found")

        # Dynamic filter (only if both sensors available)
        if self.cam and self.depth:
            self.dyn = DynamicFilter(
                cam_w   = self.cam.getWidth(),
                cam_h   = self.cam.getHeight(),
                cam_fov = self.cam.getFov(),
                depth_w = self.depth.getWidth(),
                depth_h = self.depth.getHeight(),
            )
        else:
            self.dyn = None

        # Display
        self.disp = r.getDevice(dn['display'])
        if not self.disp:
            print("[SLAM] Warning: display not found — add Display node to robot")

    # Odometry integration
    def _update_odom(self):
        vals = np.array([s.getValue() for s in self.enc])   # fl, fr, rl, rr

        if self.enc_prev is None:
            self.enc_prev = vals.copy()
            return

        delta       = vals - self.enc_prev
        self.enc_prev = vals.copy()

        # Average left (fl+rl) and right (fr+rr) encoder deltas
        # Encoder index mapping: fl=0, fr=1, rl=2, rr=3
        # Motor command _drive(left, right) sets: motors[0,2]=left, motors[1,3]=right
        # Turn-left command = left negative, right positive → d_right > d_left
        # Standard diff-drive: dtheta = (d_right - d_left) / WHEEL_BASE gives CCW(+)
        # BUT in this ROSbot the physical left/right encoder indices are swapped
        # relative to motor command order, so we use (d_left - d_right) to match:
        #   left turn → positive theta → heading moves toward +π/2 (north/up on map)
        d_left  = (delta[0] + delta[2]) * 0.5 * WHEEL_RADIUS
        d_right = (delta[1] + delta[3]) * 0.5 * WHEEL_RADIUS

        ds      = (d_left + d_right) * 0.5
        dtheta  = (d_left - d_right)  / WHEEL_BASE

        # Midpoint integration
        mid = self.pose[2] + dtheta * 0.5
        self.pose[0] += ds * math.cos(mid)
        self.pose[1] += ds * math.sin(mid)
        self.pose[2]  = angle_wrap(self.pose[2] + dtheta)

    # Wheel speed command
    def _drive(self, left, right):
        left  = max(-MAX_SPEED, min(MAX_SPEED, left))
        right = max(-MAX_SPEED, min(MAX_SPEED, right))
        self.motors[0].setVelocity(left)    # fl
        self.motors[1].setVelocity(right)   # fr
        self.motors[2].setVelocity(left)    # rl
        self.motors[3].setVelocity(right)   # rr

    def _should_add_node(self):
        if not self.graph.nodes:
            return True
        last = self.graph.nodes[-1]
        dist  = math.hypot(self.pose[0] - last[0], self.pose[1] - last[1])
        angle = abs(angle_wrap(self.pose[2] - last[2]))
        return dist > NODE_DIST_THRESH or angle > NODE_ANGLE_THRESH

    # Add node, edges, optional loop closure
    def _add_node(self, scan_pts_robot):
        pose = self.pose.copy()

        # ICP refinement vs. previous keyframe scan
        if self.prev_robot_scan is not None and len(scan_pts_robot) > 10:
            R, t, fitness = self.icp.match(scan_pts_robot, self.prev_robot_scan)
            if fitness < 0.25:
                dtheta = math.atan2(float(R[1, 0]), float(R[0, 0]))
                # Blend ICP correction with odometry (conservative)
                alpha  = max(0.0, 1.0 - fitness / 0.25) * 0.25
                pose[0] += float(t[0]) * alpha
                pose[1] += float(t[1]) * alpha
                pose[2]  = angle_wrap(pose[2] + dtheta * alpha)

        new_idx = self.graph.add_node(pose, scan_pts_robot)

        # Sequential odometry edge
        if new_idx > 0:
            prev_pose = self.graph.nodes[new_idx - 1]
            R_prev    = rot2(prev_pose[2])
            dt        = R_prev.T @ (pose[:2] - prev_pose[:2])
            dtheta    = angle_wrap(pose[2] - prev_pose[2])
            z         = np.array([dt[0], dt[1], dtheta])
            Omega     = np.diag([100.0, 100.0, 400.0])     # trust translation more
            self.graph.add_edge(new_idx - 1, new_idx, z, Omega, is_loop=False)

        # Loop closure search (DISABLED — false matches corrupt the map)
        # if new_idx >= LOOP_MIN_IDX_GAP:
        #     self._try_loop_closure(new_idx, scan_pts_robot, pose)

        # Periodic optimization (DISABLED while loop closure is off)
        # self.node_counter += 1
        # if self.node_counter % OPTIM_INTERVAL == 0:
        #     self.optim.optimize(self.graph)

        self.prev_robot_scan = scan_pts_robot
        self.display_dirty   = True

    def _try_loop_closure(self, new_idx, new_scan, new_pose):
        """
        For candidate nodes within LOOP_CLOSURE_RADIUS:
          1. Transform their robot-frame scan to the current robot frame.
          2. Run ICP.
          3. Accept only if fitness < LOOP_ICP_FITNESS AND the implied
             rotation correction is small (< LOOP_MAX_ROTATION).
             A large rotation from a nearby node is physically impossible
             and is the hallmark of a symmetric-environment false match.
        """
        # Use the raw odometry pose (self.pose) for distance checks,
        # not the ICP-blended pose, to avoid inconsistent edge measurements.
        query_pose = self.pose.copy()

        for ci in range(new_idx - LOOP_MIN_IDX_GAP):
            cand_pose = self.graph.nodes[ci]
            dist = math.hypot(query_pose[0] - cand_pose[0],
                              query_pose[1] - cand_pose[1])
            if dist > LOOP_CLOSURE_RADIUS:
                continue

            cand_scan = self.graph.scan_robot[ci]
            if cand_scan is None or len(cand_scan) < 10:
                continue

            # Bring candidate scan to world frame then to current robot frame
            cand_world = transform_pts(cand_scan, cand_pose)
            cand_local = local_pts(cand_world, query_pose)

            R, t, fitness = self.icp.match(new_scan, cand_local)

            # Reject: fitness too high
            if fitness > LOOP_ICP_FITNESS:
                continue

            dtheta = math.atan2(float(R[1, 0]), float(R[0, 0]))

            # Reject: ICP implies an implausibly large rotation correction.
            # Nearby nodes (small dist) should need almost no rotation fix.
            if abs(dtheta) > LOOP_MAX_ROTATION:
                print(f"[SLAM] Loop rejected {ci}<->{new_idx}: "
                      f"rotation {math.degrees(dtheta):.1f}° too large")
                continue

            # Reject: translation correction larger than the search radius
            # (ICP converged to a wrong minimum far from the true pose)
            if float(np.linalg.norm(t)) > LOOP_CLOSURE_RADIUS * 0.5:
                continue

            z     = np.array([float(t[0]), float(t[1]), dtheta])
            Omega = np.diag([500.0, 500.0, 1000.0])
            self.graph.add_edge(ci, new_idx, z, Omega, is_loop=True)
            print(f"[SLAM] Loop closure: {ci} <-> {new_idx}  "
                  f"dist={dist:.2f}m  ICP fitness={fitness:.4f}  "
                  f"rot={math.degrees(dtheta):.1f}deg")
            self.optim.optimize(self.graph, max_iter=20)
            self.display_dirty = True
            break   # one loop closure per keyframe

    # main step (call every simulation -> timestep)
    def step(self):
        # 1. Integrate wheel odometry
        self._update_odom()

        # 2. Raw LiDAR
        raw_ranges = list(self.lidar.getRangeImage())

        # 3. Reactive driving (uses raw scan to avoid real obstacles)
        vl, vr = self.driver.compute(
            raw_ranges, self.lidar_a_min, self.lidar_a_inc,
            (self.pose[0], self.pose[1]))
        self._drive(vl, vr)

        # 4. Only process scans for mapping when driving or paused (not turning/starting)
        can_map = (self.driver.state in (ExplorationDriver.STATE_DRIVING,
                                         ExplorationDriver.STATE_POST_TURN_PAUSE))
        if can_map and self._should_add_node():
            # 4a. Camera images for dynamic filter
            gray_img  = None
            depth_img = None

            if self.cam:
                img_bytes = self.cam.getImage()
                if img_bytes:
                    gray_img = bgra_to_gray(img_bytes,
                                            self.cam.getWidth(),
                                            self.cam.getHeight())

            if self.depth:
                depth_raw = self.depth.getRangeImage()
                if depth_raw:
                    depth_img = np.array(depth_raw, dtype=np.float32).reshape(
                        self.depth.getHeight(), self.depth.getWidth())

            # 4b. Dynamic object filtering on LiDAR
            if self.dyn and gray_img is not None:
                filt_ranges = self.dyn.filter_scan(
                    raw_ranges, self.lidar_a_min, self.lidar_a_inc,
                    gray_img, depth_img)
            else:
                filt_ranges = raw_ranges

            # 4c. Convert filtered scan to robot-frame point cloud and add node
            scan_pts = scan_to_points(filt_ranges, self.lidar_a_min, self.lidar_a_inc)
            self._add_node(scan_pts)

        # render display when something change
        if self.map_vis and self.display_dirty:
            self.map_vis.render(self.graph, self.pose)
            self.display_dirty = False


def main():
    robot = Robot()
    ctrl  = SLAMController(robot)
    print("[SLAM] Entering main loop — simulation running.")
    while robot.step(TIMESTEP) != -1:
        ctrl.step()

if __name__ == '__main__':
    main()