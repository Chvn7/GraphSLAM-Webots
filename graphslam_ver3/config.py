import numpy as np
import math

DEVICE_NAMES = {
    'motor_fl'  : 'fl_wheel_joint',
    'motor_fr'  : 'fr_wheel_joint',
    'motor_rl'  : 'rl_wheel_joint',
    'motor_rr'  : 'rr_wheel_joint',
    'sensor_fl' : 'front left wheel motor sensor',
    'sensor_fr' : 'front right wheel motor sensor',
    'sensor_rl' : 'rear left wheel motor sensor',
    'sensor_rr' : 'rear right wheel motor sensor',
    'lidar'     : 'laser',
    'camera'    : 'camera rgb',
    'depth'     : 'camera depth',
    'display'   : 'display',
}

TIMESTEP = 32
# ROSbot physical parameters
WHEEL_RADIUS    = 0.0425    # metres  (actual ROSbot wheel radius)
HALF_BASELINE   = 0.095     # metres  (half the axle distance)
YAW_CORRECTION  = 1.45      # empirical yaw correction factor
WHEEL_BASE      = 2.0 * HALF_BASELINE * YAW_CORRECTION   # effective track width ≈ 0.2755 m
MAX_SPEED       = 6.28      # rad/s

# Graph construction thresholds
NODE_DIST_THRESH    = 0.30   # m   — minimum travel before adding a new node
NODE_ANGLE_THRESH   = 0.20   # rad
LOOP_CLOSURE_RADIUS = 2.00   # m   — spatial search radius for loop closures
LOOP_MIN_IDX_GAP    = 15     # don't close loop between nodes closer than this in index
LOOP_MAX_ROTATION   = 0.6    # rad — reject loop ICP if it implies > this rotation (~34°)
LOOP_ICP_FITNESS    = 0.08   # m   — tighter ICP fitness threshold for loop closure
OPTIM_INTERVAL      = 5      # run Gauss-Newton every N new nodes

# ICP
ICP_ITERATIONS = 25
ICP_TOLERANCE  = 1e-4
ICP_MAX_DIST   = 0.50    # m — reject correspondences farther than this

# Optical flow / dynamic filter
FLOW_GRID_STEP   = 10    # px — grid spacing for LK sampling
FLOW_WIN_HALF    = 5     # px — LK window half-size
FLOW_DYN_THRESH  = 3.5   # px — motion > ego_motion + this → dynamic
DEPTH_DYN_THRESH = 0.15  # m  — depth frame-to-frame change → dynamic

# Camera-LiDAR extrinsic offset (approximate — tune to your robot geometry)
CAM_HEIGHT_ABOVE_LIDAR = 0.05   # m — camera is this high above lidar plane
CAM_FORWARD_OFFSET     = 0.02   # m — camera is this far forward of lidar

DISP_SIZE = 600          # pixels (must match Display node width/height)
MAP_SCALE = 40.0         # pixels per metre
NODE_SIZE = 8            # triangle size in pixels
