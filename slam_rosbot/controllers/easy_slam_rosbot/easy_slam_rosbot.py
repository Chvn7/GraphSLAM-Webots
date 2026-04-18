from controller import Robot
import math
import numpy as np
import matplotlib.pyplot as plt

TIME_STEP = 32
MAX_SPEED = 6.0 
WHEEL_RADIUS = 0.0425
HALF_BASELINE = 0.095

YAW_CORRECTION = 1.45 
EFFECTIVE_TRACK_WIDTH = (2.0 * HALF_BASELINE) * YAW_CORRECTION

MAP_SIZE = 10.0 
MAP_RES = 0.1 
GRID_WIDTH = int(MAP_SIZE / MAP_RES)

STATE_START_PAUSE = 0
STATE_DRIVING = 1
STATE_TURNING = 2
STATE_POST_TURN_PAUSE = 3

robot = Robot()

motor_names = ['fl_wheel_joint', 'fr_wheel_joint', 'rl_wheel_joint', 'rr_wheel_joint']
sensor_names = ['front left wheel motor sensor', 'front right wheel motor sensor',
                'rear left wheel motor sensor', 'rear right wheel motor sensor']
lidar_name = 'laser'

motors = []
for name in motor_names:
    motor = robot.getDevice(name)
    motor.setPosition(float('inf')) 
    motor.setVelocity(0.0)
    motors.append(motor)

sensors = []
for name in sensor_names:
    sensor = robot.getDevice(name)
    sensor.enable(TIME_STEP)
    sensors.append(sensor)

lidar = robot.getDevice(lidar_name) 
lidar.enable(TIME_STEP)
lidar.enablePointCloud()

pose_x, pose_y, pose_theta = 0.0, 0.0, 0.0
last_ps_values = [0.0, 0.0, 0.0, 0.0]
step_counter = 0

robot_state = STATE_START_PAUSE
pause_timer = 80  

occupancy_grid = np.zeros((GRID_WIDTH, GRID_WIDTH), dtype=float)

def world_to_grid(x, y):
    gx = int((x + MAP_SIZE / 2.0) / MAP_RES)
    gy = int((y + MAP_SIZE / 2.0) / MAP_RES)
    gx = max(0, min(GRID_WIDTH - 1, gx))
    gy = max(0, min(GRID_WIDTH - 1, gy))
    return gx, gy

def bresenham(x0, y0, x1, y1):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy

plt.ion()
fig, ax = plt.subplots(figsize=(8, 8)) 
grid_img = ax.imshow(np.full((GRID_WIDTH, GRID_WIDTH), 0.5), cmap='gray', 
                     vmin=0.0, vmax=1.0, origin='lower', extent=[-5, 5, -5, 5])
robot_marker, = ax.plot(pose_x, pose_y, 'ro', markersize=6, label="ROSbot")

ax.set_xlim(-5.5, 5.5)
ax.set_ylim(-5.5, 5.5)
ax.grid(True, color='cyan', linestyle='-', linewidth=0.2) 
plt.title("cccupancy grid SLAM")
plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")
plt.legend(loc="upper right")

robot.step(TIME_STEP)
last_ps_values = [s.getValue() for s in sensors]

while robot.step(TIME_STEP) != -1:
    
    # localization (odometry)
    current_ps_values = [s.getValue() for s in sensors]
    
    diff_fl = current_ps_values[0] - last_ps_values[0]
    diff_fr = current_ps_values[1] - last_ps_values[1]
    diff_rl = current_ps_values[2] - last_ps_values[2]
    diff_rr = current_ps_values[3] - last_ps_values[3]
    last_ps_values = current_ps_values
    
    dist_l = ((diff_fl + diff_rl) / 2.0) * WHEEL_RADIUS
    dist_r = ((diff_fr + diff_rr) / 2.0) * WHEEL_RADIUS
    
    delta_d = (dist_l + dist_r) / 2.0
    delta_theta = (dist_r - dist_l) / EFFECTIVE_TRACK_WIDTH
    
    pose_x += delta_d * math.cos(pose_theta + delta_theta / 2.0)
    pose_y += delta_d * math.sin(pose_theta + delta_theta / 2.0)
    pose_theta += delta_theta
    pose_theta = (pose_theta + math.pi) % (2 * math.pi) - math.pi
    
    # lidar detection
    range_image = lidar.getRangeImage()
    fov = lidar.getFov()
    res = lidar.getHorizontalResolution()
    
    vision_window = int(res * (40.0 / 360.0)) 
    mid_idx = int(res / 2)
    start_idx = max(0, mid_idx - int(vision_window / 2))
    end_idx = min(res, mid_idx + int(vision_window / 2))
    
    front_cone_distances = [r for r in range_image[start_idx:end_idx] if r != float('inf') and r > 0.05]
    if len(front_cone_distances) > 0:
        min_front_dist = min(front_cone_distances)
    else:
        min_front_dist = float('inf')
        
    if robot_state == STATE_START_PAUSE:
        pause_timer -= 1
        if pause_timer <= 0:
            robot_state = STATE_DRIVING

    elif robot_state == STATE_DRIVING:
        if min_front_dist < 0.7:
            robot_state = STATE_TURNING

    elif robot_state == STATE_TURNING:
        if min_front_dist > 1.2:
            robot_state = STATE_POST_TURN_PAUSE
            pause_timer = 45 

    elif robot_state == STATE_POST_TURN_PAUSE:
        pause_timer -= 1
        if pause_timer <= 0:
            robot_state = STATE_DRIVING
    
    if robot_state != STATE_TURNING and step_counter % 5 == 0:
        
        is_paused = (robot_state == STATE_START_PAUSE or robot_state == STATE_POST_TURN_PAUSE)
        hit_score = 4.0 if is_paused else 2.0
        miss_score = 2.0 if is_paused else 1.0

        robot_gx, robot_gy = world_to_grid(pose_x, pose_y)
        for i in range(0, len(range_image), 4): 
            r = range_image[i]
            if r != float('inf') and 0.1 < r < lidar.getMaxRange():
                
                alpha = -(i - res / 2.0) * (fov / res) 
                global_angle = pose_theta + alpha
                
                obs_x = pose_x + r * math.cos(global_angle)
                obs_y = pose_y + r * math.sin(global_angle)
                obs_gx, obs_gy = world_to_grid(obs_x, obs_y)
                
                cells = list(bresenham(robot_gx, robot_gy, obs_gx, obs_gy))
                
                for cx, cy in cells[:-1]:
                    occupancy_grid[cy, cx] -= miss_score
                    
                occupancy_grid[obs_gy, obs_gx] += hit_score 
        
        np.clip(occupancy_grid, -10.0, 10.0, out=occupancy_grid)
                
    if step_counter % 20 == 0:
        vis_grid = np.full((GRID_WIDTH, GRID_WIDTH), 0.5) 
        vis_grid[occupancy_grid < -2] = 1.0 
        vis_grid[occupancy_grid > 2] = 0.0  
        
        grid_img.set_data(vis_grid)
        robot_marker.set_data([pose_x], [pose_y])
        
        if robot_state == STATE_TURNING:
            robot_marker.set_color('yellow') 
        elif robot_state == STATE_DRIVING:
            robot_marker.set_color('red')    
        else:
            robot_marker.set_color('green')  
            
        plt.pause(0.001)

    # turn/move/stop robot
    if robot_state == STATE_TURNING:
        left_speed = -MAX_SPEED * 0.5
        right_speed = MAX_SPEED * 0.5
    elif robot_state == STATE_DRIVING:
        left_speed = MAX_SPEED * 0.7
        right_speed = MAX_SPEED * 0.7
    else: 
        left_speed = 0.0
        right_speed = 0.0

    motors[0].setVelocity(left_speed)  
    motors[2].setVelocity(left_speed)  
    motors[1].setVelocity(right_speed) 
    motors[3].setVelocity(right_speed) 
    
    step_counter += 1