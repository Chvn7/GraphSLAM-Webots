import math
import matplotlib.pyplot as plt
from controller import Robot

class ROSbotGraphSLAM:
    def __init__(self):
        self.robot = Robot()
        self.timestep = int(self.robot.getBasicTimeStep())
        
   
        self.lidar = self.robot.getDevice("laser")
        if not self.lidar:
            self.lidar = self.robot.getDevice("rplidar")
        if self.lidar:
            self.lidar.enable(self.timestep)
            self.lidar_fov = self.lidar.getFov()
            self.lidar_max_range = self.lidar.getMaxRange()

        motor_names = ['fl_wheel_joint', 'fr_wheel_joint', 'rl_wheel_joint', 'rr_wheel_joint']
        sensor_names = ['front left wheel motor sensor', 'front right wheel motor sensor',
                        'rear left wheel motor sensor', 'rear right wheel motor sensor']
        
        self.motors = [self.robot.getDevice(name) for name in motor_names]
        self.sensors = [self.robot.getDevice(name) for name in sensor_names]
        
        for m in self.motors:
            m.setPosition(float('inf'))
            m.setVelocity(0.0)
        for s in self.sensors:
            s.enable(self.timestep)

       
        self.wheel_radius, self.wheel_base = 0.0425, 0.192
        self.prev_sensor_vals = [0.0] * 4
        self.acc_dist = 0.0
        self.acc_turn = 0.0
        
   
        self.nodes = [[0.0, 0.0, 0.0]] 
        self.edges = []               
        self.latest_ranges = []

        self.loop_threshold = 0.4 
        self.min_node_gap = 35

    def calculate_odometry(self):
        curr = [s.getValue() for s in self.sensors]
        d_l = ((curr[0]-self.prev_sensor_vals[0]) + (curr[2]-self.prev_sensor_vals[2]))/2 * self.wheel_radius
        d_r = ((curr[1]-self.prev_sensor_vals[1]) + (curr[3]-self.prev_sensor_vals[3]))/2 * self.wheel_radius
        self.prev_sensor_vals = curr
        return (d_l + d_r)/2.0, (d_r - d_l)/self.wheel_base

    def save_graph_image(self):
     
        plt.figure(figsize=(12, 12))
        
       
        if self.latest_ranges:
            angle_step = self.lidar_fov / len(self.latest_ranges)
            last_node = self.nodes[-1]
            
            laser_x, laser_y = [], []
            for i, dist in enumerate(self.latest_ranges):
                if 0.1 < dist < self.lidar_max_range: 
                   
                    angle = (i * angle_step) - (self.lidar_fov / 2) + last_node[2]
                    laser_x.append(last_node[0] + dist * math.cos(angle))
                    laser_y.append(last_node[1] + dist * math.sin(angle))
            
            plt.scatter(laser_x, laser_y, color='gray', s=2, alpha=0.3, label='Lidar Map')

        xs = [n[0] for n in self.nodes]
        ys = [n[1] for n in self.nodes]
        
     
        plt.plot(xs, ys, color='black', linewidth=1, alpha=0.2)
        for e in self.edges:
            if e.get('type') == 'LOOP':
                p1, p2 = self.nodes[e['from']], self.nodes[e['to']]
                plt.plot([p1[0], p2[0]], [p1[1], p2[1]], color='red', linewidth=0.8, alpha=0.4)
        
        plt.scatter(xs, ys, color='blue', s=6, label='Robot Poses')
        plt.scatter(xs[-1], ys[-1], color='green', s=120, marker='*', label='Current Robot')

        plt.title(f"Optimized SLAM & Laser Map (Nodes: {len(self.nodes)})")
        plt.xlabel("X Position (meters)"); plt.ylabel("Y Position (meters)")
        plt.axis('equal'); plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend(loc='upper right')
        
        plt.savefig("slam_graph_output.png")
        plt.close()
        print(f"Map updated: Showing entire room at {len(self.nodes)} nodes.")

    def find_loop_closure(self):
        curr = self.nodes[-1]
        found = False
        for i in range(len(self.nodes) - self.min_node_gap):
            past = self.nodes[i]
            dist = math.sqrt((curr[0]-past[0])**2 + (curr[1]-past[1])**2)
            if dist < self.loop_threshold:
                self.edges.append({'from': len(self.nodes)-1, 'to': i, 'type': 'LOOP'})
                found = True
        return found

    def optimize_graph(self, iterations=50):
        if not self.edges: return
        for _ in range(iterations):
            for edge in self.edges:
                i, j = edge['from'], edge['to']
                if j == 0: continue 
                xi, yi = self.nodes[i][0], self.nodes[i][1]
                xj, yj = self.nodes[j][0], self.nodes[j][1]
                
                if edge.get('type') == 'LOOP':
                    target_x, target_y = xi, yi
                    weight = 0.4
                else:
                    dx, _, _ = edge.get('transform', (0,0,0))
                    target_x = xi + dx * math.cos(self.nodes[i][2])
                    target_y = yi + dx * math.sin(self.nodes[i][2])
                    weight = 0.2 

                self.nodes[j][0] += (target_x - xj) * weight
                self.nodes[j][1] += (target_y - yj) * weight

    def run(self):
        print("Starting SLAM. Lidar Mapping active.")
        while self.robot.step(self.timestep) != -1:
            # 1. Obstacle Avoidance
            self.latest_ranges = self.lidar.getRangeImage()
            mid = len(self.latest_ranges) // 2
            if min(self.latest_ranges[mid-30 : mid+30]) < 0.45:
                l_v, r_v = -1.1, 1.1 
            else:
                l_v, r_v = 1.3, 1.3  
            
            for i, v in enumerate([l_v, r_v, l_v, r_v]):
                self.motors[i].setVelocity(v)

            dx, d_th = self.calculate_odometry()
            self.acc_dist += abs(dx)
            self.acc_turn += abs(d_th)
            
            if self.acc_dist > 0.02 or self.acc_turn > 0.02:
                last = self.nodes[-1]
                self.nodes.append([last[0] + dx*math.cos(last[2]), last[1] + dx*math.sin(last[2]), last[2] + d_th])
                self.edges.append({'from': len(self.nodes)-2, 'to': len(self.nodes)-1, 'transform': (dx, 0, d_th), 'type': 'ODOM'})
                self.acc_dist = 0.0; self.acc_turn = 0.0
                
                if len(self.nodes) % 15 == 0:
                    if self.find_loop_closure():
                        self.optimize_graph()
                    self.save_graph_image()

if __name__ == "__main__":
    controller = ROSbotGraphSLAM()
    controller.run()