#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PointStamped
import math

class PersonFollower(Node):
    def __init__(self):
        super().__init__('person_follower')
        self.sub_person = self.create_subscription(PointStamped, '/person_position', self.person_cb, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        self.desired_distance = 0.5
        self.linear_k = 0.5          
        self.angular_k = 1.0         
        self.max_linear_speed = 0.3
        self.max_angular_speed = 1.0

        self.get_logger().info("Person follower started (no obstacle avoidance).")

    def person_cb(self, msg: PointStamped):

        x = msg.point.x
        z = msg.point.z

    
        angle_to_target = math.atan2(x, z)

        distance_error = z - self.desired_distance

        cmd = Twist()

        
        cmd.angular.z = -self.angular_k * angle_to_target  
        cmd.angular.z = max(-self.max_angular_speed, min(self.max_angular_speed, cmd.angular.z))

    
        if abs(angle_to_target) < math.radians(30):  
            cmd.linear.x = self.linear_k * distance_error
            cmd.linear.x = max(-self.max_linear_speed, min(self.max_linear_speed, cmd.linear.x))
        else:
            cmd.linear.x = 0.0

        self.pub_cmd.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = PersonFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
