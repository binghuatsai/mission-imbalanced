import sys, time, rclpy, cv2
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
topic, out, timeout = sys.argv[1], sys.argv[2], float(sys.argv[3])
rclpy.init(); n = Node('hua_grab'); br = CvBridge(); got = []; t0 = time.time(); stamps = []
def cb(m):
    stamps.append(time.time())
    if not got:
        img = br.imgmsg_to_cv2(m, desired_encoding='bgr8' if m.encoding not in ('16UC1', 'mono16') else 'passthrough')
        if img.dtype != 'uint8':
            img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, img.max()))
        cv2.imwrite(out, img); got.append((m.width, m.height, m.encoding))
n.create_subscription(Image, topic, cb, qos_profile_sensor_data)
while time.time() - t0 < timeout and len(stamps) < 60:
    rclpy.spin_once(n, timeout_sec=0.1)
fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 2 else 0
print('RESULT', topic, got, f'fps~{fps:.1f}')
