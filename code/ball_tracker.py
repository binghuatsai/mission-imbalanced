"""ball_tracker: arm USB camera -> ball position on the plate -> /tray/ball (for B3, mode:=ball).

Run (inside the jetauto container; usb_cam.launch.py must NOT be running, it holds the camera):
  python3 ball_tracker.py
  python3 ball_tracker.py --ros-args -p camera:=''            # old way: images from usb_cam's topic
  python3 ball_tracker.py --ros-args -p debug_jpg:=/tmp/ball_debug.jpg      # also save annotated frames

Publishes
  /tray/ball     geometry_msgs/PointStamped  x forward, y left [m] from the plate centre;
                 header.stamp = IMAGE CAPTURE time; NaN when the ball is not seen
                 (or when there is no calibration file yet)
  /tray/ball_px  geometry_msgs/PointStamped  raw detection: x = u, y = v, z = radius [px]
Needs ball_map.json (same folder) from ball_calib.py.

【中文導讀】
  1. 直接從 /dev/video0 讀最新的一張（不經過 usb_cam，見 Camera）→ ball_detect.detect_ball 用顏色找球 → 得到 (u, v, r) 像素
  2. 用校正檔 ball_map.json 換算成板子座標 (x 前, y 左)，單位公尺，原點 = 板子中心
  3. 發布 /tray/ball，時間戳記用「拍照的時間」（相機訊息的 header.stamp），
     控制器（tray_control.py 的 BallEstimator）會自己補償延遲
  4. 每 2 秒印一次：每秒幾張、找到球的比例、處理時間、從拍照到送出位置的延遲、目前球的位置
"""
import os
# 中文：要在 import numpy 之前設定。numpy 的矩陣運算預設會開 4 個執行緒忙等，B4 的小網路在 Jetson 上
# 因此吃掉 2.2 個核心、IMU 掉到 34 Hz；只用一個執行緒反而快 14 倍、只要 1.6 %（2026-12-11 實測）。
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import math
import sys
import threading
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ball_detect import DEFAULT_DETECT, BallMap, detect_ball, draw  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class Camera:
    """Reads the camera directly and always hands out the NEWEST frame with its capture time.

    中文：2026-12-11 實測 usb_cam 的畫面晚了 200 ms：它處理得比相機拍得慢，驅動裡的 4 張緩衝一直是滿的，
    拿到的永遠是最舊的那張。這裡用一個執行緒一直讀、只留最新一張，延遲就只剩拍照 + 傳輸。"""

    def __init__(self, device, log):
        self.device, self.log = device, log
        self.cond, self.frame, self.running = threading.Condition(), None, True
        self.cap = self.open()
        if not self.cap.isOpened():
            raise RuntimeError(f'cannot open {device}: is usb_cam.launch.py (or another program) using it?')
        threading.Thread(target=self.loop, daemon=True).start()

    def open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def loop(self):
        while self.running:
            ok, img = self.cap.read()
            if not ok:
                self.log.error(f'{self.device}: no image, reopening')
                self.cap.release()
                time.sleep(0.5)
                self.cap = self.open()
                continue
            # 驅動給的拍照時間（開機後的單調時鐘，ms）→ 換成現在的系統時間
            now, mono = time.time(), time.monotonic()
            age = mono - self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            known = 0.0 <= age < 1.0
            with self.cond:
                self.frame = (img, now - (age if known else 0.033), known)
                self.cond.notify()

    def wait_new(self, timeout=1.0):
        """Newest frame not handed out yet -> (image, capture time, time is from the driver) or None."""
        with self.cond:
            if self.frame is None:
                self.cond.wait(timeout)
            f, self.frame = self.frame, None
            return f


class BallTracker(Node):
    def __init__(self):
        super().__init__('ball_tracker')
        p = self.declare_parameter
        self.image_topic = p('image_topic', '/usb_cam/image_raw').value
        self.device = p('camera', '/dev/video0').value         # '' = use image_topic (usb_cam) instead
        # A detection off the plate (hand, background) must never reach the controller.
        # 中文：算出來不在板子上的位置一定是抓錯（例如手），改送 NaN。板子半長 0.10、半寬 0.155，多留 2 cm。
        self.max_x = p('max_x', 0.12).value
        self.max_y = p('max_y', 0.175).value
        self.map_file = p('map_file', os.path.join(HERE, 'ball_map.json')).value
        # 'header' = use the camera's capture time; 'receive' = time the image arrived
        # (use 'receive' only if the camera driver leaves header.stamp at 0)
        self.stamp_source = p('stamp_source', 'header').value
        self.debug_jpg = p('debug_jpg', '').value          # '' = off; else save every debug_every s
        self.debug_every = p('debug_every', 0.5).value
        # 2026-12-09: a ball cut off by the image border (too close to the camera, or at the side of the
        # view) gives a wrong radius -> wrong distance. Publish NaN then, like the simulation's camera model.
        # 中文：球被畫面邊緣切到時半徑量不準（前後距離就錯），改送 NaN，和模擬的相機模型一樣。
        self.reject_border = p('reject_border', True).value
        # 顏色門檻也可以從參數改：-p s_lo:=110 之類（預設值見 ball_detect.DEFAULT_DETECT）
        self.det_cfg = {k: p(k, v).value for k, v in DEFAULT_DETECT.items()}

        self.map = None
        if os.path.exists(self.map_file):
            self.map, info = BallMap.load(self.map_file)
            self.get_logger().info(f'calibration {self.map_file}: rms {1000 * (self.map.rms or 0):.1f} mm, '
                                   f'{info.get("n_points", "?")} points')
        else:
            self.get_logger().warn(f'NO calibration ({self.map_file}): publishing NaN on /tray/ball, '
                                   'pixels on /tray/ball_px. Run ball_calib.py first.')

        self.br = CvBridge()
        self.pub = self.create_publisher(PointStamped, '/tray/ball', 10)
        self.pub_px = self.create_publisher(PointStamped, '/tray/ball_px', 10)
        if not self.device:
            latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)   # 只要最新的，不排隊
            self.create_subscription(Image, self.image_topic, self.on_image, latest)
        self.create_timer(2.0, self.report)
        self.n = self.n_found = 0
        self.proc_ms, self.ages = [], []
        self.last_xy = None
        self.last_debug = 0.0
        self.warned = False
        self.t_report = self.now()
        if self.device:
            self.cam = Camera(self.device, self.get_logger())
            threading.Thread(target=self.camera_loop, daemon=True).start()
        self.get_logger().info(f'reading {self.device or self.image_topic}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_image(self, msg: Image):
        t_img = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.stamp_source != 'header' or t_img <= 0:
            t_img = self.now()
        self.process(self.br.imgmsg_to_cv2(msg, desired_encoding='bgr8'), t_img)

    def camera_loop(self):
        while rclpy.ok():
            f = self.cam.wait_new()
            if f is None:
                continue
            img, t_img, known = f
            if not known and not self.warned:
                self.warned = True
                self.get_logger().warn('the driver gives no capture time: assuming 33 ms')
            try:
                self.process(img, t_img)
            except Exception as e:
                if rclpy.ok():                      # 關程式時 publisher 會先消失，不算錯
                    self.get_logger().error(f'ball tracking failed: {e}')

    def process(self, img, t_img):
        """One image (BGR) taken at t_img [s] -> /tray/ball, /tray/ball_px."""
        t_recv = self.now()
        t0 = time.perf_counter()
        det = detect_ball(img, self.det_cfg)
        out = PointStamped()
        out.header.stamp = Time(nanoseconds=int(t_img * 1e9)).to_msg()
        out.header.frame_id = 'tray'
        px = PointStamped()
        px.header = out.header

        nan = float('nan')
        usable = det is not None and not (self.reject_border and det['touches_border'])
        if usable and self.map is not None:
            x, y = self.map(det['u'], det['v'], det['r'])
            usable = abs(x) <= self.max_x and abs(y) <= self.max_y
        if usable and self.map is not None:
            out.point.x, out.point.y = x, y
            self.last_xy = (x, y)
        else:
            out.point.x = out.point.y = nan
        if det is not None:
            px.point.x, px.point.y, px.point.z = det['u'], det['v'], det['r']
            self.n_found += usable
        else:
            px.point.x = px.point.y = px.point.z = nan
        self.pub.publish(out)
        self.pub_px.publish(px)
        self.n += 1
        self.ages.append(self.now() - t_img)      # 拍照 → 位置送出去（含偵測）
        self.proc_ms.append(1000 * (time.perf_counter() - t0))

        if self.debug_jpg and t_recv - self.last_debug > self.debug_every:
            self.last_debug = t_recv
            txt = 'no ball'
            if det is not None:
                txt = f"u {det['u']:.0f} v {det['v']:.0f} r {det['r']:.0f}px"
                if self.map is not None:
                    txt += f"  x {100 * out.point.x:+.1f} y {100 * out.point.y:+.1f} cm"
            cv2.imwrite(self.debug_jpg, draw(img, det, txt))

    def report(self):
        if self.n == 0:
            self.t_report = self.now()
            self.get_logger().warn(f'no images from {self.device or self.image_topic}')
            return
        fps = self.n / max(self.now() - self.t_report, 1e-3)
        self.t_report = self.now()
        found = 100.0 * self.n_found / self.n
        proc = sum(self.proc_ms) / len(self.proc_ms)
        age = f'{1000 * sum(self.ages) / len(self.ages):.0f} ms' if self.ages else 'n/a'
        pos = (f'x {100 * self.last_xy[0]:+.1f} y {100 * self.last_xy[1]:+.1f} cm'
               if self.last_xy and self.map is not None else '-')
        self.get_logger().info(f'{fps:4.1f} fps  found {found:3.0f}%  proc {proc:4.1f} ms  '
                               f'capture->out {age}  ball {pos}')
        self.n = self.n_found = 0
        self.proc_ms, self.ages = [], []
        self.last_xy = None


def main():
    rclpy.init()
    node = BallTracker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    if node.device:                  # 先停讀相機的執行緒再關，不然結束時會 core dumped
        node.cam.running = False
        time.sleep(0.3)
        node.cam.cap.release()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
