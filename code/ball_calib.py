"""Calibrate the ball tracker: put the ball at known spots on the plate, press Enter at each.

Inside the jetauto container, camera running (`ros2 launch peripherals usb_cam.launch.py`),
arm at home, plate level, nothing moving:
  python3 ball_calib.py --tune            # 1) check the colour mask: writes /tmp/ball_tune.jpg every s
  python3 ball_calib.py                   # 2) calibrate (default grid), writes ball_map.json
  python3 ball_calib.py --xs -3 0 3 6 8 --ys -5 0 5     # custom grid, cm
  python3 ball_calib.py --refit           # refit from the saved points (ball_calib_points.json)

Plate coordinates (same as the controller and the sim):
  origin = plate CENTRE, x = forward (away from the camera), y = LEFT (seen from behind the robot).
  With a ruler: x = 10 - (ball centre to FRONT edge), y = 15.5 - (ball centre to LEFT edge)  [cm]
  (plate 20 cm forward x 31 cm left/right; change --plate if not)

【中文導讀】
校正 = 告訴程式「球在板子上這些已知位置時，畫面上看起來長怎樣」，之後就能反推。
  1. 程式依序說「把球放在 x = .. cm, y = .. cm」，你用尺量好放上去，按 Enter
  2. 程式收 15 張畫面，取中位數得到 (u, v, r)，並把那張畫面存成 /tmp/calib_XX.jpg
     看不到球（例如太靠近相機的角落）就輸入 s 跳過；球還在滾（u 或 r 變化 > 2 px）不會收
  球放不住：在每個量好的點貼一小圈膠帶（黏面朝外捲成環，或雙面膠）、或一小坨黏土，
  球放上去就不會滾；墊高 1–2 mm 只影響球在畫面的高度 v，換算沒有用到 v，沒關係
  3. 全部量完用最小平方法擬合（ball_detect.BallMap），印出每個點的誤差，存成 ball_map.json
量到的點也會存進 ball_calib_points.json，之後可以 --refit 重算，不用重量。
2026-12-09：球被畫面邊緣切到（太靠近相機、或在視野兩側）時半徑量不準，這種點不拿去擬合，
而是記在 ball_calib_blind.json（連同跳過的點）：這些點剛好量出「近距離盲區」和實際的水平視野，
要拿回模擬裡更新 cam_min_dist、cam_hfov_deg。
2026-12-11：板子是前後 20 cm、左右 31 cm（之前這裡寫反了），12/4 量的 ball_calib_points.json 不能用，要重量。
"""
import argparse
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ball_detect import BallMap, detect_ball, draw  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
POINTS = os.path.join(HERE, 'ball_calib_points.json')
BLIND = os.path.join(HERE, 'ball_calib_blind.json')
MAP = os.path.join(HERE, 'ball_map.json')
# Default spots (x, y) [cm]. 中文：2026-12-11 在車上量的：鏡頭在板子中心後面約 11.5 cm、水平視野約 66°，
# 所以靠近相機的地方只看得到中間一小條，越前面看得到的越寬。看不到的點就不放進來了。
GRID = [(x, y) for x, ys in ((-3, (-2, 0, 2)), (-1.5, (-3, 0, 3)), (0, (-5, -2.5, 0, 2.5, 5)),
                             (3, (-6, -3, 0, 3, 6)), (6, (-7.5, -4, 0, 4, 7.5)), (8, (-8, -4, 0, 4, 8)))
        for y in ys]


class Grabber(Node):
    """Keeps the latest image (thread-safe)."""

    def __init__(self, topic):
        super().__init__('ball_calib')
        self.br, self.lock, self.img, self.count = CvBridge(), threading.Lock(), None, 0
        self.create_subscription(Image, topic, self.cb, qos_profile_sensor_data)

    def cb(self, msg):
        img = self.br.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        with self.lock:
            self.img, self.count = img, self.count + 1

    def latest(self):
        with self.lock:
            return self.img, self.count

    def collect(self, n=15, timeout=5.0):
        """n new detections -> median (u, v, r), last image, how many had a ball."""
        dets, last, (_, c0), t0 = [], None, self.latest(), time.time()
        border = 0
        seen = c0
        while len(dets) < n and time.time() - t0 < timeout:
            img, c = self.latest()
            if c == seen:
                time.sleep(0.01)
                continue
            seen, last = c, img
            d = detect_ball(img)
            if d is not None:
                dets.append((d['u'], d['v'], d['r']))
                border += bool(d['touches_border'])
        if len(dets) < n // 2:
            return None, last, len(dets)
        if border > len(dets) // 2:
            return 'border', last, len(dets)
        D = np.array(dets)
        # 中文：球還在滾就不收（u 或 r 在這 15 張裡變化超過 2 px）
        if np.ptp(D[:, 0]) > 2.0 or np.ptp(D[:, 2]) > 2.0:
            return 'moving', last, len(dets)
        return tuple(np.median(D, axis=0)), last, len(dets)


def fit_and_save(points, plate):
    pix = [p['px'] for p in points]
    xy = [(p['x_cm'] / 100, p['y_cm'] / 100) for p in points]
    if len(points) < 8:
        print(f'only {len(points)} points: need at least 8 (15+ recommended)')
        return
    m = BallMap.fit(pix, xy)
    print('\n point (cm)      pixels u, v, r          fit error (mm)')
    for p, e in zip(points, m.residuals):
        print(f"  ({p['x_cm']:+5.1f}, {p['y_cm']:+5.1f})   {p['px'][0]:6.1f} {p['px'][1]:6.1f} {p['px'][2]:6.1f}"
              f"     dx {1000 * e[0]:+5.1f}  dy {1000 * e[1]:+5.1f}")
    print(f'\nRMS error {1000 * m.rms:.1f} mm over {len(points)} points '
          '(< 5 mm good; a single big one = ball misplaced, redo that point)')
    # 中文：留一驗證。每次拿掉一點、用其他點擬合，再預測那一點；這才是真正用起來的誤差（尤其是邊緣的點）。
    loo = []
    for k in range(len(points)):
        mk = BallMap.fit(pix[:k] + pix[k + 1:], xy[:k] + xy[k + 1:])
        loo.append(np.hypot(*np.subtract(mk(*pix[k]), xy[k])))
    worst = points[int(np.argmax(loo))]
    print(f'leave-one-out error: RMS {1000 * np.sqrt(np.mean(np.square(loo))):.1f} mm, worst {1000 * max(loo):.1f} mm '
          f"at ({worst['x_cm']:+.1f}, {worst['y_cm']:+.1f})")
    m.save(MAP, {'n_points': len(points), 'plate_cm': plate,
                 'date': time.strftime('%Y-%m-%d %H:%M'), 'frame': 'x forward, y left, from plate centre'})
    print('saved', MAP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tune', action='store_true', help='only show detection + mask in /tmp/ball_tune.jpg')
    ap.add_argument('--refit', action='store_true', help=f'refit from {POINTS}, no camera needed')
    ap.add_argument('--xs', type=float, nargs='+', help='cm, forward (with --ys: a full grid instead of GRID)')
    ap.add_argument('--ys', type=float, nargs='+', help='cm, left')
    ap.add_argument('--plate', type=float, nargs=2, default=[20, 31], help='plate size forward, left/right (cm)')
    ap.add_argument('--topic', default='/usb_cam/image_raw')
    args = ap.parse_args()
    L, W = args.plate

    if args.refit:
        with open(POINTS) as fh:
            fit_and_save(json.load(fh), args.plate)
        return

    rclpy.init()
    node = Grabber(args.topic)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    t0 = time.time()
    while node.latest()[0] is None:
        if time.time() - t0 > 5:
            sys.exit(f'no images on {args.topic}: is usb_cam.launch.py running?')
        time.sleep(0.1)

    if args.tune:
        print('writing /tmp/ball_tune.jpg every second (left: detection, right: colour mask). Ctrl+C to stop.')
        try:
            while True:
                img, _ = node.latest()
                det, mask = detect_ball(img, return_mask=True)
                txt = f"u {det['u']:.0f} v {det['v']:.0f} r {det['r']:.1f}px" if det else 'no ball'
                print(txt)
                cv2.imwrite('/tmp/ball_tune.jpg', np.hstack([draw(img, det, txt),
                                                            cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
                time.sleep(1.0)
        except KeyboardInterrupt:
            return

    grid = [(x, y) for x in args.xs for y in args.ys] if args.xs and args.ys else GRID
    print(f'{len(grid)} spots. Plate {L:.0f} x {W:.0f} cm, origin = centre, x forward, y LEFT.')
    print('For each spot: place the ball, take your hand away, press Enter.  s = skip, b = back (redo the previous one), q = finish now.\n')
    points, blind = [], []

    def save_blind(x, y, why):
        blind.append({'x_cm': x, 'y_cm': y, 'why': why})
        with open(BLIND, 'w') as fh:
            json.dump(blind, fh, indent=1)

    i = 0
    while i < len(grid):
        x, y = grid[i]
        front, left = L / 2 - x, W / 2 - y        # L = forward, W = left/right
        while True:
            ans = input(f'[{i + 1}/{len(grid)}] ball at x {x:+.1f}, y {y:+.1f} cm '
                        f'(centre {front:.1f} cm from FRONT edge, {left:.1f} cm from LEFT edge) > ').strip().lower()
            if ans == 's':
                save_blind(x, y, 'skipped (not visible)')
                break
            if ans in ('q', 'b'):
                break
            px, img, n_ok = node.collect()
            if px == 'border':
                print('   ball cut off by the image border here: recorded as blind (not used in the fit)')
                save_blind(x, y, 'touches the image border')
                break
            if isinstance(px, str):
                print('   ball still rolling: hold it with a tape ring / blu-tack, then Enter')
                continue
            if img is not None:
                cv2.imwrite(f'/tmp/calib_{i:02d}.jpg', draw(img, None if px is None else
                                                            {'u': px[0], 'v': px[1], 'r': px[2]},
                                                            f'x {x:+.1f} y {y:+.1f} cm'))
            if px is None:
                print(f'   ball seen in only {n_ok} of 15 images: not visible here? (Enter = retry, s = skip)')
                continue
            print(f'   u {px[0]:.0f}  v {px[1]:.0f}  r {px[2]:.1f} px')
            points.append({'x_cm': x, 'y_cm': y, 'px': [float(v) for v in px]})
            with open(POINTS, 'w') as fh:
                json.dump(points, fh, indent=1)
            break
        if ans == 'q':
            break
        if ans == 'b':                           # 回上一點重量：把它之前的紀錄拿掉
            i = max(i - 1, 0)
            bx, by = grid[i]
            points = [p for p in points if (p['x_cm'], p['y_cm']) != (bx, by)]
            blind[:] = [p for p in blind if (p['x_cm'], p['y_cm']) != (bx, by)]
            continue
        i += 1
    fit_and_save(points, args.plate)
    if blind:
        print(f'\n{len(blind)} blind spots (saved to {BLIND}): ' +
              ', '.join(f"({b['x_cm']:+.0f}, {b['y_cm']:+.0f})" for b in blind))
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
