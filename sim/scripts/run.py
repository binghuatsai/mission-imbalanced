"""看模擬：開 GUI 即時觀看，或錄成 mp4。
Watch one trial in the MuJoCo GUI, or record it to mp4.

GUI（Mac 一定要用 mjpython，mujoco 已經附帶）:
  uv run mjpython scripts/run.py --course grand --mode gravity
錄影（不開視窗；沒有螢幕的 server 也能跑，先 export MUJOCO_GL=egl）:
  uv run python scripts/run.py --course grand --mode gravity --record out/grand_gravity.mp4

--mode: fixed (B0) / gravity (B1) / waiter (B2a) / waiter_ff (B2b)
一次 trial = 實體車的實驗流程：先把 home pose 調水平 → 靜止 2 秒估 gyro bias →
照 drive_profile.py 的梯形速度開過地形；托盤控制跑的是 code/tray_control.py（和實體車同一份）。

GUI 按鍵: 空白鍵 = 暫停/繼續   Enter = 重來
滑鼠: 左鍵拖曳旋轉、右鍵拖曳平移、滾輪縮放；左側面板可打開接觸點、接觸力、碰撞外形（geom group 3）。
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jetauto_sim.courses import COURSES  # noqa: E402
from jetauto_sim.episode import MODE_LABEL, Episode, TrialConfig  # noqa: E402


def setup_tracking_camera(cam, body_id):
    """跟著車身走的第三人稱鏡頭（GUI 和錄影共用同一個角度）。"""
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = body_id
    cam.distance, cam.azimuth, cam.elevation = 1.4, 135, -20


def run_gui(ep: Episode):
    import mujoco.viewer
    state = {'pause': False}

    def key(code):                       # GLFW key codes
        if code == 32:                   # space
            state['pause'] = not state['pause']
        elif code == 257:                # Enter：只設旗標，真正的重來在主迴圈做
            state['restart'] = True      # （這個 callback 在 viewer 的執行緒裡，不在這裡動 data）

    m, d = ep.sim.model, ep.sim.data
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as viewer:
        setup_tracking_camera(viewer.cam, ep.sim.base_id)
        last_print = 0.0
        while viewer.is_running():
            t0 = time.time()
            if state.pop('restart', False):
                with viewer.lock():
                    ep.reset()
                state['reported'] = False
            if not state['pause'] and not ep.done:
                with viewer.lock():      # 不要在 viewer 畫圖時改 data
                    ep.step_control()    # 前進 20 ms（控制器一個週期）
                if time.time() - last_print > 0.5 and ep.rows:
                    print(ep.status_text().replace('\n', ' | '))
                    last_print = time.time()
            viewer.sync()
            # 讓模擬時間和真實時間同步（每 20 ms 畫一次）
            time.sleep(max(0.0, ep.ctrl_dt - (time.time() - t0)))
            if ep.done and not state.get('reported'):
                state['reported'] = True
                print('done:', {k: v for k, v in ep.result().items() if k != 'home'})


def run_record(ep: Episode, path, fps=30, w=1280, h=720):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    r = mujoco.Renderer(ep.sim.model, height=h, width=w)
    cam = mujoco.MjvCamera()
    setup_tracking_camera(cam, ep.sim.base_id)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=22)
    writer = imageio.get_writer(path, fps=fps, quality=8, macro_block_size=8)
    every = max(1, round(1 / fps / ep.ctrl_dt))      # 每幾個控制週期存一張畫面
    k = 0
    while not ep.done:
        ep.step_control()
        if k % every == 0:
            r.update_scene(ep.sim.data, camera=cam)
            img = Image.fromarray(r.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle((10, 10, 480, 128), fill=(255, 255, 255))
            dr.multiline_text((20, 16), ep.status_text(), fill=(0, 0, 0), font=font)
            writer.append_data(np.asarray(img))
        k += 1
    writer.close()
    r.close()
    print('wrote', path)
    print({k: v for k, v in ep.result().items() if k != 'home'})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--course', default='grand', choices=list(COURSES))
    ap.add_argument('--mode', default='gravity', choices=list(MODE_LABEL))
    ap.add_argument('--speed', type=float, default=0.2, help='trapezoid v_max, m/s')
    ap.add_argument('--preview', type=float, default=0.1, help='waiter_ff preview, s')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--record', help='write an mp4 instead of opening the GUI')
    ap.add_argument('--tray', default='plate', choices=['plate', 'dish'], help='flat acrylic plate (on the robot now) or dish')
    ap.add_argument('--policy', help="B4 policy folder (out/rl/<name>) for --mode rl")
    ap.add_argument('--mount', default='top', choices=['top', 'edge'],
                    help="top = tray on the fingers (now); edge = old setup (for b4_v1)")
    args = ap.parse_args()
    ep = Episode(TrialConfig(course=args.course, mode=args.mode, speed=args.speed,
                             preview=args.preview, seed=args.seed, tray=args.tray, policy=args.policy,
                             mount=args.mount),
                 quiet=False)
    if args.record:
        run_record(ep, args.record)
    else:
        run_gui(ep)


if __name__ == '__main__':
    main()
