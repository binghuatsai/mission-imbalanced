"""Stage-1 sanity checks: build the model, hold the home pose, render pictures.

  uv run python scripts/check_model.py            # writes sim/out/check_*.png

【中文】第 1 階段的模型檢查：手臂停在 home pose 2 秒，看下垂量、球、IMU 靜止讀值；
往前推一下車子，確認 IMU 的 +y 是車頭方向；最後從幾個角度截圖。
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jetauto_sim import JetAutoSim, SimParams  # noqa: E402
from jetauto_sim.courses import COURSES  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'out'
OUT.mkdir(exist_ok=True)


def render(sim, camera, name, w=960, h=720, groups=(1, 1, 1, 0, 0)):
    r = mujoco.Renderer(sim.model, height=h, width=w)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = list(groups) + [0] * (6 - len(groups))
    r.update_scene(sim.data, camera=camera, scene_option=opt)
    img = r.render()
    Image.fromarray(img).save(OUT / name)
    r.close()
    return OUT / name


def main():
    p = SimParams(terrain=COURSES['grand'])
    sim = JetAutoSim(p)
    m = sim.model
    print(f'robot mass {sim.mass:.3f} kg, bodies {m.nbody}, geoms {m.ngeom}, dt {m.opt.timestep}')

    # 1) hold home pose for 2 s: servo sag, ball rest, IMU at rest
    log = []
    for k in range(200):
        sim.step(0.01)
        log.append((sim.time, *sim.tray_tilt_deg(), *sim.ball_in_tray()))
    log = np.array(log)
    acc, gyr = sim.imu(noise=False)
    pos, rpy = sim.base_pose()
    print(f'after 2 s: base z {pos[2]:.4f} m, base roll/pitch {np.degrees(rpy[:2]).round(3)} deg')
    print(f'tray tilt pitch/roll {log[-1, 1]:+.3f} {log[-1, 2]:+.3f} deg (servo sag)')
    print(f'ball in tray (x,y,z) {np.round(log[-1, 3:] * 1000, 1)} mm, on tray: {sim.ball_on_tray()}')
    print(f'IMU acc {acc.round(3)} (expect ~[0, 0, 9.81]), gyro {gyr.round(4)}')
    print('servo read-back', sim.servo_pulses())

    # 2) IMU axis check, same as the real robot test: lift the nose -> pitch, base forward = IMU +y
    sim.data.qvel[0] = 0.0
    sim.data.xfrc_applied[sim.base_id] = 0
    print('IMU forward axis = +y: push forward ->', end=' ')
    sim.cmd_vel(0.3, 0, 0)
    sim.step(0.2)
    a, _ = sim.imu(noise=False)
    print(f'acc {a.round(2)} (expect +y > 0)')
    sim.cmd_vel(0, 0, 0)
    sim.step(1.0)

    # 3) pictures
    print('wrote', render(sim, 'follow', 'check_follow.png'))
    print('wrote', render(sim, 'side', 'check_side.png'))
    print('wrote', render(sim, 'usb_cam', 'check_usb_cam.png', 640, 480))
    print('wrote', render(sim, 'follow', 'check_collision.png', groups=(1, 0, 0, 1, 0)))


if __name__ == '__main__':
    main()
