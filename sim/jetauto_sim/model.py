"""Build the MuJoCo (MJCF) model of JetAuto Pro + tray + ball + terrain.

Geometry, masses and joint frames come from robot_files/jetauto_pro_expanded.urdf
(read off the robot 2026-11-27). Meshes are used for looks only; contacts use
primitives:
  * wheels: frictionless spheres (the base is driven by a velocity controller, see robot.py)
  * chassis: the URDF collision box
  * tray: flat bottom + ring of tilted rim segments (an oval dish)
  * ball: sphere with rolling friction

【中文導讀】
這個檔案產生 MuJoCo 的模型描述（MJCF，一種 XML）。build_xml() 把下面幾個部分組起來：
  chassis_xml()  車身：外觀用原廠 STL；質量用 URDF 的數字放在幾個方塊上；四個輪子是接觸用的球
  arm_xml()      手臂：link1–link5 串起來，位置和關節軸照 URDF；joint1–5 是 hinge 關節
  tray_xml()     托盤：固定在夾爪上（夾死、不滑動）的橢圓盤 = 平底 + 一圈斜邊
  ball_xml()     球：自由物體（freejoint），有滾動摩擦
  terrain_xml()  地形：高度場（斜坡、側傾坡、坑洞、隨機起伏）+ 小的實體形狀（凸起、門檻），見 terrain.py
最後在 <actuator> 加 5 個伺服（position 致動器）和 3 個推車身的力，
在 <sensor> 加 IMU（加速度計 + 陀螺儀）和量托盤用的感測器。

為什麼外觀和碰撞分開：STL 很細，拿來算碰撞又慢又容易抖；碰撞用簡單形狀就夠了。
（MuJoCo 裡 group 1 = 外觀、group 3 = 碰撞外形，GUI 左側面板可以切換顯示。）

Collision groups (contype / conaffinity bits):
  1 terrain, 2 robot body + wheels, 4 ball, 8 tray. The ball touches only terrain and tray.
"""
import math
from pathlib import Path

import numpy as np

from .params import SimParams
from .terrain import HF_DEPTH, HF_TOP

ROOT = Path(__file__).resolve().parents[2]          # Final Project/
MESH_DIR = ROOT / 'robot_files' / 'jetauto_description' / 'meshes'


# ---------------------------------------------------------------- helpers
# 小工具：URDF 用 rpy 角表示旋轉，MuJoCo 用四元數 (w, x, y, z)，這裡做轉換。
def rpy_quat(r, p, y):
    """URDF rpy (fixed XYZ) -> MuJoCo quat (w x y z)."""
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def quat_mul(a, b):
    """Hamilton product a * b (w x y z): rotation b first, then a."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def mat_quat(R):
    """3x3 rotation matrix -> quat (w x y z)."""
    R = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (w, x, y, z)


def f(*v):
    return ' '.join(f'{x:.6g}' for x in v)


def inertial(pos, mass, ixx, iyy, izz, ixy=0.0, ixz=0.0, iyz=0.0):
    return (f'<inertial pos="{f(*pos)}" mass="{mass:.6g}" '
            f'fullinertia="{f(ixx, iyy, izz, ixy, ixz, iyz)}"/>')


def vis(mesh, pos=(0, 0, 0), quat=(1, 0, 0, 0), mat='green'):
    return (f'<geom class="visual" mesh="{mesh}" material="{mat}" '
            f'pos="{f(*pos)}" quat="{f(*quat)}"/>')


# ---------------------------------------------------------------- assets
MESHES = {
    'base': 'pro/base_link.stl',
    'back_shell': 'back_shell_link.stl',
    'wheel_rf': 'wheel_right_front_link.stl', 'wheel_lf': 'wheel_left_front_link.stl',
    'wheel_rb': 'wheel_right_back_link.stl', 'wheel_lb': 'wheel_left_back_link.stl',
    'mic': 'mic_link.stl', 'speaker': 'speaker_link.stl', 'lidar': 'lidar_link.stl',
    'screen': 'pro/screen_link.stl', 'depth_cam': 'pro/depth_camera_link.stl',
    'connect': 'pro/connect_link.stl', 'usb_cam': 'pro/usb_cam_link.stl',
    'link1': 'pro/arm/link1.STL', 'servo_link1': 'pro/arm/servo_link1.STL',
    'link2': 'pro/arm/link2.STL', 'link3': 'pro/arm/link3.STL', 'link4': 'pro/arm/link4.STL',
    'servo_link2': 'pro/arm/servo_link2.STL', 'link5': 'pro/arm/link5.STL',
    'gripper': 'pro/arm/gripper_link.STL',
    'r_link': 'pro/gripper/r_link.STL', 'l_link': 'pro/gripper/l_link.STL',
    'r_in': 'pro/gripper/r_in_link.STL', 'l_in': 'pro/gripper/l_in_link.STL',
    'r_out': 'pro/gripper/r_out_link.STL', 'l_out': 'pro/gripper/l_out_link.STL',
}

WHEELS = {  # name: (mesh, xyz)   all joints rpy = (pi/2, pi/2, 0)
    'rf': ('wheel_rf', (0.097397, -0.086125, 0.04508)),
    'lf': ('wheel_lf', (0.097397, 0.086125, 0.04508)),
    'rb': ('wheel_rb', (-0.097397, -0.086125, 0.04508)),
    'lb': ('wheel_lb', (-0.097397, 0.086125, 0.04508)),
}
# 輪子半徑（URDF 的碰撞圓柱）。輪子中心高 0.04508 m，所以 base_footprint 比地面低約 4 mm。
WHEEL_RADIUS = 0.049
# base_footprint -> wheel bottom is 0.04508 - 0.049 = -0.0039 m
BASE_Z0 = WHEEL_RADIUS - 0.04508


# ---------------------------------------------------------------- parts
def chassis_xml(p: SimParams) -> str:
    wq = rpy_quat(math.pi / 2, math.pi / 2, 0)
    g = []
    # --- looks
    g.append(vis('base', mat='green'))
    g.append(vis('back_shell', (-0.076481, 0, 0.082796), rpy_quat(-3.1416, 0, 1.5708), 'black'))
    g.append(vis('mic', (-0.079228, 0, 0.15861), rpy_quat(0, 0, 1.5708), 'black'))
    g.append(vis('speaker', (-0.130293, 0, 0.054959), mat='black'))
    g.append(vis('lidar', (0.095939, 0, 0.128396), mat='black'))
    g.append(vis('screen', (-0.14644, 0.0024785, 0.25477), mat='black'))
    g.append(vis('depth_cam', (-0.13068, 0, 0.43671 + 0.08), mat='black'))
    g.append(vis('connect', (-0.13644, 0, 0.080796), rpy_quat(0, 0, 1.5708), 'black'))
    # 中文：輪子外觀各放在一個沒有質量、沒有關節的子 body 裡。robot.py 依車速改它的朝向，
    # 讓輪子看起來會轉。它不參與碰撞、沒有質量，所以完全不影響物理。
    for name, (mesh, xyz) in WHEELS.items():
        g.append(f'<body name="wheelvis_{name}" pos="{f(*xyz)}" quat="{f(*wq)}">'
                 f'{vis(mesh, mat="black")}</body>')
    # --- mass carriers (URDF masses; geoms give MuJoCo the inertia)
    # chassis box: URDF collision box, 1.6 kg + extra
    g.append(f'<geom name="chassis" class="body" type="box" size="{f(0.297/2, 0.145/2, 0.11255/2)}" '
             f'pos="{f(0.0004, 0, 0.08684)}" mass="{1.6 + p.base.extra_mass:.4g}"/>')
    g.append(f'<geom class="mass" type="box" size="{f(0.01025, 0.0875, 0.0675)}" '
             f'pos="{f(-0.14644 - 0.01025, 0.0025, 0.25477)}" mass="0.5"/>')        # screen
    g.append(f'<geom class="mass" type="box" size="{f(0.025, 0.082, 0.0255)}" '
             f'pos="{f(-0.13068, 0, 0.42671)}" mass="0.2"/>')                     # depth camera
    for side in (1, -1):
        g.append(f'<geom class="mass" type="box" size="0.01 0.01 0.2" '
                 f'pos="{f(-0.136, 0.06 * side, 0.28)}" mass="0.1"/>')            # camera posts
        g.append(f'<geom class="mass" type="cylinder" size="0.0045 0.055" '
                 f'pos="{f(-0.115, 0.038 * side, 0.20)}" mass="0.1"/>')           # aerials
    g.append('<geom class="mass" type="box" size="0.01 0.05 0.01" pos="-0.136 0 0.47" mass="0.1"/>')
    g.append('<geom class="mass" type="sphere" size="0.02" pos="-0.0786 0 0.09" mass="0.09"/>')  # shell+mic
    # wheels: contact spheres (frictionless, see robot.py), 0.1 kg each
    # 中文：輪子用「無摩擦的球」：只負責把車身撐起來、壓過地形（產生傾斜和顛簸），
    # 不負責推車子前進。前進靠 robot.py 的速度控制器直接推車身，這樣就不用模擬麥克納姆輪的小滾輪。
    for name, (mesh, xyz) in WHEELS.items():
        g.append(f'<geom name="wheel_{name}" class="wheel" type="sphere" size="{WHEEL_RADIUS}" '
                 f'pos="{f(*xyz)}" mass="0.1"/>')
    return '\n'.join(g)


def arm_xml(p: SimParams) -> str:
    """Serial chain link1..link5 + gripper + tray (rigidly clamped).

    中文：每個 <body> 的 pos = URDF joint 的 origin（相對於上一節），慣量用 URDF 的 inertial。
    關節軸：joint2/3/4 繞 +y（往前傾為正），joint1/joint5 繞 −z。
    角度和 pulse 的關係：角度 = (500 − pulse) × 0.24°（robot.py 的 pulse_to_rad）。
    """
    return f"""
<body name="link1" pos="0.0251328 0 0.156176">
  {inertial((9.553e-05, 0.000953, 0.018162), 0.018996, 3.524e-06, 2.925e-06, 2.432e-06)}
  <joint name="joint1" class="servo" axis="0 0 -1"/>
  {vis('link1')}
  {vis('servo_link1', mat='black')}
  <body name="link2" pos="0 0 0.0338648">
    {inertial((0.000156, -0.000455, 0.071773), 0.032925, 3.916e-05, 3.085e-05, 1.151e-05)}
    <joint name="joint2" class="servo" axis="0 1 0"/>
    {vis('link2')}
    <body name="link3" pos="0 0 0.129416">
      {inertial((0.000128, -0.000761, 0.071773), 0.032925, 3.916e-05, 3.085e-05, 1.151e-05)}
      <joint name="joint3" class="servo" axis="0 1 0"/>
      {vis('link3')}
      <body name="link4" pos="0 0 0.129445">
        {inertial((-0.000262, 0.000239, 0.022097), 0.009591 + 0.007010, 7.95e-06, 4.29e-06, 5.34e-06)}
        <joint name="joint4" class="servo" axis="0 1 0"/>
        {vis('link4')}
        {vis('servo_link2', (0, 0, 0.0544833), mat='black')}
        {vis('usb_cam', (-0.050706, 0, 0.064), rpy_quat(0, 0, -math.pi / 2), 'black')}
        <!-- 手臂上的 USB 相機。xyaxes 給相機的 x 軸和 y 軸（MuJoCo 相機看向自己的 −z）。
             arm USB camera: looks along the gripper (link4 +z), image up = link4 -x.
             Tilt down is a GUESS; compare the render with results/usb_cam.png. -->
        <camera name="usb_cam" pos="-0.050706 0 0.075" xyaxes="0 -1 0 -0.996 0 0.087" fovy="50"/>
        <!-- 中文：相機外殼的碰撞方塊。托盤放在手指上面時，相機剛好在托盤後緣上方約 3 cm，
             球滾到最後面會撞到它。contype 8 和托盤一樣：只有球會碰到，車身、地面都不會。 -->
        <geom name="usb_cam_box" type="box" size="0.0275 0.0173 0.016" pos="-0.0418 0 0.0508"
              contype="8" conaffinity="0" group="3" rgba="1 0 1 0.3"/>
        <body name="link5" pos="0 0 0.0544833">
          {inertial((-5.4e-05, -8.3e-06, 0.0035), 0.00102, 2.36e-08, 2.36e-08, 4.4e-08)}
          <joint name="joint5" class="servo_wrist" axis="0 0 -1"/>
          {vis('link5', mat='black')}
          <body name="gripper" pos="0 0 0.0054388">
            {inertial((0.014548, -0.003153, 0.025349), 0.0175 + 0.0153, 4.13e-06, 1.57e-06, 3.26e-06)}
            {vis('gripper', mat='black')}
            {vis('r_link', (-0.0073166, -0.013992, 0.027059), mat='black')}
            {vis('l_link', (-0.0073352, 0.013977, 0.027057), mat='black')}
            {vis('l_in', (-0.0071623, 0.0049403, 0.046019), mat='black')}
            {vis('r_in', (-0.0071623, -0.004943, 0.046019), mat='black')}
            {vis('l_out', (-0.0071623 + 0.00020427, 0.0049403, 0.046019 + 0.028999), mat='black')}
            {vis('r_out', (-0.0071623 + 0.00020427, -0.004943, 0.046019 + 0.028999), mat='black')}
            <site name="end_effector" pos="0 0 0.0745612" size="0.004" rgba="1 0 0 1"/>
            {tray_xml(p)}
          </body>
        </body>
      </body>
    </body>
  </body>
</body>"""


# Highest finger point (fingertips) at the 'top' mount pose, gripper frame; from the finger meshes
# at (500, 667, 14, 500, 500). The tray rests on it.
FINGER_TOP = np.array([-0.0043, -0.0001, 0.1105])


def _gripper_rotation(pulses):
    """Gripper orientation relative to the chassis for arm pulses (joint 1 assumed at 500):
    joints 2-4 rotate about +y, joint 5 about -z (see arm_xml)."""
    q = [(500 - x) * math.radians(0.24) for x in pulses]
    th = q[1] + q[2] + q[3]
    c, s = math.cos(th), math.sin(th)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c5, s5 = math.cos(-q[4]), math.sin(-q[4])
    Rz = np.array([[c5, -s5, 0], [s5, c5, 0], [0, 0, 1]])
    return Ry @ Rz


def tray_xml(p: SimParams) -> str:
    """Oval dish or flat plate. Tray frame: x = forward, y = left, z = tray normal (up at home).
    mount 'top' (default): tied on top of the two fingers, level at mount_home, origin = tray centre.
    mount 'edge' (old): edge clamped between the fingers (fingers up/down, joint5 pulse 875),
    origin = the clamp point at the tray mid-plane.

    中文：托盤座標 x 沿著夾爪往前、y 往左、z = 托盤法向量（home pose 時朝上）。
    原點在夾爪夾住托盤邊緣的地方，所以盤子中心在 x = a − clamp_depth。
    盤子 = 平底（3 個重疊的方塊近似橢圓）+ 一圈 32 片斜放的小方塊當斜邊。
    （MuJoCo 的碰撞只能用凸形狀，凹的盤子沒辦法用一個形狀表示，所以用很多片拼起來。）
    """
    t = p.tray
    clamp_z = 0.0745612 - t.clamp_depth + 0.012     # fingertip region, gripper frame
    cx = t.centre_x                                  # dish centre along tray x
    # where the tray body sits in the gripper frame
    if t.mount == 'top':
        # 中文：托盤綁在兩根手指上面。托盤座標的原點放在盤子中心，
        # 方向取「在 mount_home 姿勢時剛好水平、x 朝車頭」；位置 = 指尖最高點往前 mount_forward。
        Rg = _gripper_rotation(t.mount_home)
        fw, up = Rg.T @ np.array([1.0, 0, 0]), Rg.T @ np.array([0, 0, 1.0])
        lat = np.cross(up, fw)
        th_mount = t.plate_thickness if t.kind == 'plate' else t.thickness
        centre = FINGER_TOP + fw * t.mount_forward + up * (t.mount_gap + th_mount / 2)
        cx = 0.0
        body_open = (f'<body name="tray" pos="{f(*centre)}" '
                     f'xyaxes="{f(*fw)} {f(*lat)}">')
    else:
        body_open = f'<body name="tray" pos="{f(0, 0, clamp_z)}" xyaxes="0 0 1 1 0 0">'
    if t.kind == 'plate':
        # 中文：平的壓克力板：一個薄方塊，沒有邊。球滾出邊緣就掉下去。
        th = t.plate_thickness
        g = [f'<geom name="tray_bottom0" class="tray" type="box" material="plate" '
             f'size="{f(t.plate_hx, t.plate_hy, th / 2)}" pos="{f(cx, 0, 0)}" mass="{t.plate_mass:.5g}"/>',
             f'<site name="tray_center" pos="{f(cx, 0, th / 2)}" size="0.005" rgba="0 0 1 1"/>',
             f'<site name="tray_rim_height" pos="{f(cx, 0, th / 2)}" size="0.001" rgba="0 0 0 0"/>']
        return body_open + '\n' + '\n'.join(g) + '\n</body>'
    alpha = math.radians(t.rim_angle_deg)
    a_in = t.a - t.rim_width * math.cos(alpha)       # flat bottom semi-axes
    b_in = t.b - t.rim_width * math.cos(alpha)
    rim_h = t.rim_width * math.sin(alpha)
    th = t.thickness
    g = []
    n_rim = 32
    m_bottom = t.mass * 0.5
    m_seg = t.mass * 0.5 / n_rim
    # flat bottom: 3 overlapping boxes approximate the inner ellipse
    for k, (sx, sy) in enumerate([(1.0, 0.55), (0.85, 0.85), (0.55, 1.0)]):
        g.append(f'<geom name="tray_bottom{k}" class="tray" type="box" '
                 f'size="{f(a_in * sx, b_in * sy, th / 2)}" pos="{f(cx, 0, 0)}" mass="{m_bottom / 3:.5g}"/>')
    # rim segments
    # 每一片斜邊：放在內緣橢圓上，沿著往外的方向 n_out 往上斜 rim_angle 度。
    # 旋轉矩陣的三個欄 = (沿斜坡往上, 沿橢圓切線, 斜面的法向量)。
    perim = math.pi * (3 * (a_in + b_in) - math.sqrt((3 * a_in + b_in) * (a_in + 3 * b_in)))
    seg_len = perim / n_rim * 1.15 * (1 + t.rim_width * math.cos(alpha) / min(a_in, b_in) / 2)
    for i in range(n_rim):
        th_i = 2 * math.pi * i / n_rim
        e = np.array([a_in * math.cos(th_i), b_in * math.sin(th_i), 0.0])       # inner edge point
        tang = np.array([-a_in * math.sin(th_i), b_in * math.cos(th_i), 0.0])
        tang /= np.linalg.norm(tang)
        n_out = np.cross(tang, [0, 0, 1.0])
        s = math.cos(alpha) * n_out + math.sin(alpha) * np.array([0, 0, 1.0])  # up the slope
        zax = np.cross(s, tang)
        if zax[2] < 0:
            zax, tang = -zax, -tang
        R = np.column_stack([s, tang, zax])
        c = e + s * t.rim_width / 2 + np.array([cx, 0, 0])
        g.append(f'<geom class="tray" type="box" size="{f(t.rim_width / 2, seg_len / 2, th / 2)}" '
                 f'pos="{f(*c)}" quat="{f(*mat_quat(R))}" mass="{m_seg:.5g}"/>')
    g.append(f'<site name="tray_center" pos="{f(cx, 0, th / 2)}" size="0.005" rgba="0 0 1 1"/>')
    g.append(f'<site name="tray_rim_height" pos="{f(cx, 0, th / 2 + rim_h)}" size="0.001" rgba="0 0 0 0"/>')
    # 'edge' mount: tray x = gripper z, tray y = gripper x, tray z = gripper y
    return body_open + '\n' + '\n'.join(g) + '\n</body>'


def ball_xml(p: SimParams) -> str:
    b = p.ball
    if not b.enabled:
        return ''
    k = 2 / 3 if b.hollow else 2 / 5
    I = k * b.mass * b.radius ** 2
    # 中文：彈跳。MuJoCo 的接觸是「彈簧 + 阻尼」，solref = (時間常數, 阻尼比 ζ)。
    # 一個欠阻尼的彈簧撞一下，反彈係數 e = exp(−ζπ/√(1−ζ²))，所以 ζ = −ln e / √(π² + ln² e)。
    # priority=2：球和托盤接觸時用「球」的 solref 和摩擦（不然 MuJoCo 會把兩個 geom 的參數平均）。
    # 摩擦用 TrayParams.friction（球只會碰到托盤，掉下去之後碰地面不重要）。
    e = min(max(b.restitution, 1e-3), 0.99)
    zeta = -math.log(e) / math.sqrt(math.pi ** 2 + math.log(e) ** 2)
    mu = p.tray.friction
    return f"""
<body name="ball" pos="0.3 0 0.5">
  <freejoint name="ball"/>
  <inertial pos="0 0 0" mass="{b.mass:.5g}" diaginertia="{f(I, I, I)}"/>
  <!-- conaffinity 9 = terrain (1) + tray (8): the ball ignores the robot body, otherwise a fallen
       ball lies on the floor and the car drives onto it and flips (seen in a trial) -->
  <geom name="ball" type="sphere" size="{b.radius:.5g}" material="ball" contype="4" conaffinity="9"
        condim="6" priority="2" friction="{f(mu, 0.005 * b.radius / 0.04, b.rolling_friction)}"
        solref="{f(b.contact_timeconst, zeta)}" solimp="0.95 0.99 0.001"/>
</body>"""


def terrain_xml(course, hf):
    """Heightfield geom + small solid features (bumps, sills, ...).

    中文：高度場放在 z = -HF_DEPTH，所以高度 0 剛好在 z = 0；比 0 低的地方（坑洞、側傾坡的低邊）
    也表示得出來。實際的高度資料在模型建好之後才寫進去（robot.py 的 _load_heightfield）。
    """
    if course is None:
        return '<geom name="ground" type="plane" size="20 20 0.1" class="terrain" material="floor"/>'
    _, center, half = hf
    return (f'<geom name="ground" type="hfield" hfield="terrain" class="terrain" material="floor" '
            f'pos="{f(center[0], center[1], -HF_DEPTH)}"/>\n' + course.geoms_xml())


def hfield_asset_xml(course, hf):
    if course is None:
        return ''
    H, _, half = hf
    nrow, ncol = H.shape
    # size = (half x, half y, elevation range, thickness of the solid base below)
    return (f'<hfield name="terrain" nrow="{nrow}" ncol="{ncol}" '
            f'size="{f(half[0], half[1], HF_DEPTH + HF_TOP, 0.05)}"/>')


# ---------------------------------------------------------------- whole model
def build_xml(p: SimParams | None = None, hf=None) -> str:
    # 把所有部分填進 MJCF 範本。重點設定：
    #   timestep 1 ms、implicitfast 積分器（伺服的阻尼用隱式算，比較穩）
    #   <default class=...>：同一類 geom / 關節的共同設定（碰撞群組、摩擦、伺服參數）
    #   車身是 freejoint（6 自由度，可以被地形抬起、傾斜）
    #   hf = course.heightfield(seed) 的結果（高度、中心、半寬），None 表示平地
    p = p or SimParams()
    s, b = p.servo, p.base
    if p.terrain is not None and hf is None:
        hf = p.terrain.heightfield()
    # IMU: yaw -90 deg (URDF imu_joint), then a mount pitch about the BASE lateral axis:
    # R = Ry(pitch) @ Rz(-90deg). (rpy_quat would rotate about the already-yawed axis = roll.)
    imu_q = quat_mul(rpy_quat(0, -math.radians(p.imu_mount_pitch_deg), 0), rpy_quat(0, 0, -math.pi / 2))
    assets = '\n'.join(f'<mesh name="{k}" file="{v}"/>' for k, v in MESHES.items())
    return f"""<mujoco model="jetauto_pro_tray">
<compiler angle="radian" meshdir="{MESH_DIR}" autolimits="true" inertiafromgeom="auto"/>
<option timestep="{p.timestep}" integrator="implicitfast" cone="elliptic" impratio="5"/>
<size memory="64M"/>
<visual>
  <global offwidth="1280" offheight="960"/>
  <quality shadowsize="4096"/>
</visual>
<default>
  <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="1" density="0"/></default>
  <default class="mass"><geom contype="0" conaffinity="0" group="4" rgba="1 0 0 0.3"/></default>
  <default class="body"><geom contype="2" conaffinity="1" group="3" rgba="0 1 0 0.3"/></default>
  <default class="wheel"><geom contype="2" conaffinity="1" group="3" condim="1" priority="1"
      solref="{f(*b.wheel_solref)}" rgba="0 0 1 0.3"/></default>
  <default class="tray"><geom contype="8" conaffinity="0" material="tray" condim="3"
      friction="{p.tray.friction} 0.005 0.0001"/></default>
  <default class="terrain"><geom contype="1" conaffinity="0" material="terrain" condim="3" group="2"/></default>
  <default class="servo">
    <joint type="hinge" range="-2.09 2.09" armature="{s.armature}" damping="{s.damping}"
           frictionloss="{s.frictionloss}" actuatorfrcrange="{f(-s.torque_big, s.torque_big)}"/>
    <position kp="{s.kp}" kv="{s.kv}" ctrlrange="-2.09 2.09" forcerange="{f(-s.torque_big, s.torque_big)}"/>
  </default>
  <default class="servo_wrist">
    <joint type="hinge" range="-2.09 2.09" armature="{s.armature}" damping="{s.damping}"
           frictionloss="{s.frictionloss}" actuatorfrcrange="{f(-s.torque_wrist, s.torque_wrist)}"/>
    <position kp="{s.kp}" kv="{s.kv}" ctrlrange="-2.09 2.09" forcerange="{f(-s.torque_wrist, s.torque_wrist)}"/>
  </default>
</default>
<asset>
  {assets}
  {hfield_asset_xml(p.terrain, hf)}
  <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.78 0.70" rgb2="0.74 0.70 0.62" width="512" height="512"/>
  <texture name="sky" type="skybox" builtin="gradient" rgb1="0.6 0.7 0.85" rgb2="0.95 0.95 0.95" width="256" height="256"/>
  <material name="floor" texture="grid" texrepeat="8 8" reflectance="0.05"/>
  <material name="terrain" rgba="0.55 0.42 0.30 1"/>
  <material name="carpet" rgba="0.35 0.38 0.55 1"/>
  <material name="green" rgba="0.35 0.75 0.45 1"/>
  <material name="black" rgba="0.12 0.12 0.12 1"/>
  <material name="tray" rgba="0.95 0.95 0.95 1"/>
  <material name="plate" rgba="0.75 0.88 0.95 0.55"/>
  <material name="ball" rgba="0.95 0.45 0.1 1"/>
</asset>
<worldbody>
  <!-- far floor below the heightfield, only for looks / a ball that rolls far away -->
  <geom name="floor" type="plane" size="40 40 0.1" pos="0 0 {-HF_DEPTH - 0.001}" material="floor"
        contype="1" conaffinity="0" condim="3"/>
  {terrain_xml(p.terrain, hf)}
  <camera name="side" pos="0.35 -1.0 0.45" xyaxes="1 0 0 0 0.35 1"/>
  <body name="base" pos="0 0 {BASE_Z0 + 0.002:.4f}">
    <!-- 中文：燈跟著車走（trackcom：位置 = 車的質心 + 固定偏移，方向固定在世界座標）。
         以前燈固定在起點：陰影貼圖要蓋住整條路線（grand 約 ±18 m），每格約 9 mm，陰影一格一格；
         開遠之後板子還會因為陰影深度精度不夠而整片變黑。現在陰影只算車子周圍（robot.py 設 shadowclip）。 -->
    <light name="sun" mode="trackcom" pos="0 0 3" dir="0 0 -1" directional="true" castshadow="true"
           diffuse="0.8 0.8 0.8"/>
    <light name="fill" mode="trackcom" pos="2 -2 2" dir="-1 1 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <freejoint name="base"/>
    <camera name="follow" mode="track" pos="-0.25 -0.9 0.55" xyaxes="0.96 -0.27 0 0.12 0.42 0.9"/>
    <camera name="chase" mode="track" pos="-0.9 0 0.6" xyaxes="0 -1 0 0.45 0 0.9"/>
    <site name="drive" pos="0 0 {-BASE_Z0 + 0.0:.4f}" size="0.005"/>
    <site name="imu" pos="0 0 0.1115911" quat="{f(*imu_q)}" size="0.008" rgba="1 1 0 1"/>
    {chassis_xml(p)}
    {arm_xml(p)}
  </body>
  {ball_xml(p)}
</worldbody>
<actuator>
  <position name="servo1" class="servo" joint="joint1"/>
  <position name="servo2" class="servo" joint="joint2"/>
  <position name="servo3" class="servo" joint="joint3"/>
  <position name="servo4" class="servo" joint="joint4"/>
  <position name="servo5" class="servo_wrist" joint="joint5"/>
  <!-- chassis drive: forces in the chassis frame at wheel-contact height -->
  <!-- 中文：推車身的力（前後、左右）和轉向力矩，施力點在輪子接地的高度，
       所以加速時車頭會微微抬起，和真車一樣。大小由 robot.py 的 _drive() 算。 -->
  <motor name="drive_x" site="drive" gear="1 0 0 0 0 0" ctrlrange="{f(-b.max_force, b.max_force)}"/>
  <motor name="drive_y" site="drive" gear="0 1 0 0 0 0" ctrlrange="{f(-b.max_force, b.max_force)}"/>
  <motor name="drive_yaw" site="drive" gear="0 0 0 0 0 1" ctrlrange="{f(-b.max_torque, b.max_torque)}"/>
</actuator>
<sensor>
  <accelerometer name="imu_acc" site="imu"/>
  <gyro name="imu_gyro" site="imu"/>
  <framequat name="base_quat" objtype="site" objname="imu"/>
  <velocimeter name="base_vel" site="drive"/>
  <framequat name="tray_quat" objtype="body" objname="tray"/>
  <framepos name="tray_center" objtype="site" objname="tray_center"/>
  <!-- specific force felt by an object on the tray, tray frame (z = tray normal) -->
  <accelerometer name="tray_acc" site="tray_center"/>
</sensor>
</mujoco>"""
