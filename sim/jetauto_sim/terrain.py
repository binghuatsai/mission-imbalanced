"""Terrain and driving path.

【中文導讀】
一個 Course（測試路線）= 一條行駛路徑（Path）+ 沿著路徑擺放的地形元素（TerrainFeature）。

地形分兩種做法：
  1. 高度場（heightfield）：一張 2 cm 解析度的高度圖，放大範圍、平滑的地形。
       ramp 斜坡、bank 側傾坡、twist 扭轉（只有一邊的輪子上坡）、pothole 坑洞、rough 隨機起伏
     好處：任何形狀都能用「高度 = f(x, y)」寫出來，坡和坡之間的過渡也是平滑的。
  2. 實體形狀（geom）：小而尖的東西用精確的膠囊或方塊，因為 2 cm 的網格會把它們磨平。
       bump 半圓凸起（電線）、side_bump 單邊凸起、washboard 搓衣板、sill 方形門檻、
       carpet 地毯（薄的軟墊，接觸比較軟）

每個元素用「路徑上的位置 s」擺放，元素自己的座標：u 沿著路徑往前、v 往左。
yaw_deg 讓元素相對路徑轉一個角度（例如 45° 斜著開上坡）。

路徑由直線和圓弧組成，車子用 pure pursuit 追路徑（見 episode.py）。
"""
import math
from dataclasses import dataclass, field

import numpy as np

HF_RES = 0.02          # heightfield grid spacing, m
HF_DEPTH = 0.15        # how far below z = 0 the heightfield can go (potholes, banks), m
HF_TOP = 0.25          # highest point above z = 0 the heightfield can represent, m
HF_MARGIN = 1.5        # heightfield extends this far around the path, m


# ============================================================== path
class Path:
    """Straight lines and circular arcs, starting at (0, 0) heading +x.

    segments: ('line', length) or ('arc', radius, angle_deg); angle > 0 turns LEFT.
    中文：路徑由直線和圓弧接起來；圓弧的角度為正 = 左轉。
    """

    def __init__(self, segments, ds=0.005):
        self.segments = list(segments)
        pts, yaws, kappas = [(0.0, 0.0)], [0.0], []
        x, y, yaw = 0.0, 0.0, 0.0
        for seg in self.segments:
            if seg[0] == 'line':
                n = max(1, int(round(seg[1] / ds)))
                step, k = seg[1] / n, 0.0
            else:
                R, ang = seg[1], math.radians(seg[2])
                n = max(1, int(round(R * abs(ang) / ds)))
                step, k = R * abs(ang) / n, math.copysign(1.0 / R, ang)
            for _ in range(n):
                # integrate heading at the mid point (exact for arcs)
                yaw_mid = yaw + 0.5 * k * step
                x += step * math.cos(yaw_mid)
                y += step * math.sin(yaw_mid)
                yaw += k * step
                pts.append((x, y))
                yaws.append(yaw)
                kappas.append(k)
        kappas.append(kappas[-1] if kappas else 0.0)
        self.xy = np.array(pts)
        self.yaw = np.array(yaws)
        self.kappa = np.array(kappas)            # curvature, 1/m (+ = left)
        seglen = np.hypot(*np.diff(self.xy, axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seglen)])
        self.length = float(self.s[-1])

    def pose(self, s):
        """(x, y, yaw) on the path at arc length s (clamped)."""
        s = min(max(s, 0.0), self.length)
        i = min(int(np.searchsorted(self.s, s)), len(self.s) - 1)
        return self.xy[i, 0], self.xy[i, 1], self.yaw[i]

    def curvature(self, s):
        s = min(max(s, 0.0), self.length)
        return float(self.kappa[min(int(np.searchsorted(self.s, s)), len(self.s) - 1)])

    def project(self, x, y, s_hint=None, window=0.5):
        """Arc length of the path point closest to (x, y); searches near s_hint if given."""
        if s_hint is None:
            idx = np.arange(len(self.s))
        else:
            lo = np.searchsorted(self.s, s_hint - window)
            hi = np.searchsorted(self.s, s_hint + window)
            idx = np.arange(lo, max(hi, lo + 1))
        d2 = (self.xy[idx, 0] - x) ** 2 + (self.xy[idx, 1] - y) ** 2
        return float(self.s[idx[np.argmin(d2)]])


# ============================================================== features
@dataclass
class TerrainFeature:
    """One terrain element, placed at arc length `s` along the path.

    Local frame: u forward along the path (rotated by yaw_deg), v to the left; origin at
    (path point at s) + offset * (left normal).
    """
    kind: str
    s: float
    offset: float = 0.0          # lateral shift of the origin, + = left, m
    yaw_deg: float = 0.0         # feature heading relative to the path
    side: str = 'both'           # 'left' / 'right' / 'both': which wheels it is under
    height: float = 0.01         # bump / sill / washboard / ramp / twist height, m
    width: float = 0.03          # sill strip width (along u), m
    count: int = 1               # washboard strips
    spacing: float = 0.10        # washboard strip spacing, m
    slope_deg: float = 10.0      # ramp / twist slope
    plateau: float = 0.4         # ramp / twist flat top length, m
    angle_deg: float = 10.0      # bank: cross slope (+ = left side high)
    length: float = 1.0          # bank / rough / pothole length along u, m
    lateral: float = 1.2         # extent across the path (v), m
    transition: float = 0.4      # bank: length of the twist-in / twist-out, m
    depth: float = 0.02          # pothole depth, m
    amplitude: float = 0.01      # rough: RMS height, m
    wavelength: float = 0.25     # rough: shortest bump wavelength, m
    seed: int | None = None      # rough: None -> use the trial seed

    def extent_u(self):
        """Length of the feature along u (for plots)."""
        k = self.kind
        if k in ('ramp', 'twist'):
            run = self.height / math.tan(math.radians(self.slope_deg))
            return 2 * run + self.plateau
        if k == 'washboard':
            return (self.count - 1) * self.spacing + 2 * self.height
        if k in ('bump', 'side_bump'):
            return 2 * self.height
        if k == 'sill':
            return self.width
        if k == 'bank':
            return self.length + 2 * self.transition
        return self.length


HFIELD_KINDS = ('ramp', 'twist', 'bank', 'pothole', 'rough')
GEOM_KINDS = ('bump', 'side_bump', 'washboard', 'sill', 'carpet')


def _side_window(v, side, half_width, soft=0.03):
    """0..1 weight across the path: which side of the robot the feature is under.
    中文：決定元素在左邊、右邊或整條路。邊界用 soft 寬度平滑過渡，避免出現垂直的牆。"""
    if side == 'both':
        w = np.ones_like(v)
    elif side == 'left':
        w = np.clip((v + soft / 2) / soft, 0, 1)         # v > 0 is the left wheels' side
    else:
        w = np.clip((-v + soft / 2) / soft, 0, 1)
    edge = np.clip((half_width - np.abs(v)) / soft + 0.5, 0, 1)
    return w * edge


def _trapezoid_profile(u, H, slope_deg, plateau):
    """Up slope, flat top, down slope (height vs u)."""
    run = H / math.tan(math.radians(slope_deg))
    up = np.clip(u / run, 0, 1) * H
    down = np.clip((2 * run + plateau - u) / run, 0, 1) * H
    return np.minimum(up, down) * ((u >= 0) & (u <= 2 * run + plateau))


def feature_height(f: TerrainFeature, u, v, rng):
    """Height contribution (m) of a heightfield feature at local coords (u, v)."""
    if f.kind in ('ramp', 'twist'):
        # twist = a ramp under one side only (left OR right wheels) -> the chassis twists
        side = f.side if f.kind == 'twist' else 'both'
        return _trapezoid_profile(u, f.height, f.slope_deg, f.plateau) * _side_window(v, side, f.lateral / 2)
    if f.kind == 'bank':
        # cross slope: height = tan(angle) * v, the angle twists in and out over `transition`
        T, L = f.transition, f.length
        a = np.clip(u / T, 0, 1) * np.clip((2 * T + L - u) / T, 0, 1)
        a = a * ((u >= 0) & (u <= 2 * T + L))
        vv = np.clip(v, -f.lateral / 2, f.lateral / 2)
        return math.tan(math.radians(f.angle_deg)) * a * vv
    if f.kind == 'pothole':
        inside = (u >= 0) & (u <= f.length)
        return -f.depth * inside * _side_window(v, f.side, f.lateral / 2, soft=0.004)
    if f.kind == 'rough':
        # sum of random plane waves, wavelengths between wavelength and 4*wavelength,
        # scaled to the requested RMS and faded in/out over 0.2 m at the ends
        h = np.zeros_like(u)
        for _ in range(24):
            lam = rng.uniform(f.wavelength, 4 * f.wavelength)
            th = rng.uniform(0, 2 * math.pi)
            ph = rng.uniform(0, 2 * math.pi)
            h += np.sin(2 * math.pi / lam * (u * math.cos(th) + v * math.sin(th)) + ph)
        h *= f.amplitude / math.sqrt(24 / 2)
        fade = np.clip(u / 0.2, 0, 1) * np.clip((f.length - u) / 0.2, 0, 1)
        return h * fade * ((u >= 0) & (u <= f.length)) * _side_window(v, 'both', f.lateral / 2, soft=0.2)
    raise ValueError(f.kind)


# ============================================================== course
@dataclass
class Course:
    name: str
    path_segments: list
    features: list = field(default_factory=list)
    description: str = ''

    def __post_init__(self):
        self.path = Path(self.path_segments)

    @property
    def length(self):
        return self.path.length

    def feature_frame(self, f):
        """World origin (x, y) and heading of a feature's local frame."""
        x, y, yaw = self.path.pose(f.s)
        x -= f.offset * math.sin(yaw)
        y += f.offset * math.cos(yaw)
        return x, y, yaw + math.radians(f.yaw_deg)

    # ---------------------------------------------------- heightfield
    def heightfield(self, seed=0):
        """Return (heights[nrow, ncol], center_xy, half_size_xy). Row = y, column = x."""
        xy = self.path.xy
        lo = xy.min(0) - HF_MARGIN
        hi = xy.max(0) + HF_MARGIN
        ncol = int(math.ceil((hi[0] - lo[0]) / HF_RES)) + 1
        nrow = int(math.ceil((hi[1] - lo[1]) / HF_RES)) + 1
        X, Y = np.meshgrid(lo[0] + HF_RES * np.arange(ncol), lo[1] + HF_RES * np.arange(nrow))
        H = np.zeros_like(X)
        for i, f in enumerate(self.features):
            if f.kind not in HFIELD_KINDS:
                continue
            ox, oy, yaw = self.feature_frame(f)
            c, s = math.cos(yaw), math.sin(yaw)
            u = (X - ox) * c + (Y - oy) * s
            v = -(X - ox) * s + (Y - oy) * c
            rng = np.random.default_rng(f.seed if f.seed is not None else seed * 1000 + i)
            H += feature_height(f, u, v, rng)
        H = np.clip(H, -HF_DEPTH + 0.005, HF_TOP - 0.005)
        center = (lo + hi) / 2
        half = np.array([(ncol - 1) * HF_RES / 2, (nrow - 1) * HF_RES / 2])
        return H, center, half

    # ---------------------------------------------------- solid geoms
    def height_map(self, seed=0, res=0.01, margin=0.5):
        """Fine height map INCLUDING the small geom features, for the terrain preview (B3s / B4).
        Returns (H[nrow, ncol], lo_xy, res); row = y, column = x.

        中文：給「地形預覽」用的 1 cm 高度圖。物理用的高度場只有 2 cm 解析度，而且沒有凸起、
        門檻、地毯這些小東西（它們是另外的形狀），所以這裡全部重新畫一次。
        隨機起伏是連續的波，用同一個 seed 在任何網格上算出來都和物理的地面一樣。"""
        xy = self.path.xy
        lo = xy.min(0) - margin
        hi = xy.max(0) + margin
        ncol = int(math.ceil((hi[0] - lo[0]) / res)) + 1
        nrow = int(math.ceil((hi[1] - lo[1]) / res)) + 1
        X, Y = np.meshgrid(lo[0] + res * np.arange(ncol), lo[1] + res * np.arange(nrow))
        H = np.zeros_like(X)
        for i, f in enumerate(self.features):
            ox, oy, yaw = self.feature_frame(f)
            c, s = math.cos(yaw), math.sin(yaw)
            u = (X - ox) * c + (Y - oy) * s
            v = -(X - ox) * s + (Y - oy) * c
            if f.kind in HFIELD_KINDS:
                rng = np.random.default_rng(f.seed if f.seed is not None else seed * 1000 + i)
                H += feature_height(f, u, v, rng)
                continue
            # geom features: same placement as geoms_xml
            if f.side == 'left':
                v0, v1 = 0.02, f.lateral / 2
            elif f.side == 'right':
                v0, v1 = -f.lateral / 2, -0.02
            else:
                v0, v1 = -f.lateral / 2, f.lateral / 2
            across = (v >= v0) & (v <= v1)
            if f.kind in ('bump', 'side_bump', 'washboard'):
                n = f.count if f.kind == 'washboard' else 1
                r = f.height
                for j in range(n):
                    du = u - (r + j * f.spacing)
                    H = np.maximum(H, np.sqrt(np.clip(r * r - du * du, 0, None)) * across)
            elif f.kind == 'carpet':
                H = np.maximum(H, f.height * across * (u >= 0) * (u <= f.length))
            elif f.kind == 'sill':
                H = np.maximum(H, f.height * across * (u >= 0) * (u <= f.width))
        return H, lo, res

    def geoms_xml(self):
        """Small sharp features as exact MuJoCo geoms (in the 'terrain' default class)."""
        out = []

        def f6(*a):
            return ' '.join(f'{x:.6g}' for x in a)

        for i, f in enumerate(self.features):
            if f.kind not in GEOM_KINDS:
                continue
            ox, oy, yaw = self.feature_frame(f)
            c, s = math.cos(yaw), math.sin(yaw)
            # lateral span of the strip: whole path, or only under one side
            if f.side == 'left':
                v0, v1 = 0.02, f.lateral / 2
            elif f.side == 'right':
                v0, v1 = -f.lateral / 2, -0.02
            else:
                v0, v1 = -f.lateral / 2, f.lateral / 2
            vm, half_len = (v0 + v1) / 2, (v1 - v0) / 2
            if f.kind in ('bump', 'side_bump', 'washboard'):
                n = f.count if f.kind == 'washboard' else 1
                r = f.height
                for j in range(n):
                    u = r + j * f.spacing
                    px, py = ox + u * c - vm * s, oy + u * s + vm * c
                    # capsule lying across the path (axis = local v), half buried
                    out.append(f'<geom name="t{i}_{j}" class="terrain" type="capsule" '
                               f'size="{r:.4g} {half_len:.4g}" pos="{f6(px, py, 0)}" zaxis="{f6(-s, c, 0)}"/>')
            elif f.kind == 'carpet':
                # thin soft layer: softer contact (solref) than the floor; solmix makes it win
                u = f.length / 2
                px, py = ox + u * c - vm * s, oy + u * s + vm * c
                out.append(f'<geom name="t{i}" class="terrain" type="box" material="carpet" '
                           f'size="{f6(f.length / 2, half_len, f.height / 2)}" pos="{f6(px, py, f.height / 2)}" '
                           f'xyaxes="{f6(c, s, 0, -s, c, 0)}" solref="0.03 0.6" solmix="1000"/>')
            elif f.kind == 'sill':
                u = f.width / 2
                px, py = ox + u * c - vm * s, oy + u * s + vm * c
                out.append(f'<geom name="t{i}" class="terrain" type="box" '
                           f'size="{f6(f.width / 2, half_len, f.height / 2)}" pos="{f6(px, py, f.height / 2)}" '
                           f'xyaxes="{f6(c, s, 0, -s, c, 0)}"/>')
        return '\n'.join(out)
