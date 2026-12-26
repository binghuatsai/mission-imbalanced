"""Find the ball in an arm-camera image and convert it to plate coordinates. No ROS needed.

Used by ball_tracker.py (on the robot) and ball_calib.py (calibration); can be tested on a laptop:
  python3 ball_detect.py image.jpg [more.jpg ...]       # writes <image>_det.jpg with the detection drawn

【中文導讀】
相機幾乎貼著板子、從側面看球（見 results/cam_plate_ball.jpg），所以：
  * 左右位置：看球在畫面上的左右（u）
  * 前後位置：看球「看起來多大」（半徑 r，離得越近越大）
找球的步驟（detect_ball）：
  1. 轉成 HSV，留下「橘色、夠鮮豔、夠亮」的像素（背景的紙箱也是橘色但比較暗）
  2. 去雜點，找出一塊一塊的區域
  3. 每一塊算「有多圓」，太小、太不圓的丟掉，留分數最高的
  4. 由遮罩估一個大概的圓，再找球的實際邊緣擬合橢圓（refine_ellipse）→ 球心 (u, v)、等效半徑 r = √(ab)（像素）
換算到板子座標（BallMap）：用校正（ball_calib.py）時量到的點做最小平方法擬合
  x = a · f，y = b · f，f = [1, 1/r, s/r, s²/r, s³/r]，s = (u − 320)/320
前三項是針孔相機模型：距離 ∝ 1/r，左右偏移 ∝ s/r；後兩項修正廣角鏡頭的變形。不用知道相機的焦距、角度。
為什麼不用球在畫面的高度 v：
  * 相機鏡頭和球心差不多一樣高，v 幾乎不隨距離改變，沒有資訊
  * 相機裝在 link4 上：pitch（伺服 4）時相機跟著板子一起轉，沒影響；
    roll（伺服 5）時板子相對相機轉，板子上的點會上下移動，用 v 會被騙。
    模擬裡量過：roll 8° 時球心只橫移 0.27 cm（轉軸幾乎就在板面上），所以 u、r 不受影響。
"""
import json
import math
import sys

import cv2
import numpy as np

DEFAULT_DETECT = {
    # OpenCV HSV: H 0-180, S 0-255, V 0-255. Measured on results/cam_plate_ball.jpg (2026-12-04):
    #   ball      H 9-28 (median 16)  S 74-198 (median 149)  V 255 (over-exposed)
    #   wood cabinet behind  H 11  S median 88   V ~225   <- also orange-ish, so S must be > ~120
    #   cardboard box        H 12  S median 152  V median 174 (darker -> V threshold)
    # The top of the ball is a highlight with low S and drops out of the mask; that is fine
    # because the circle is taken from the blob's width and bottom (see below).
    # 中文：攝影機白平衡偏暖、球過曝，木櫃也偏橘，所以飽和度門檻要 > 120 才分得開。
    #      換場地/燈光後用 ball_calib.py --tune 看遮罩重新調。
    'h_lo': 3, 'h_hi': 25, 's_lo': 140, 'v_lo': 200,
    'min_radius_px': 30,       # on the plate the ball is always bigger (85 px at the centre, 2026-12-11)
    'max_radius_px': 200,
    'min_fill': 0.40,          # blob area / enclosing-circle area (top highlight is missing)
    'roi_top': 0.25,           # ignore the top 25 % of the image (shelves, posters)
    # The ball sits ON the plate, whose far edge is at ~70 % of the image height, so the ball's
    # bottom is always below ~60 %. Rejects orange things in the room (e.g. the coffee bag).
    # 中文：球一定放在板子上，球的最下緣一定在畫面 60% 高度以下 → 背景的橘色東西都排除
    'min_bottom': 0.60,
    'refine': True,            # fit an ellipse to the ball's edge (refine_ellipse)
    'min_edge': 0.6,           # fraction of the ball's edge that must be found (real ball: >= 0.67, hands: less)
    'tail_frac': 0.25,         # opening kernel / blob size: cuts off background stuck to the ball
}

# extra (s_lo, v_lo) colour thresholds, tried in this order when the first one finds no round edge
SEEDS = [(170, 200), (120, 140), (140, 110), (100, 110)]
MAX_TRIES = 6


def _fit_ellipse(P):
    """Least-squares ellipse through P (n, 2) -> (cx, cy, semi-axis 1, semi-axis 2, angle) or None."""
    x, y = P[:, 0], P[:, 1]
    D = np.column_stack([x * x, x * y, y * y, x, y])
    A, B, C, E, F = np.linalg.solve(D.T @ D + 1e-9 * np.eye(5), D.sum(axis=0))      # A x^2 + ... = 1
    M = np.array([[A, B / 2], [B / 2, C]])
    if np.linalg.det(M) <= 1e-9:
        return None
    c = -0.5 * np.linalg.solve(M, [E, F])
    k = 1.0 + c @ M @ c
    w, V = np.linalg.eigh(M / k)
    if w[0] <= 0:
        return None
    return c[0], c[1], 1 / math.sqrt(w[0]), 1 / math.sqrt(w[1]), math.atan2(V[1, 0], V[0, 0])


def _radius_at(el, ang):
    """Distance from the ellipse centre to its edge in direction ang."""
    _, _, a, b, th = el
    return a * b / np.sqrt((b * np.cos(ang - th)) ** 2 + (a * np.sin(ang - th)) ** 2)


def _refine_once(lab_b, u, v, r, n_rays):
    h, w = lab_b.shape
    ang = np.arange(n_rays) * 2 * math.pi / n_rays
    rad = np.arange(0.6 * r, 1.45 * r, 1.0)
    X = u + np.outer(np.cos(ang), rad)
    Y = v + np.outer(np.sin(ang), rad)
    inside = (X >= 1) & (X <= w - 2) & (Y >= 1) & (Y <= h - 2)
    prof = cv2.remap(lab_b, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    k = 2
    drop = np.where(inside[:, :-2 * k] & inside[:, 2 * k:], prof[:, :-2 * k] - prof[:, 2 * k:], 0.0)
    i = drop.argmax(axis=1)
    ok = drop[np.arange(n_rays), i] > 6.0
    if ok.sum() < 12:
        return None
    d = rad[i + k][ok] / r                   # 以初始圓心為原點、r 為單位
    P = np.column_stack([np.cos(ang[ok]) * d, np.sin(ang[ok]) * d])

    # RANSAC，一次算完 80 組（每組 3 個點決定一個圓）；寫成迴圈在 Jetson 上要 100 ms 以上
    # 固定的亂數：同一張圖永遠得到同樣的結果
    T = P[np.random.default_rng(0).integers(0, len(P), (80, 3))]
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    ab, ac = B - A, C - A
    det = 2 * (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    good = np.abs(det) > 1e-3                # 三點幾乎共線（或重複）就不用
    det = np.where(good, det, 1.0)
    b2, c2 = (ab ** 2).sum(axis=1), (ac ** 2).sum(axis=1)
    cu = (ac[:, 1] * b2 - ab[:, 1] * c2) / det
    cv = (ab[:, 0] * c2 - ac[:, 0] * b2) / det
    cr = np.hypot(cu, cv)
    cu, cv = cu + A[:, 0], cv + A[:, 1]
    good &= (cr > 0.65) & (cr < 1.4) & (np.hypot(cu, cv) <= 0.6)
    if not good.any():
        return None
    err = np.abs(np.hypot(P[:, 0] - cu[:, None], P[:, 1] - cv[:, None]) - cr[:, None])     # (80, 點數)
    m = np.where(good, (err < 0.08).sum(axis=1), 0).argmax()
    sel = err[m] < 0.08                      # 先用寬的門檻（橢圓和圓會差 5 % 左右）
    el = (cu[m], cv[m], cr[m], cr[m], 0.0)
    for tol in (0.06, 0.04, 0.03):
        if sel.sum() < 12:
            return None
        if sel.sum() >= 0.6 * n_rays:
            el = _fit_ellipse(P[sel])
            if el is None or max(el[2], el[3]) > 1.4 * min(el[2], el[3]):
                return None
        else:                                # 看到的邊緣太少（被畫面切掉）：橢圓定不出來，用圓
            Q = P[sel]
            a, b, q = np.linalg.lstsq(np.column_stack([2 * Q, np.ones(len(Q))]), (Q ** 2).sum(axis=1), rcond=None)[0]
            rr = math.sqrt(max(q + a * a + b * b, 1e-6))
            el = (a, b, rr, rr, 0.0)
        dx, dy = P[:, 0] - el[0], P[:, 1] - el[1]
        sel = np.abs(np.hypot(dx, dy) - _radius_at(el, np.arctan2(dy, dx))) < tol
    if sel.sum() < max(12, 0.4 * n_rays):
        return None
    return u + r * el[0], v + r * el[1], r * el[2], r * el[3], el[4], sel.sum() / n_rays


def refine_ellipse(lab_b, u, v, r, n_rays=72):
    """Colour-blob circle (u, v, r) -> ellipse on the ball's real edge:
    (u, v, semi-axis 1, semi-axis 2, angle, fraction of the edge found), or None.

    中文：顏色遮罩的大小會跟著光線變（反光、陰影、自動白平衡），半徑會差到 8 %，前後距離就差 1 cm。
    這裡只把遮罩當成「大概在哪」：從圓心往 72 個方向看，找 Lab 的 b（黃－藍）掉最快的地方 = 球的邊緣，
    再擬合（部分方向找錯也沒關係）。重複幾次，每次從更準的圓心開始。
    為什麼是橢圓：鏡頭是廣角，球在畫面旁邊會變形（2026-12-11 在 y = −5 cm 實測：寬 140、高 155 px），
    硬套圓的話會在兩個答案之間跳來跳去。"""
    best = None
    for _ in range(4):
        e = _refine_once(lab_b, u, v, r, n_rays)
        if e is None:
            break
        moved = math.hypot(e[0] - u, e[1] - v)
        u, v, r = e[0], e[1], math.sqrt(e[2] * e[3])
        best = e
        if moved < 1.0 or e[5] < 0.5:    # 已經穩定；或邊緣找到不到一半（多半不是球），不用再花時間
            break
    return best


def _blobs(mask, c):
    """Ball-like blobs in a colour mask, best first."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * c['min_radius_px'] ** 2 * 0.5:
            continue
        # 中文：背景（木板、紙箱）顏色和球很像，有時會有一小塊黏在球的旁邊，寬度變大 → 半徑、距離都錯
        # （2026-12-11 實測：r 96 px，其實是 80）。用「球大小的 tail_frac 倍」的圓形做開運算，
        # 細的尾巴會被削掉，圓的球不會變。
        bx, by, bw, bh = cv2.boundingRect(cnt)
        n = int(c['tail_frac'] * min(bw, bh)) | 1
        if n >= 5:
            blob = np.zeros((bh + 2 * n, bw + 2 * n), np.uint8)      # 四周留 n px，邊緣才不會被誤削
            cv2.drawContours(blob, [cnt], -1, 255, -1, offset=(n - bx, n - by))
            # 用「離邊緣的距離」做圓形的開運算（先縮 n/2、再長回 n/2）。直接用 morphologyEx 的話，
            # 手進畫面時核心很大（> 70 px），Jetson 上要 600 ms（2026-12-11）。
            core = cv2.distanceTransform(blob, cv2.DIST_L2, 3) > n / 2
            if not core.any():
                continue
            far = cv2.distanceTransform(np.where(core, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
            blob = np.where(far <= n / 2, 255, 0).astype(np.uint8)
            parts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not parts:
                continue
            cnt = max(parts, key=cv2.contourArea) + np.array([[[bx - n, by - n]]], np.int32)
            area = cv2.contourArea(cnt)
        (u, v), r = cv2.minEnclosingCircle(cnt)
        x, y, bw, bh = cv2.boundingRect(cnt)
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        # 球頂的反光常常不在遮罩裡（變成「切掉上面一塊的圓」）：
        # 只要寬 >= 高，就用「寬度 = 直徑、最下緣 = 球底」決定圓，比外接圓穩
        if not touches and bw >= bh:
            r = bw / 2.0
            u, v = x + bw / 2.0, y + bh - r
        fill = area / max(math.pi * r * r, 1e-9)
        aspect = bh / max(bw, 1)
        if y + bh < h * c['min_bottom']:
            continue
        if not c['min_radius_px'] <= r <= c['max_radius_px'] or fill < c['min_fill'] or not (0.4 < aspect < 1.4):
            continue
        score = area * fill
        cands.append({'u': float(u), 'v': float(v), 'r': float(r), 'score': float(score),
                      'fill': float(fill), 'touches_border': bool(touches)})
    return sorted(cands, key=lambda d: -d['score'])[:3]


def detect_ball(bgr, cfg=None, return_mask=False):
    """-> dict(u, v, r, score, touches_border) in pixels, or None if no ball.

    中文：先用最嚴的顏色門檻找，找不到「邊緣真的是圓」的東西就換寬一點的門檻（SEEDS），所以亮一點、暗一點、
    白平衡變了都抓得到；木板、紙箱就算顏色過關，邊緣也過不了圓的檢查。"""
    c = dict(DEFAULT_DETECT, **(cfg or {}))
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    seeds = [(c['s_lo'], c['v_lo'])] + (SEEDS if c['refine'] else [])
    lab_b = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 2], (3, 3), 0).astype(np.float32)
    best = cut_off = mask0 = None
    tried = []                       # 試過的 (u, v, r)
    for s_lo, v_lo in seeds:
        mask = cv2.inRange(hsv, (c['h_lo'], s_lo, v_lo), (c['h_hi'], 255, 255))
        mask[: int(h * c['roi_top'])] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        mask0 = mask if mask0 is None else mask0
        for d in _blobs(mask, c):
            if not c['refine']:
                return (d, mask) if return_mask else d
            # 中文：手（膚色）進畫面時會有很多像球的色塊。和試過的差不多的跳過，而且最多試 MAX_TRIES 個，時間才有上限。
            if len(tried) >= MAX_TRIES or any(math.hypot(d['u'] - a, d['v'] - b) < 0.3 * q and
                                              0.75 < d['r'] / q < 1.33 for a, b, q in tried):
                continue
            tried.append((d['u'], d['v'], d['r']))
            e = refine_ellipse(lab_b, d['u'], d['v'], d['r'])
            if e is None or e[5] < c['min_edge']:
                if d['touches_border'] and cut_off is None:
                    cut_off = d      # 碰到畫面邊緣、擬合不出來：先留著（ball_calib 會記成盲區）
                continue
            u, v, a, b, th, edge = (float(q) for q in e)
            # 球在畫面上的半寬、半高；真的超出畫面才算「被切到」
            hw = math.hypot(a * math.cos(th), b * math.sin(th))
            hh = math.hypot(a * math.sin(th), b * math.cos(th))
            d.update(u=u, v=v, r=math.sqrt(a * b), ellipse=(a, b, th), edge=edge,
                     touches_border=bool(u - hw < 1 or u + hw > w - 2 or v - hh < 1 or v + hh > h - 2))
            if v + hh < h * c['min_bottom'] or not c['min_radius_px'] <= d['r'] <= c['max_radius_px']:
                continue
            if best is None or edge > best['edge']:
                best, mask0 = d, mask
        if best is not None and best['edge'] > 0.8:
            break                    # 邊緣找到 80 % 以上就夠了，不用再試別的顏色門檻
    if best is None:
        best = cut_off
    return (best, mask0) if return_mask else best


def features(u, v, r):
    """Features of the camera model: pinhole = [1, 1/r, s/r] (distance ~ 1/r, lateral offset ~ s/r),
    plus s^2/r, s^3/r for the wide-angle lens distortion; s = (u - 320) / 320.
    v is not used: it barely changes with distance here, and the roll servo moves the plate
    up/down relative to the camera (which sits on link4, before the roll joint).

    中文：廣角鏡頭會讓旁邊的球變小（同樣的前後距離，中央 r 85、旁邊只有 74），
    所以多兩項 s²/r、s³/r 來修正。改了這裡就要重新校正（ball_calib.py --refit）。"""
    s = (u - 320.0) / 320.0
    return np.array([1.0, 1.0 / r, s / r, s * s / r, s ** 3 / r])


class BallMap:
    """Pixel detection (u, v, r) -> ball centre on the plate (x forward, y left, metres from
    the plate centre). Coefficients come from ball_calib.py (least squares on measured points)."""

    def __init__(self, ax, ay, rms=None):
        self.ax, self.ay, self.rms = np.asarray(ax, float), np.asarray(ay, float), rms

    def __call__(self, u, v, r):
        f = features(u, v, r)
        return float(self.ax @ f), float(self.ay @ f)

    @classmethod
    def fit(cls, pixels, plate_xy):
        """pixels: [(u, v, r)], plate_xy: [(x, y)] in metres. Needs >= 8 points (15+ recommended)."""
        F = np.array([features(*p) for p in pixels])
        X = np.asarray(plate_xy, float)
        ax = np.linalg.lstsq(F, X[:, 0], rcond=None)[0]
        ay = np.linalg.lstsq(F, X[:, 1], rcond=None)[0]
        m = cls(ax, ay)
        err = np.array([np.subtract(m(*p), xy) for p, xy in zip(pixels, X)])
        m.rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
        m.residuals = err
        return m

    def save(self, path, extra=None):
        d = {'ax': self.ax.tolist(), 'ay': self.ay.tolist(), 'rms_m': self.rms,
             'features': '[1, 1/r, s/r, s^2/r, s^3/r], s = (u-320)/320'}
        d.update(extra or {})
        with open(path, 'w') as fh:
            json.dump(d, fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        if len(d['ax']) != len(features(320, 240, 80)):
            raise ValueError(f'{path} was made by an older version: run ball_calib.py again')
        return cls(d['ax'], d['ay'], d.get('rms_m')), d


def draw(bgr, det, text=None):
    out = bgr.copy()
    if det:
        if 'ellipse' in det:
            a, b, th = det['ellipse']
            cv2.ellipse(out, (int(det['u']), int(det['v'])), (int(a), int(b)), math.degrees(th), 0, 360, (0, 255, 0), 2)
        else:
            cv2.circle(out, (int(det['u']), int(det['v'])), int(det['r']), (0, 255, 0), 2)
        cv2.circle(out, (int(det['u']), int(det['v'])), 3, (0, 255, 0), -1)
    if text:
        cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


if __name__ == '__main__':
    for f in sys.argv[1:]:
        img = cv2.imread(f)
        det, mask = detect_ball(img, return_mask=True)
        print(f, det)
        txt = (f"u {det['u']:.0f} v {det['v']:.0f} r {det['r']:.1f} px" if det else 'no ball')
        stem = f.rsplit('.', 1)[0]
        cv2.imwrite(stem + '_det.jpg', np.hstack([draw(img, det, txt), cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
