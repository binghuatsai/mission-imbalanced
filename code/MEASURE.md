# 實車量測流程（縮小 sim-to-real gap）

目前 B4 是用**估計值**訓練的過渡版（`b4_v3`、`b4_v3_np`）。下面的量測做完後，把數字更新到模擬，
再以「量到的值 ± 20–30 %」當 DR 範圍重新訓練一次。依優先順序排，**第 1、2 項最重要**。

共通準備：
- 視窗 A：`ros2 launch controller controller.launch.py`（底層控制，一直開著）
- 視窗 B：`ros2 launch peripherals usb_cam.launch.py`（手臂相機，第 1、6 項需要）
- 先回 home pose（COMMANDS.md 3.2），確認電池 > 11.5 V（`ros2 topic echo --once /ros_robot_controller/battery`）。
  電壓會影響伺服速度，每次量測都記下電壓。
- 量完把產生的檔案（`.json`、`.csv`、bag 資料夾）傳回 Mac 的 `results/` 底下。
- **動手臂或開車之前先跟組員確認**（車是共用的）。

---

## 1. 相機：座標換算、近距離盲區、實際視野、誤差（約 40 分鐘）

**為什麼最重要**：模擬發現舊的 B4 v2 會把球停在相機正前方的盲區（模擬的相機模型以前在那裡誤差最小，
實際上球太近會被畫面切掉）。B4 v3 的獎勵懲罰看不到球，所以「哪裡看得到」直接決定策略的行為。

1. `python3 ball_calib.py --tune`，看 `/tmp/ball_tune.jpg` 確認顏色遮罩只抓到球（**在 demo 的場地和燈光下做**）。
2. `python3 ball_calib.py`：預設 26 個點（看得到的範圍，見程式裡的 `GRID`）。板子前後 20 cm、左右 31 cm。
   - 球被畫面邊緣切到的點會自動記成「盲區」；完全看不到的點輸入 `s`，也會記下來。
   - 產生 `ball_map.json`（換算係數）、`ball_calib_points.json`、`ball_calib_blind.json`（盲區）。
3. 靜止誤差：球放在 (0, 0)、(8, 0)、(−4, 0)、(0, 5) 各 10 秒，跑 `python3 ball_tracker.py`，
   錄 `ros2 bag record /tray/ball /tray/ball_px -o cam_static`。
4. 延遲：見第 6 項（和 IMU 一起量）。

**套回模擬**：`ball_calib_blind.json` → `TrialConfig.cam_min_dist`、`cam_hfov_deg`；
靜止時 `/tray/ball` 的標準差 → `cam_noise`、`cam_noise_x_factor`；找到球的比例 → `cam_dropout`。

## 2. 伺服：延遲、上升時間、超越量（約 15 分鐘）

**先關掉** `tray_level_node.py` / `b4_node.py`（不能有別的程式在送手臂指令）。

```bash
python3 tools/servo_step.py --id 4      # 手腕 pitch：+5、−5、+10、−10°，每步讀位置 1.2 s
python3 tools/servo_step.py --id 5      # 手腕 roll
```
- 印出每一步的死區時間、10–90 % 上升時間、超越量，並存成 `/tmp/servo_step_4.csv`、`/tmp/servo_step_5.csv`。
- 讀位置是一問一答（原廠 SDK 會鎖住匯流排），大約每 10–20 ms 一筆。要更準：同時用手機慢動作（240 fps）
  從側面拍托盤和量角器。
- 托盤、球都裝著量（負載會影響超越量）。

**套回模擬**：`ServoParams.latency`、`max_speed_deg_s`、`kv`（超越量）。
另外看「到最後停在哪」：和目標差幾個 pulse → `backlash_deg`（死區）。

## 3. 調水平的誤差與板子的固定偏差（約 5 分鐘）

**為什麼**：文獻（Quanser ball balancer）把「平板安裝角度偏差」列為重要的隨機化項目。我們的板子是綁在手指上、
用肉眼調水平；B3 只有 PD、沒有積分項，固定的傾斜會讓球一直停在偏離中心的地方。

1. 車停在平地，home pose，`python3 tray_level_node.py --ros-args -p mode:=monitor`。
2. 手機開水平儀（或 phyphox 的 Inclination）平放在板子中央，記下 pitch、roll（度）。前後左右各放一次手機取平均。

**套回模擬**：DR 的 `trim4`、`trim5`（目前 ±4 pulse ≈ ±1°）。

## 4. 底盤：速度響應、壓過凸起的衝擊、里程計誤差（約 30 分鐘）

1. 地上貼膠帶標記 0、1、2 m。手機開 phyphox（Acceleration），**貼在車身上**（不是托盤上）。
2. 錄 bag：`ros2 bag record /controller/cmd_vel /odom /imu_corrected -o base_<速度>`
3. `python3 drive_profile.py --ros-args -p distance:=2.0 -p v_max:=<速度> -p a_max:=0.5`，
   速度用 0.1、0.2、0.3 各跑 2 次。用捲尺量實際停下的位置（和 2.0 m 差多少）。
4. 同樣的指令，路上放一條 1 cm 的電線（或實際比賽要用的凸起），各速度跑 2 次。
5. 如果比賽場地有側傾坡：讓車沿著坡開 1 m，量車子往下滑了幾公分（麥克納姆輪在側坡上會側滑）。

**套回模擬**：
- cmd_vel → 實際速度的響應時間 → `BaseParams.drive_kp`、`drive_ki`（目前假設 ωn 25 rad/s，可能偏快）。
  **不能用 `/odom` 的速度量**：2026-12-11 看了原廠程式，`/odom_raw` 只是把 cmd_vel 積分，沒有讀編碼器。
  改用手機慢動作拍車子對著捲尺，或 `/imu_corrected` 的加速度。
- 壓過電線時 phyphox 的加速度峰值 → `wheel_solref`（輪胎軟硬）
- 捲尺 vs `/odom` 的差 → 地形預覽的定位誤差（`PREVIEW_ERR`、`PREVIEW_DRIFT`）。
  **如果 2 m 就差超過 10 cm，就用不用預覽的 `b4_v3_np`。**
- 側坡下滑量 → `lat_force_frac`

## 5. 球：反彈係數、滾動阻力（約 10 分鐘，可以在桌上做，不用車）

1. 反彈：壓克力板平放在桌上，手機慢動作對著一把直尺，球從 20 cm 落下，讀第一次彈起的高度 h。
   反彈係數 e = √(h / 20)。做 5 次取平均。
2. 滾動阻力：板子一端墊高一點點（例如 1 mm 的紙），看球會不會自己滾；
   或在平放的板子上輕推球，慢動作量它從 v 減速到停的時間 → 減速度。

**套回模擬**：`BallParams.restitution`、`rolling_friction`。

## 6. 延遲：相機和 IMU（約 10 分鐘）

1. 跑 `python3 ball_tracker.py`，它每 2 秒會印 `capture->here`（拍照到收到的時間）和 fps。
2. 端到端延遲：錄 `ros2 bag record /tray/ball /imu_corrected -o latency`，
   球放在板子上，**用手指快速敲一下車身**（球會跳一下、IMU 會有尖峰）。
   比較 IMU 尖峰的時間和 `/tray/ball` 開始變化的時間，差就是相機的延遲（減掉 IMU 本身約 0–10 ms 的延遲）。

**套回模擬**：`cam_latency`、`cam_fps`、`cam_jitter`。

---

## 做完之後

把檔案傳回來（放 `results/measure_<日期>/`），我會：
1. 更新 `sim/jetauto_sim/params.py` 和 `episode.py` 的預設值
2. 用 `scripts/check_shared_controller.py` 的方式把實車的 bag 回放進模擬，疊圖比較（IMU、伺服角度、球的軌跡）
3. 把 DR 範圍改成「量到的值 ± 20–30 %」，重訓 B4
