# JetAuto Pro 常用指令（Team 5 托盤平衡）

> 除了「0. 連線」與「8. 部署」，其他指令都在 **docker 容器裡**執行。
> 機器人是共用的：動手臂前先讀位置（3.1），並確認沒有別人在操作。

## 0. 連線

```bash
ssh <user>@<robot-ip>
docker exec -it -u ubuntu -w /home/ubuntu jetauto /bin/zsh    # 進入 ROS 2 容器
echo $ROS_DISTRO                                              # 應顯示 humble
cd ~/ros2_ws/src/team5/hua                                    # 我們的程式
```

## 1. 啟動／停止底層控制

```bash
sudo systemctl stop start_app_node.service     # （主機上，非容器）停掉 app 服務
ros2 launch controller controller.launch.py    # 視窗 A：底盤＋手臂＋IMU，一直開著
```
- 停止：在視窗 A 按 Ctrl+C。
- 出現 `process has died`，或讀狀態的指令卡住：Ctrl+C 後重新 launch。
- 重新 launch 後，手臂可能回到原廠的初始姿勢，記得重新送 home pose（3.2）。

## 2. 狀態檢查（只讀，不會動）

```bash
ros2 topic echo --once /ros_robot_controller/battery    # 電池 mV，例如 data: 11800
ros2 topic hz /imu_corrected                            # IMU 頻率，應約 87 Hz
```
- **電池低於約 10500 mV 就先充電。** 3S 鋰電池充滿約 12600 mV。2026-11-27 在約 9900 mV 時發生過 USB 斷線，控制節點因此停掉。

## 3. 手臂

位置 0–1000，角度 = (500 − 位置) × 0.24°，正的角度是往前傾。ID 1–5 是手臂，10 是夾爪。
`duration` 是轉過去所花的秒數。**一定要加 `--once`，否則會一直重複送。**

### 3.1 讀目前位置（只讀）
```bash
ros2 service call /ros_robot_controller/bus_servo/get_state ros_robot_controller_msgs/srv/GetBusServoState "{cmd: [{id: 1, get_position: 1}, {id: 2, get_position: 1}, {id: 3, get_position: 1}, {id: 4, get_position: 1}, {id: 5, get_position: 1}, {id: 10, get_position: 1}]}"
```
讀夾爪溫度（夾緊時偶爾看一下）：
```bash
ros2 service call /ros_robot_controller/bus_servo/get_state ros_robot_controller_msgs/srv/GetBusServoState "{cmd: [{id: 10, get_position: 1, get_temperature: 1}]}"
```

### 3.2 回到 home pose
手臂收在車身上方，夾爪水平朝前，兩根夾指一上一下，用來夾托盤邊緣。這個指令不包含夾爪，所以不會鬆開托盤。
```bash
ros2 topic pub --once /ros_robot_controller/bus_servo/set_position ros_robot_controller_msgs/msg/ServosPosition "{duration: 4.0, position: [{id: 1, position: 500}, {id: 2, position: 667}, {id: 3, position: 14}, {id: 4, position: 500}, {id: 5, position: 500}]}"   # 托盤綁在手指上面（2026-12-04 起；舊的夾邊緣是 4: 444、5: 875）
```
- 讀回的位置大約是 `[498, 663, 12, 441, 873]`，有幾個單位的差距是正常的，原因是重力下垂。
- 如果手臂被別人移到很遠的姿勢，用 4 秒以上慢慢轉回來。
- 如果改用托盤底下的把手、夾指要左右張開，就把 `id: 5` 改成 `500`。

### 3.3 夾爪（ID 10）
位置變大是閉合、變小是張開。官方建議範圍是 200–700，超過 700 會頂到機構極限。
```bash
ros2 topic pub --once /ros_robot_controller/bus_servo/set_position ros_robot_controller_msgs/msg/ServosPosition "{duration: 1.5, position: [{id: 10, position: 300}]}"   # 張開
ros2 topic pub --once /ros_robot_controller/bus_servo/set_position ros_robot_controller_msgs/msg/ServosPosition "{duration: 1.5, position: [{id: 10, position: 900}]}"   # 夾緊托盤（注意溫度）
```

### 3.4 單獨動一顆伺服（微調用）
```bash
ros2 topic pub --once /ros_robot_controller/bus_servo/set_position ros_robot_controller_msgs/msg/ServosPosition "{duration: 2.0, position: [{id: 4, position: 500}]}"
```
- 伺服 4（前後傾）：位置變小，夾爪前端往下（托盤前低）。
- 伺服 5（左右傾）：位置變大，從車後看順時針轉（左側往上）。

## 4. 底盤

```bash
# 往前 0.1 m/s（會一直走，要另外送停止）
ros2 topic pub /controller/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.1, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
# 停止（建議在另一個視窗先準備好）
ros2 topic pub --once /controller/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

## 5. 托盤平衡程式 `tray_level_node.py`

**啟動後的前 2 秒車子要靜止**，程式會量 gyro 偏差。按 Ctrl+C 結束，手臂會花 2 秒回到 home pose。

```bash
python3 tray_level_node.py --ros-args -p mode:=monitor                         # 只讀 IMU，不動手臂
python3 tray_level_node.py --ros-args -p mode:=monitor -p calibrate:=true      # 平地歸零（只要做一次）
python3 tray_level_node.py --ros-args -p mode:=fixed                           # B0：固定 home pose，不補償
python3 tray_level_node.py --ros-args -p mode:=gravity -p max_tilt_deg:=25.0 -p max_rate_deg_s:=120.0   # B1：對齊重力
python3 tray_level_node.py --ros-args -p mode:=waiter  -p max_tilt_deg:=25.0 -p max_rate_deg_s:=120.0   # B2a：對齊 g − a（量測值）
python3 tray_level_node.py --ros-args -p mode:=waiter_ff -p max_tilt_deg:=25.0 -p max_rate_deg_s:=120.0 # B2b：g − a 前饋，搭配 drive_profile.py
```

常用參數：

| 參數 | 預設 | 說明 |
|---|---|---|
| `max_tilt_deg` | 25 | 托盤最多轉幾度。伺服 4、5 都在 500 附近，兩邊都還有很多空間（舊的裝法伺服 5 在 875，最多只能 25°） |
| `max_rate_deg_s` | 120 | 托盤每秒最多轉幾度 |
| `home_pulses` | `[500, 667, 14, 509, 504]` | 2026-12-11 調平的值。不水平時微調第 4 個（前後）、第 5 個（左右）值，每 1 約 0.24° |
| `servo_duration` | 0.01 | 叫伺服花多久走到（秒）。一定要比 0.02 短，不然手臂會慢 0.27 秒 |
| `lpf_hz` | 4.0 | waiter 模式的低通濾波頻率 |
| `cf_tau` | 1.0 | gravity 模式的互補濾波時間常數（秒） |

如果畫面出現 `IMU silent ... NOT sending servo commands`：代表 IMU 中斷，程式已經自動停止送伺服指令。請檢查電池，並重新啟動視窗 A。

## 6. 可重複的直線行駛 `drive_profile.py`

```bash
# 前進 1 m 再退回，最高速度 0.3 m/s，加速度 0.5 m/s²，提前 0.1 s 發布規劃好的加速度
python3 drive_profile.py --ros-args -p distance:=1.0 -p v_max:=0.3 -p a_max:=0.5 -p preview:=0.1 -p go_and_return:=true
```
車子前方和後方都要留 1.2 m 以上的空間。按 Ctrl+C 會送出停止指令。

## 7. 記錄實驗資料

```bash
cd ~/ros2_ws/src/team5/hua
ros2 bag record /imu_corrected /tray/ball /tray/ball_px /tray/tilt_gravity /tray/tilt_specific_force /tray/tilt_cmd /tray/planned_accel /controller/cmd_vel -o <地形>_<模式>_<次數>
ros2 bag info <資料夾名>
```

## 8. 球追蹤 + B3（球位置回授）

需要三個視窗，都在容器裡、`cd ~/ros2_ws/src/team5/hua`。視窗 A（`controller.launch.py`）照常開著。

```bash
ros2 launch peripherals usb_cam.launch.py          # 視窗 B：手臂相機（只有 8.1、8.2 需要，8.3 以後要關掉）
```

### 8.1 看顏色遮罩（只讀，不會動）
```bash
python3 ball_calib.py --tune      # 每秒寫一次 /tmp/ball_tune.jpg（左：找到的圓，右：遮罩）
```
- 拿回 Mac 看：主機上 `docker cp jetauto:/tmp/ball_tune.jpg ~/hua_upload/`，Mac 上 `scp <user>@<robot-ip>:~/hua_upload/ball_tune.jpg results/`
- 綠色圓要剛好框住球，背景不能有白色塊。框不到球就調低 `s_lo`，背景被誤抓就調高（見 `ball_detect.py` 的 `DEFAULT_DETECT`）

### 8.2 校正（手臂在 home、板子水平、車子不動）
```bash
python3 ball_calib.py             # 依指示把球放到 26 個位置，每個按 Enter；看不到的位置輸入 s（會記成盲區），放錯了輸入 b 回上一點。被畫面邊緣切到的點自動記成盲區
python3 ball_calib.py --refit     # 只重算（用存下來的 ball_calib_points.json）
```
- 座標：原點 = 板子中心，x 往前（遠離相機），y 往左（從車後面看）。程式會告訴你「球心距前緣、左緣各幾公分」，用尺量。
- 結束時印出每點誤差，RMS < 5 mm 就好。結果存在 `ball_map.json`。
- **重新綁板子、改 home pose、換球之後都要重新校正。**

### 8.3 球追蹤節點（只讀相機，不會動）
```bash
python3 ball_tracker.py                                              # 視窗 C（先把視窗 B 的 usb_cam 按 Ctrl+C 關掉）
python3 ball_tracker.py --ros-args -p debug_jpg:=/tmp/ball_debug.jpg  # 另外每 0.5 s 存一張標註過的畫面
ros2 topic echo /tray/ball                                           # 另一個視窗看輸出（公尺）
```
每 2 秒印：fps、找到球的比例、處理時間、`capture->out`（拍照到送出球位置的延遲，應 < 130 ms）、球的位置。
- **usb_cam 只有校正（8.1、8.2）時要開**；球追蹤時要關掉，因為它的畫面會晚 200 ms（2026-12-11 實測），這樣 B3、B4 在模擬裡幾乎必掉球。`ball_tracker.py` 會自己讀相機。
用手把球放到幾個量好的位置，確認印出來的 x、y 對（誤差 1 cm 內）、左右沒有顛倒。

### 8.4 B3（會動手臂）
先在車子**不動**時測，增益和最大角度先調小：
```bash
python3 tray_level_node.py --ros-args -p mode:=ball -p ball_base_mode:=gravity \
  -p ball_max_tilt_deg:=5.0 -p ball_wn:=1.5
```
- 用手輕推球：板子應該往「把球推回中間」的方向傾（球在前面 → 前緣抬高；球在左邊 → 左邊抬高）。方向相反就馬上 Ctrl+C。
- 沒問題再改回預設（`ball_wn` 2.5、`ball_max_tilt_deg` 8），然後用 `drive_profile.py`（第 6 節）在平地慢慢開。
- 開過一次後再換 `ball_base_mode:=waiter_ff`（搭配 drive_profile 的前饋）。
- 記錄：第 7 節的 `ros2 bag record` 後面加上 `/tray/ball /tray/ball_px`。

| 參數 | 預設 | 說明 |
|---|---|---|
| `ball_wn` | 2.5 | 球回中心的速度（rad/s），越大越積極，太大會來回晃 |
| `ball_zeta` | 0.8 | 阻尼，越大越不會衝過頭 |
| `ball_max_tilt_deg` | 8 | 球回授最多加幾度 |
| `ball_k` | 0.6 | 球的加速度 = ball_k × g × 傾角（空心球 0.6，實心 0.71） |
| `ball_act_delay` | 0.12 | 伺服延遲（秒），用來往前預測（2026-12-11 實測後調整） |
| `ball_timeout` | 0.8 | 超過這麼久沒看到球就不做球回授 |
| `ball_rim_x` / `ball_rim_y` | 0.10 / 0.155 | 球中心最遠能到哪（前後、左右的半長）。已經是平板的尺寸，不用設 |

## 9. B4（residual RL，會動手臂、會開車）

先完成第 8 節（`ball_tracker.py` 在跑、`ball_map.json` 校正好）。策略檔 `policy_np.npz` 要和 `b4_node.py` 放在同一個資料夾
（在 Mac 上 `uv run python scripts/export_policy.py out/rl/b4_v3_np`，再把 `out/rl/b4_v3_np/policy_np.npz` 複製到 `code/`，`bash deploy.sh`）。
**目前只能用不用地形預覽的 `b4_v3_np`**（`deploy.sh` 會自動一起傳）。

**視窗 G（保險，開車測試時一直開著）**：原廠底盤沒有逾時保護，程式當掉車子會一直走；這個會在 0.3 s 沒有新指令時停車。
```bash
python3 cmd_vel_guard.py
```

依序做，前一步沒問題才做下一步。開車的指令**按 Enter 才會出發，再按一次 Enter = 停車**：
```bash
# 1) 只動手臂、不開車。用手慢慢傾斜車身、輕推球，看板子會不會把球推回中間
#    speed_cap:=0.0 不能漏：沒有的話程式會假裝開完 1 m 就結束 B4，後面測到的只有 B3
python3 b4_node.py --ros-args -p drive:=false -p speed_cap:=0.0 -p ball_base_mode:=gravity -p residual_scale:=0.0   # 先純 B3
python3 b4_node.py --ros-args -p drive:=false -p speed_cap:=0.0 -p ball_base_mode:=gravity -p residual_scale:=0.5   # 再加一半的 B4
python3 b4_node.py --ros-args -p drive:=false -p speed_cap:=0.0 -p ball_base_mode:=gravity                          # B4 全開

# 2) 車身墊高、輪子懸空：確認輪子方向，測 Enter 停車、Ctrl+C 停車，再用另一個視窗 kill -9 測 guard
python3 b4_node.py --ros-args -p distance:=1.0 -p speed_cap:=0.4 -p fallback_scale:=0.0 -p latch:=true

# 3) 平地 1 m，最高 0.12 m/s，球掉了或看不到就停車
python3 b4_node.py --ros-args -p distance:=1.0 -p speed_cap:=0.4 -p fallback_scale:=0.0 -p latch:=true

# 4) 平地 2 m，最高 0.3 m/s（訓練的速度）
python3 b4_node.py --ros-args -p distance:=2.0 -p fallback_scale:=0.0 -p latch:=true
```
- `residual_scale`：RL 殘差打折（0 = 純 B3，1 = 全部）；`speed_cap`：速度上限，相對 0.3 m/s。
- `fallback_scale`：看門狗觸發時的速度（預設 0.6 = 退回 B3 繼續開；**測試時用 0 = 停車**）。
- 終端機每 0.5 s 印：走了多遠、速度、殘差、看門狗 gain（< 1 會顯示 `FALLBACK (原因)`）。
- `/b4/residual`：x = 殘差 roll、y = 殘差 pitch（度），z = 目標速度（m/s）。
- 記錄：第 7 節的 `ros2 bag record` 後面加上 `/tray/ball /tray/ball_px /b4/residual`。
- Ctrl+C 會先停車再回 home pose。

## 10. 部署（在 Mac 上，Final Project 資料夾）

```bash
bash deploy.sh      # 把 code/* 複製進容器的 ~/ros2_ws/src/team5/hua/（會覆蓋同名檔案）
```
