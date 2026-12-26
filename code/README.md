# Tray balancing on JetAuto Pro：程式與執行步驟

所有程式都在機器人的 **docker 容器 `jetauto`** 裡跑（ROS 2，`/home/ubuntu/ros2_ws/src/team5/hua`）。
- 部署：在 Mac 的 Final Project 資料夾跑 `bash deploy.sh`（scp 到主機，再 `docker cp` 進容器）。
- 進容器：`ssh <user>@<robot-ip>`，再 `docker exec -it -u ubuntu -w /home/ubuntu jetauto /bin/zsh`。

| 檔案 | 用途 |
|---|---|
| `COMMANDS.md` | 常用指令整理：連線、回 home pose、夾爪、底盤、實驗、記錄 |
| `check_robot.sh` | 確認 topic 名稱和訊息格式（已確認，見下方；換機器人時再跑） |
| `tray_level_node.py` | 托盤水平控制：`monitor` / `fixed`(B0) / `gravity`(B1) / `waiter`(B2a) / `waiter_ff`(B2b) / `ball`(B3，球位置回授。需要 `/tray/ball`：`geometry_msgs/PointStamped`，x、y 是球在托盤座標、離盤子中心的距離 [m]，stamp 用**拍照的時間**，找不到球就送 NaN。由 `ball_tracker.py` 發布) |
| `ball_detect.py` | 用顏色找球（OpenCV HSV）＋ 像素→板子座標的換算（不需要 ROS，Mac 上可測：`python3 ball_detect.py 照片.jpg`） |
| `ball_calib.py` | 校正：把球放在板子上量好的位置，擬合出 `ball_map.json`；`--tune` 看顏色遮罩 |
| `ball_tracker.py` | 手臂相機 → `/tray/ball`（B3 用）。步驟見 `COMMANDS.md` 第 8 節 |
| `tray_control.py` | 托盤控制的計算本體（不需要 ROS）。`tray_level_node.py` 和模擬器 `sim/` 都匯入它，**部署時要和 node 放在同一個資料夾**（2026-12-03 從 node 拆出來，用 tray_test1 的紀錄驗證過輸出完全相同） |
| `drive_profile.py` | 可重複的梯形速度直線行駛，同時發布「提前 preview 秒」的規劃加速度 |
| `b4_runtime.py` | B4（residual RL）在策略和 B3 之間的那一層：觀測、6 步歷史、殘差濾波、NumPy 推論、速度 governor、看門狗。不需要 ROS、不需要 torch。**模擬也匯入它**，所以和訓練時完全一樣 |
| `b4_node.py` | B4 實車節點 = `tray_level_node.py`（mode `ball`）+ 策略 + 自己發 `cmd_vel` 直線開 + 看門狗（出問題退回 B3）。需要同資料夾的 `policy_np.npz`（`sim/scripts/export_policy.py` 匯出）。步驟見 `COMMANDS.md` 第 9 節 |
| `MEASURE.md` | 實車量測流程（相機盲區與視野、伺服階梯響應、調水平誤差、底盤、球、延遲），量到的數字要更新到模擬 |
| `tools/servo_step.py` | 伺服階梯響應：送 ±5°、±10°，一直讀位置，印出延遲、上升時間、超越量，存 CSV |

## 已在機器人上確認（2026-11-27，ROS 2 Humble）

- 手臂指令：`/ros_robot_controller/bus_servo/set_position`，`ros_robot_controller_msgs/ServosPosition`：`float64 duration`（秒）、`position[]{uint16 id, uint16 position}`
- IMU：`/imu_corrected`（校正後，約 87 Hz，`sensor_msgs/Imu`）；`/imu` 是經過 imu_filter 的版本
- 底盤：`/controller/cmd_vel`；伺服狀態：`/controller_manager/servo_states`
- 手臂 ID 1–5，夾爪 10；位置 0–1000
- 角度 = (500 − 位置) × 0.24°，正 = 往前傾（URDF 關節軸 +y）
- **Home pose（預設，2026-12-11 起）**：`[500, 667, 14, 509, 504]`，手臂收在車身上方、夾指左右，托盤綁在兩根手指上面。這是在車上用球調平的。
  - 舊的裝法（夾指上下、直接夾托盤邊緣）：`[500, 667, 14, 444, 875]`，讀回約 `[497, 663, 13, 442, …]`，夾爪約下垂 2.6°
- 方向已驗證：伺服 4 位置變小 → 夾爪前端往下（`pitch_sign = -1`）；伺服 5 位置變大 → 從車後看順時針（`roll_sign = +1`）
- 共用機器人：別人可能把手臂留在其他姿勢，動手臂前先讀位置

## Step 1：找 home pose、裝托盤

1. 用 `ros2 topic pub --once /ros_robot_controller/bus_servo/set_position ...`一次動一顆、慢慢調（duration 2 秒以上），把手臂擺成：**夾爪水平朝前、手臂收在車身上方、不要伸長**（伺服扭力限制，見 proposal）。
2. 用 `/ros_robot_controller/bus_servo/get_state` 讀 ID 1–5 的位置，這就是 `home_pulses`。
3. 托盤鎖在夾爪上，托盤面水平。在這個姿勢下，伺服 4 應控制托盤 pitch、伺服 5 控制 roll。

## Step 2：校正 IMU 軸向和伺服方向

先做水平歸零（只要做一次；IMU 平放時有約 6° 的 pitch 偏差）。車子放在**平地**上、不要碰它：
```bash
python3 tray_level_node.py --ros-args -p mode:=monitor -p calibrate:=true
```
會存成 `imu_level_calib.json`，之後每次啟動自動載入，所以實驗可以從斜坡上開始。每次啟動的前 2 秒也會估計 gyro bias，這段時間車子要保持靜止。

```bash
python3 tray_level_node.py --ros-args -p mode:=monitor
```
- IMU 板子轉了 −90°（URDF `imu_joint`），所以預設 `imu_forward_axis:=y`、`imu_left_axis:=-x`（2026-11-27 已驗證）。
- 用手把車頭抬高：`gravity pitch` 應該變**正**，否則改 `imu_forward_axis`。
- 抬高車的右側：`gravity roll` 應該變**正**，否則改 `imu_left_axis`。
- 也確認 IMU 頻率（應 ≥ 50 Hz）。

再用 `gravity` 模式，把車放在斜坡上，看托盤有沒有變水平。（方向已驗證，正常情況不用改 `pitch_sign` / `roll_sign`）：
```bash
# home_pulses 預設是 [500, 667, 14, 509, 504]；裝托盤後若不水平，微調第 4 個值
python3 tray_level_node.py --ros-args -p mode:=gravity
```

## Step 3：實驗（B0 / B1 / B2a / B2b）

終端機 A：`python3 tray_level_node.py --ros-args -p mode:=<mode>`
終端機 B：`ros2 bag record /imu /tray/tilt_gravity /tray/tilt_specific_force /tray/tilt_cmd /tray/planned_accel /controller/cmd_vel -o run_<terrain>_<mode>_<n>`
終端機 C：`python3 drive_profile.py --ros-args -p distance:=1.0 -p v_max:=0.3 -p a_max:=0.5 -p go_and_return:=true`

每個 (地形, 模式) 跑 5 次以上。

## 評估指標

只看車上的 IMU 不夠，因為它量到的是車身，不是托盤。建議在托盤上加一個 IMU 當作 ground truth：
- 最快：手機跑 **phyphox**，貼在托盤上（注意重量會增加伺服負載）。
- 較好：MPU6050 + ESP32（約 10 g），透過 Wi-Fi 傳到 ROS。

指標：
- 托盤相對於 g（B1 目標）和相對於 g − a（B2 目標）的傾角誤差 RMS 和最大值
- 托盤上的水平加速度 RMS（物體會不會滑動，取決於它和 μg 的比值）
- 成功率：物體倒下或滑落的次數（積木、疊積木、杯子）
- 伺服延遲：從 `/tray/tilt_cmd` 到托盤 IMU 實際轉動的時間差
