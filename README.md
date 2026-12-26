# Mission: Imbalanced

**NTU Robotics 2026, Team 5.** A JetAuto Pro mobile manipulator keeps a freely rolling table-tennis ball on a rimless plate while it drives over uneven ground. IMU leveling and wrist-camera feedback (Kalman filter + PD) form the baseline, and a residual PPO policy adjusts wrist tilt and base speed on top of it.

- Demo video: https://youtu.be/LTUdwRAklg8

JetAuto Pro 的手臂撐著一塊沒有邊框的板子，車子開過不平的地面時，要讓板子上的乒乓球不掉下來。這個 repo 有實車程式、MuJoCo 模擬、訓練好的策略，以及報告用到的量測和模擬數據。

## Results（最高速 0.30 m/s，數字是掉球次數，越少越好）

| Controller | Fixed courses (/96) | Randomized (/120) |
|---|---|---|
| Feedback (B3) | 32 | 98 |
| Rule-based slowdown (B3s) | 32 | – |
| Residual PPO, preview (`b4_v3`) | 12 | 48 |
| **Residual PPO, no preview (`b4_v3_np`)** | **4** | **47** |

消融（拆解同一個 `b4_v3_np`，沒有重新訓練）：

| Variant | Fixed (/96) | Randomized (/120) |
|---|---|---|
| Feedback + governor | 35 | 98 |
| Learned speed only | 15 | 98 |
| Learned tilt only | 20 | 54 |
| Both | 4 | 47 |

## 報告數字對應的檔案

| 報告 | 數據 | 重跑的程式（在 `sim/` 執行） |
|---|---|---|
| Table III，固定路線 | `results/sim/fixed_b3_b3s_preview.csv`、`fixed_no_preview.csv` | `scripts/compare.py --modes ball ball_slow rl --policy out/rl/b4_v3_np --speeds 0.3 --seeds 6 --no-sweep` |
| Table III，隨機壓力測試 | `results/sim/stress_test.csv` | `scripts/eval_train.py --policies b3 b3_fast out/rl/b4_v3 out/rl/b4_v3_np --n 120` |
| Table IV，消融 | `results/sim/ablation_fixed.csv`、`ablation_stress.csv` | `scripts/ablate.py fixed`、`scripts/ablate.py stress` |
| Table V，手腕延遲 | `results/measure_2026-12-11/arm_tune_093027.npz` | 模型擬合：在根目錄執行 `results/measure_2026-12-11/analysis_scripts/fit.py` |
| Table VI，擬合手腕的模擬 | `results/sim/fitted_wrist.csv` | `scripts/fitted_wrist.py` |
| Table XII，早期模擬 | `results/sim/early_original_plate_model.csv`、`early_revised_plate_model.csv`（取 `speed` = 0.3） | 舊版模擬，只留數據 |
| 相機校正 | `results/measure_2026-12-11/ball_calib_points.json`、`ball_map.json`、`ball_calib_blind*.json` | `code/ball_calib.py` |
| 靜止 92 秒 | `results/measure_2026-12-11/b3_free3.npz` | – |
| 行駛測試 | `results/measure_2026-12-11/b4_drive.npz`、`results/measure_2026-12-18/b4_drive.npz` | – |

## 資料夾

| 路徑 | 內容 |
|---|---|
| `code/tray_control.py` | **核心**：板子要轉幾度（B0–B3）。不需要 ROS，實車和模擬共用同一份 |
| `code/tray_level_node.py` | ROS 2 節點：IMU、球位置 → `tray_control.py` → 伺服 |
| `code/b4_runtime.py`、`b4_node.py` | B4 的共用層（觀測、殘差濾波、速度 governor、看門狗）和實車節點 |
| `code/ball_detect.py`、`ball_calib.py`、`ball_tracker.py` | 找球、校正、發布 `/tray/ball` |
| `code/README.md`、`COMMANDS.md`、`MEASURE.md` | 實車步驟、指令、量測流程 |
| `sim/jetauto_sim/` | MuJoCo 模型、路線、RL 環境。`params.py` 是所有參數 |
| `sim/scripts/` | 訓練、比較、消融、匯出 |
| `sim/out/rl/` | 訓練好的策略：`b4_v3_np`（實車用）、`b4_v3`（有地形預覽）、`b4_v2`（早期版本） |
| `results/` | 量測和模擬數據 |
| `deploy.sh` | 把 `code/` 和策略傳到機器人的 docker 容器 |

每個程式開頭都有中文導讀。

## 安裝與執行模擬

需要 [uv](https://docs.astral.sh/uv/)。

```bash
cd sim
uv sync
```

**模擬需要原廠的車體模型。** 它的授權沒有寫明，所以這個 repo 沒有附。請從 JetAuto Pro 的 ROS 2 容器複製 `/home/ubuntu/ros2_ws/src/simulations/jetauto_description`，放到 `robot_files/jetauto_description/`（要有裡面的 `meshes/`）。

```bash
# 開 GUI 看策略跑綜合路線（Mac 要用 mjpython）
uv run mjpython scripts/run.py --course grand --mode rl --policy out/rl/b4_v3_np --speed 0.3

# 從頭訓練
uv run python scripts/train_rl.py --steps 6000000 --envs 5 --name my_policy --no-preview
```

## Demo 的實車指令

先執行 `ROBOT=<user>@<robot-ip> bash deploy.sh`，在容器裡完成 IMU 和相機校正，並開著 `ball_tracker.py`。手臂和車都會動，請先清空周圍。`home_pulses` 每台車、每次架設都不同，要重新調平。

```bash
# 車不動，平衡球
python3 b4_node.py --ros-args -p drive:=false -p speed_cap:=0.0 -p ball_base_mode:=gravity -p residual_scale:=1.0

# 山丘
python3 b4_node.py --ros-args -p distance:=2.0 -p speed_cap:=0.4 -p fallback_scale:=0.0 -p latch:=true -p residual_scale:=0.5 -p watchdog:=false -p home_pulses:="[500,667,14,492,506]"

# 洗衣板
python3 b4_node.py --ros-args -p distance:=1.0 -p speed_cap:=0.4 -p fallback_scale:=0.0 -p latch:=true -p residual_scale:=0.5 -p watchdog:=false -p home_pulses:="[500,667,14,495,506]"
```
