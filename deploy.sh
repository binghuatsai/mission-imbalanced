#!/usr/bin/env bash
# Copy ./code/* + the B4 policy from this Mac into the JetAuto docker container:
#   Mac  --scp-->  host ~/hua_upload  --docker cp-->  container /home/ubuntu/ros2_ws/src/team5/hua
# Usage (from the repo root):  ROBOT=<user>@<robot-ip> bash deploy.sh
# 中文：只複製檔案，不會啟動任何程式、不會動到車。車上的校正檔（imu_level_calib.json、ball_map.json）會保留。
set -euo pipefail

ROBOT=${ROBOT:?set ROBOT=<user>@<robot-ip> first}   # 中文：先 export ROBOT=帳號@機器人IP
CONTAINER=jetauto
DEST=/home/ubuntu/ros2_ws/src/team5/hua
POLICY=sim/out/rl/b4_v3_np/policy_np.npz      # 實車用「不用地形預覽」的版本
cd "$(dirname "$0")"
find code -name __pycache__ -type d -prune -exec rm -rf {} +

# one shared connection, so the password is asked only once
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%C" -o ControlPersist=60)

ssh "${SSH_OPTS[@]}" "$ROBOT" 'rm -rf ~/hua_upload && mkdir -p ~/hua_upload'
scp "${SSH_OPTS[@]}" -r code/* "$POLICY" "$ROBOT":~/hua_upload/   # -r: code/ has subfolders (tools/)
ssh "${SSH_OPTS[@]}" "$ROBOT" "docker exec -u ubuntu $CONTAINER mkdir -p $DEST \
  && docker cp ~/hua_upload/. $CONTAINER:$DEST/ \
  && docker exec -u root $CONTAINER chown -R ubuntu:ubuntu $DEST"

# check that what arrived is what we sent
want=$( { (cd code && find . -type f ! -name .DS_Store -exec md5 -r {} +); md5 -r "$POLICY" | sed "s#$POLICY#./policy_np.npz#"; } \
        | sed -E 's/ +/  /' | sort -k2)
echo "$want" | ssh "${SSH_OPTS[@]}" "$ROBOT" "docker exec -i -u ubuntu -w $DEST $CONTAINER md5sum -c --quiet -" \
  && echo "Deployed to $CONTAINER:$DEST ($(echo "$want" | wc -l | tr -d ' ') files verified)"
