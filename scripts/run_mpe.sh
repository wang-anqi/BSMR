#!/bin/bash

# --- 1. 设置默认参数值 ---
# 对应 env_args.key="mpe:SimpleSpread-v0" 中的场景部分
MAP_NAME="SimpleSpread-v0" 
# SEED=1725
NUM_AGENTS=3


# --- 2. 解析命令行参数 ---
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --map) MAP_NAME="$2"; shift ;;   # 修改场景，例如: SimpleSpeakerListener-v0
        # --seed) SEED="$2"; shift ;;      # 修改随机种子，现在由循环处理
        *) echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

# --- 3. 循环运行不同种子的实验 ---
for SEED in 8 18 121
do
    echo "=== 开始运行 MPE 实验 ==="
    echo "场景 (Map):       mpe:$MAP_NAME"
    echo "种子 (Seed):      $SEED"
    echo "时间限制 (Time):  $TIME_LIMIT"
    echo "=========================="

    # --- 运行 Python 主程序 ---
    # 注意：这里我们拼接了 "mpe:" 前缀，所以你只需要传入 "SimpleSpread-v0" 即可
    python3 main.py --config=smpe_mpe --env-config=gymma \
        with \
        env_args.key="mpe:$MAP_NAME" \
        env_args.num_agents=$NUM_AGENTS \
        name="belief_smpe2_3" \
        env_args.time_limit=49 \
        seed=$SEED
done

