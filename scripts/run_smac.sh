#!/bin/bash

# --- 1. 设置默认参数值 ---
# 如果命令行没有传参，将使用这些默认值
MAP_NAME="4m_vs_3m"
LR=0.0005
LR_BELIEF=0.0005
# 定义要循环的四个seed值（bash数组语法）
seeds=(5  78)
# seeds=(1457)
export CUDA_VISIBLE_DEVICES=2


# --- 2. 解析命令行参数 ---
# 支持 --map, --lr, --lr_belief 三种参数（seed由内部数组控制）
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --map) MAP_NAME="$2"; shift ;;
        --lr) LR="$2"; shift ;;          # 新增：解析 lr
        --lr_belief) LR_BELIEF="$2"; shift ;; # 新增：解析 lr_belief
        --seed) 
            echo "警告: 已忽略命令行传入的seed参数，将使用内置的seed数组运行四次实验"
            shift 2
            ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

# --- 3. 循环运行四次实验 ---
echo "=== 开始运行 SMAC 实验（共${#seeds[@]}次） ==="
echo "地图 (Map):       $MAP_NAME"
echo "学习率 (LR):      $LR"
echo "信念学习率 (LR_B): $LR_BELIEF"
echo "使用的Seed列表:   ${seeds[*]}"
echo "=========================================="

# 遍历seed数组，依次运行实验
for index in "${!seeds[@]}"; do
    SEED=${seeds[$index]}
    echo -e "\n========== 开始运行第 $((index+1)) 次实验 =========="
    echo "当前Seed值: $SEED"
    
    # --- 运行 Python 主程序 ---
    # 使用 'with' 关键字将参数动态传给 sacred 配置系统
    # 注意：确保脚本是在包含 main.py 的根目录下运行，或者调整路径
    python3 main.py --config=smpe_smac --env-config=sc2 \
        with \
        env_args.map_name="$MAP_NAME" \
        seed="$SEED" \
        lr="$LR" \
        lr_belief="$LR_BELIEF"
    
    # 检查上一次命令是否执行成功
    if [ $? -eq 0 ]; then
        echo "第 $((index+1)) 次实验完成 (Seed: $SEED)"
    else
        echo "错误: 第 $((index+1)) 次实验失败 (Seed: $SEED)"
        # 可选：如果希望某个seed失败后停止全部实验，取消下面的注释
        # exit 1
    fi
done

echo -e "\n=== 所有 ${#seeds[@]} 次实验执行完毕 ==="