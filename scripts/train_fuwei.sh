#!/bin/bash
# Usage: bash scripts/train_fuwei.sh maniflow_image_timm_policy_dex fuwei_task_image 0901 0 1

# 1. 获取命令行参数
alg_name=${1}       # 算法名称 (对应 config 文件名)
task_name=${2}      # 任务名称 (对应 config 中的 task)
addition_info=${3}  # 区分实验名称的附加信息
seed=${4}           # 随机种子
gpu_id=${5}         # 指定 GPU ID

# 参数检查
if [[ -z "$gpu_id" ]]; then
    echo "Usage: $0 <alg_name> <task_name> <addition_info> <seed> <gpu_id>"
    exit 1
fi

# 获取项目根目录
base_path="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 数据集路径 (Zarr)
dataset_dir="/home/wuwenjing/ManiFlow_Policy/ManiFlow/data/fuwei/S6.zarr"

# 检查数据是否存在
if [ ! -d "$dataset_dir" ]; then
    echo "Error: Data directory not found at: ${dataset_dir}"
    exit 1
fi

camera_args=""

case $addition_info in
    # 情况 A: 只有头部 + 胸部 (S6, S7 是这种情况)
    S6|S7)
        echo -e "\033[36mConfig: Top + Middle Cameras Only\033[0m"
        camera_args="~fuwei_task.shape_meta.obs.camera_left_wrist ~fuwei_task.shape_meta.obs.camera_right_wrist"
        ;;

    # 情况 B: 头部 + 胸部 + 左腕 (假设 S3, S4, S5 是这种情况)
    S5)
        echo -e "\033[36mConfig: Top + Middle + Left Wrist\033[0m"
        camera_args="~fuwei_task.shape_meta.obs.camera_right_wrist"
        ;;

    # 情况 C: 头部 + 胸部 + 右腕 (假设 S7 是这种情况)
    S1|S2)
        echo -e "\033[36mConfig: Top + Middle + Right Wrist\033[0m"
        camera_args="~fuwei_task.shape_meta.obs.camera_left_wrist"
        ;;
    
    *)
        echo "Error: Unknown task ID ${addition_info}. Please check train_fuwei.sh case statement."
        exit 1
        ;;
esac


clean_task_name="${task_name}_${addition_info}"

exp_name="${clean_task_name}-${alg_name}" 
run_dir="${base_path}/ManiFlow/ckpt/${exp_name}_seed${seed}"


# 4. 环境变量设置
export CUDA_VISIBLE_DEVICES=${gpu_id}
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false

# 打印信息确认
echo -e "\033[33mTask: ${clean_task_name} | Seed: ${seed} | GPU: ${gpu_id}\033[0m"
echo -e "\033[33mOutput: ${run_dir}\033[0m"

# 5. 执行训练
cd "${base_path}/ManiFlow/maniflow/workspace"

python train_maniflow_fuwei_workspace.py \
    --config-name="${alg_name}.yaml" \
    fuwei_task="${task_name}" \
    fuwei_task.dataset.data_dir="${dataset_dir}" \
    hydra.run.dir="${run_dir}" \
    training.debug=False \
    training.seed="${seed}" \
    training.device="cuda:0" \
    exp_name="${exp_name}" \
    logging.mode=online \
    checkpoint.save_ckpt=True \
    ${camera_args}