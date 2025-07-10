#!/bin/bash

export GLOG_v=3

# mkdir -p parallel1
# mkdir -p parallel2
mkdir -p alone1
# mkdir -p alone2

WDIR="${WDIR:-${PWD}}"
SCRIPT="${SCRIPT:-${WDIR}/run_qwen2_5_generate.py}"
CONFIG="${CONFIG:-${WDIR}/config/predict_qwen2_5_14b_instruct.yaml}"
INPUTS="${INPUTS:-${WDIR}/config/inputs.json}"
CKPT="${CKPT:-/home/checkpoint/Qwen2.5-14B-Instruct/}"
BATCH_SIZE="${BATCH_SIZE:-16}"
BS1="${BS1:-${BATCH_SIZE}}"
SCRIPT1="${SCRIPT1:-${SCRIPT}}"
CONFIG1="${CONFIG1:-${CONFIG}}"
CKPT1="${CKPT1:-${CKPT}}"
INPUTS1="${INPUTS1:-${INPUTS}}"
BS2="${BS2:-${BATCH_SIZE}}"
SCRIPT2="${SCRIPT2:-${SCRIPT}}"
CONFIG2="${CONFIG2:-${CONFIG}}"
CKPT2="${CKPT2:-${CKPT}}"
INPUTS2="${INPUTS2:-${INPUTS}}"

RND=$(tr -dc A-Za-z0-9 < /dev/urandom | head -c 8)

# echo "Launch collocated LLM"
# cd parallel1
# cmd1="MASTER_PORT=1001 BATCH_SIZE=$BS1 MUMIN_COLLOCATION=True LCAL_IF_PORT=15074 MS_ENABLE_LCCL=on MS_DEV_RUNTIME_CONF='comm_init_lccl_only:true' MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST='MatMulAllReduce' msrun \
#     --worker_num=8 --local_worker_num=8 --master_port=1001 \
#     --log_dir=output/msrun_log --join=True --cluster_time_out=300 \
#     $SCRIPT1 \
#     --config_path $CONFIG1 \
#     --load_checkpoint $CKPT1 \
#     --input_json $INPUTS1 \
#     --is_colloc \
#     --is_first \
#     --rnd_name $RND \
#     --use_parallel"
# echo "Launch fisrt LLM"
# echo $cmd1;
# eval $cmd1 &> log.log &
# cd ..
# sleep 30
# cd parallel2
# cmd2="MASTER_PORT=2002 BATCH_SIZE=$BS2 MUMIN_COLLOCATION=True LCAL_IF_PORT=16174 MS_ENABLE_LCCL=on MS_DEV_RUNTIME_CONF='comm_init_lccl_only:true' MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST='MatMulAllReduce' msrun \
#     --worker_num=8 --local_worker_num=8 --master_port=2002 \
#     --log_dir=output/msrun_log --join=True --cluster_time_out=300 \
#     $SCRIPT2 \
#     --config_path $CONFIG2 \
#     --load_checkpoint $CKPT2 \
#     --input_json $INPUTS2 \
#     --is_colloc \
#     --rnd_name $RND \
#     --use_parallel"
# echo "Launch second LLM"
# echo $cmd2;
# eval $cmd2 &> log.log &
# cd ..
# wait

cd alone1
cmd1="MASTER_PORT=3003 BATCH_SIZE=$BS1 MUMIN_COLLOCATION=True LCAL_IF_PORT=15074 MS_ENABLE_LCCL=on MS_DEV_RUNTIME_CONF='comm_init_lccl_only:true' MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST='MatMulAllReduce' msrun \
    --worker_num=8 --local_worker_num=8 --master_port=3003 \
    --log_dir=output/msrun_log --join=True --cluster_time_out=300 \
    $SCRIPT1 \
    --config_path $CONFIG1 \
    --load_checkpoint $CKPT1 \
    --input_json $INPUTS1 \
    --use_parallel"
echo "Launch alone1 LLM"
echo $cmd1;
eval $cmd1 &> log.log &
cd ..
wait

# cd alone2
# cmd2="MASTER_PORT=4004 BATCH_SIZE=$BS2 MUMIN_COLLOCATION=True LCAL_IF_PORT=16174 MS_ENABLE_LCCL=on MS_DEV_RUNTIME_CONF='comm_init_lccl_only:true' MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST='MatMulAllReduce' msrun \
#     --worker_num=8 --local_worker_num=8 --master_port=4004 \
#     --log_dir=output/msrun_log --join=True --cluster_time_out=300 \
#     $SCRIPT2 \
#     --config_path $CONFIG2 \
#     --load_checkpoint $CKPT2 \
#     --input_json $INPUTS2 \
#     --use_parallel"
# echo "Launch alone2 LLM"
# echo $cmd2;
# eval $cmd2 &> log.log &
# cd ..
# wait
