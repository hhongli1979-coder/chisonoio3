#!/bin/bash

WDIR="${WDIR:-${PWD}}"
SCRIPT="${SCRIPT:-${WDIR}/run_qwen2_5_generate.py}"
INPUTS="${INPUTS:-${WDIR}/config/inputs.json}"
CONFIG="${CONFIG:-${WDIR}/config/predict_qwen2_5_14b_instruct.yaml}"
CKPT="${CKPT:-/home/checkpoint/Qwen2.5-14B-Instruct/}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-Qwen-2.5-14B-8D}"

export WDIR=${WDIR}
export SCRIPT=${SCRIPT}
export CONFIG=${CONFIG}
export INPUTS=${INPUTS}
export CKPT=${CKPT}


for i in {8,16,32}
do
    export BS1=$i

    DIR="${OUTPUT_PREFIX}-Single-BS${i}"
    echo $DIR
    mkdir -p $DIR
    cd $DIR
    bash ${WDIR}/launch_qwen2_5_solo.sh
    rm -rf alone/output/transformed_checkpoint/ alone/output/strategy/
    cd ..
    sleep 5

    for j in {8,16,32}
    do
        if [ "$j" -lt "$i" ]; then
            continue
        fi

        export BS2=$j

        DIR="${OUTPUT_PREFIX}-Multi-BS${i}-BS${j}"
        echo $DIR
        mkdir -p $DIR
        cd $DIR
        bash ${WDIR}/launch_qwen2_5_colloc.sh

        rm -rf parallel1/output/transformed_checkpoint/ parallel1/output/strategy/
        rm -rf parallel2/output/transformed_checkpoint/ parallel2/output/strategy/
        cd ..
        sleep 5
    done
done
