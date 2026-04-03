#!/bin/bash
cd /home/yuanhx/storage/second/maab/src
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
nohup conda run -n maab bash -c "CUDA_VISIBLE_DEVICES=5 python main.py \
  --config=iql_reasoningbank_improved_v2 \
  --env-config=auction_reasoningbank_improved" \
  > ../train_${TIMESTAMP}.log 2>&1 &
echo $! > ../train_${TIMESTAMP}.pid
echo "训练已启动 - PID: $! | 日志: train_${TIMESTAMP}.log"
