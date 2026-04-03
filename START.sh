#!/bin/bash
# 启动训练 - 训练和测试都使用真实拍卖环境

echo "========================================"
echo "启动MAAB训练 (真实拍卖环境)"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

# 清理旧进程
ps aux | grep "python.*main.py.*iql_reasoningbank" | grep -v grep | awk '{print $2}' | xargs -r kill 2>/dev/null
sleep 2

# 启动训练
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="train_${TIMESTAMP}.log"

CUDA_VISIBLE_DEVICES=5 nohup /home/yuanhx/storage/anaconda3/envs/maab/bin/python -u src/main.py \
  --config=iql_reasoningbank_improved_v2 \
  --env-config=auction_reasoningbank_improved \
  > "$LOG_FILE" 2>&1 &

PID=$!
echo $PID > train.pid

echo ""
echo "✓ 训练已启动"
echo "  PID: $PID"
echo "  日志: $LOG_FILE"
echo ""
echo "配置确认:"
echo "  - 训练模式: 真实拍卖 (enable_real_auction=True)"
echo "  - 测试模式: 真实拍卖 (enable_real_auction=True)"
echo "  - GPU: CUDA:5"
echo "  - 总步数: 200,000"
echo "  - 测试间隔: 10,000步"
echo ""
echo "监控命令:"
echo "  ./MONITOR.sh"
