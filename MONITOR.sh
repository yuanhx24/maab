#!/bin/bash
# 监控训练进度

PID_FILE="train.pid"
LOG_FILE=$(ls -t train_*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "❌ 未找到训练日志"
    exit 1
fi

clear
echo "========================================"
echo "MAAB训练监控"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

# 进程状态
if [ -f "$PID_FILE" ] && ps -p $(cat "$PID_FILE") > /dev/null 2>&1; then
    PID=$(cat "$PID_FILE")
    RUNTIME=$(ps -p $PID -o etime= 2>/dev/null | xargs)
    echo "✓ 训练运行中 (PID: $PID, 运行: $RUNTIME)"
else
    echo "✗ 训练已结束"
fi

echo "日志: $LOG_FILE"
echo ""

# 最新进度
echo "========== 训练进度 =========="
tail -300 "$LOG_FILE" | grep "t_env:" | tail -3
echo ""

# Loss统计
echo "========== Loss =========="
tail -500 "$LOG_FILE" | grep "loss:" | tail -3
echo ""

# 测试结果
echo "========== 测试结果 (最近一次) =========="
tail -500 "$LOG_FILE" | grep -E "test_remain_budget_ratio|test_return_mean" | tail -6

echo ""
echo "实时监控: tail -f $LOG_FILE | grep -E 't_env:|loss:|budget'"
