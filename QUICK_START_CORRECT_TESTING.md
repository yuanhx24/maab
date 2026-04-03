# 快速使用指南 - 正确测试MAAB模型

## 问题

之前的测试可能使用了预先计算好的trajectory数据，导致测试数据和训练数据的处理流程不一致。

## 解决方案

使用新的测试脚本 `test_with_trajectory_construction.py`，它遵循与训练相同的逻辑：

```
Traffic数据 → 不完整Trajectory(有state,无action/拍卖结果) 
  → Action → Bids → Auction → Rewards 
  → 完整Trajectory(有state+action+reward)
```

## 快速开始

### 1. 测试单个period

```bash
cd /home/yuanhx/storage/second/maab

conda activate maab

# 方法1: 自动搜索模型（推荐）
python test_with_trajectory_construction.py --period 59 --checkpoint 190656

# 方法2: 指定完整的checkpoint路径
python test_with_trajectory_construction.py \
    --period 59 \
    --checkpoint 190656 \
    --checkpoint-path "src/results/models/auction_reasoningbank__iql-reasoningbank-improved__mlp__bsr=1__bs=32__lr=0.0005__nag=3__nac=21__c0=1_ratios=[1, 1, 1]__vdist=trajectory__T=48__rneg=0__co=0__v=None__seed=275923824__2026-01-13_17-22-51"

# 方法3: 使用快速测试脚本
bash quick_test_trajectory.sh 59
```

### 2. 查看结果

测试完成后会生成：

```bash
# 方法1: 使用循环
for period in {50..59}; do
    echo "Testing period $period..."
    python test_with_trajectory_construction.py \
        --period $period \
        --checkpoint 190656
    echo ""
done

# 方法2: 使用快速测试脚本
for period in {50..59}; do
    bash quick_test_trajectory.sh $periodperiods

```bash
# 批量测试period 50-59
for period in {50..59}; do
    echo "Testing period $period..."
    python test_with_trajectory_construction.py \
        --period $period \
        --checkpoint 90336
    echo ""
done
```

## 输出示例

```
================================================================================
测试 Period-59 (Checkpoint 90336)
显式Trajectory构建模式（与训练逻辑一致）
================================================================================

✓ 模型: results/models/90336/agent.th
✓ Traffic: /home/yuanhx/storage/second/ReasoningBank/data/traffic/period-59.csv
✓ 分组: /home/yuanhx/storage/second/ReasoningBank/config/advertiser_groups_kk3.json

加载数据...
✓ Traffic数据: 1234567 条记录
✓ 广告主分组: 3 组

加载模型...
✓ 模型加载完成

开始逐timestep测试（共48步）...
--------------------------------------------------------------------------------
  Step 10: budget_used=[15.2%, 18.3%, 12.5%], P=123.45
  Step 20: budget_used=[28.9%, 35.1%, 24.7%], P=245.67
  Step 30: budget_used=[42.3%, 51.2%, 38.9%], P=356.78
  Step 40: budget_used=[55.8%, 67.4%, 52.1%], P=478.90
--------------------------------------------------------------------------------

✓ Trajectory数据已保存: results/period-59-trajectory-test.csv

================================================================================
测试结果
================================================================================

📊 总体指标:
  社会福利 (P): 12,345.67
  平台收益 (R): 8,901.23
  P/R 比率:     1.3869

💰 各组预算使用:
  Group      初始       剩余       已用     使用率
  ------------------------------------------------------------
  Group0   10,000.00   3,456.78   6,543.22     65.43%
  Group1   12,000.00   2,789.01   9,210.99     76.76%
  Group2   11,000.00   4,567.89   6,432.11     58.47%

🎯 各组绩效:
  Group       中标       转化      pValue        成本
  ------------------------------------------------------------
  Group0       1234        567     4,123.45     2,987.65
  Group1       1456        678     5,234.56     3,876.54
  Group2       1345        589     3,987.66     2,037.04

================================================================================
✅ 测试完成 - Trajectory已完整构建
================================================================================
```

## 与现有测试脚本的对比

### test_model.py（旧）
- ❌ 不显式构建trajectory
- ✅ 使用真实拍卖
- ⚠️ 部分遵循训练逻辑

### test_with_trajectory_construction.py（新）
- ✅ 显式构建trajectory（与训练100%一致）
- ✅ 使用真实拍卖
- ✅ 完全遵循训练逻辑
- ✅ 保存完整trajectory数据

## 参考文件

**训练逻辑参考**（ReasoningBank项目）：
1. `reasoningbank/multi_agent_bidding/training_orchestrator.py`
2. `reasoningbank/multi_agent_bidding/trajectory_converter.py`
3. `reasoningbank/multi_agent_bidding/trajectory_data_converter.py`

**拍卖环境参考**（MAAB项目）：
4. `maab/src/envs/auction_reasoningbank/auction_reasoningbank.py`

## 详细说明

查看 [CORRECT_TESTING_LOGIC.md](./CORRECT_TESTING_LOGIC.md) 了解完整的测试逻辑说明。

## 常见问题

### Q: 为什么要显式构建trajectory？

A: 确保测试和训练使用完全相同的数据处理流程，避免因数据不一致导致的错误结论。

### Q: 新脚本和旧脚本的结果一致吗？

A: 应该基本一致。如果差异较大，说明旧脚本可能存在数据处理不一致的问题。

### Q: 可以用这个脚本训练吗？

A: 不可以。这是测试脚本，用于评估训练好的模型。训练请使用 `main.py` 配合QMIX算法。

## 下一步

1. ✅ 运行新的测试脚本验证结果
2. ⬜ 对比新旧测试脚本的结果
3. ⬜ 批量测试period 50-59
4. ⬜ 生成聚合统计报告
