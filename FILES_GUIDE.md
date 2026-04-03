# MAAB项目文件说明

## 核心测试脚本

### 1. test_and_save_results.py **[主要使用]**
- **用途**：统一测试脚本，支持任意期间数据测试并保存完整18列拍卖结果
- **运行示例**：
  - Period-59: `conda run -n maab python test_and_save_results.py --period 59 --checkpoint 90336`
  - Period-50: `conda run -n maab python test_and_save_results.py --period 50 --checkpoint 90336`
  - 自定义输出: `python test_and_save_results.py --period 59 --checkpoint 90336 --output custom.csv`
- **参数说明**：
  - `--period`: 测试的期间编号（必需）
  - `--checkpoint`: 检查点步数（默认90336）
  - `--output`: 输出CSV文件路径（默认results/period-X-complete.csv）
- **输出文件**（3个）：
  - `period-X-complete.csv`: 18列完整数据（与ReasoningBank格式一致，移除bid_base/lambda_base/lambda_lk）
  - `period-X-complete_stats.json`: JSON格式的详细统计数据（社会福利P、平台收益R、各广告主统计）
  - `period-X-complete_report.txt`: 易读的文本报告（包含各广告主的wins/exposures/conversions/cost/welfare/P_R）
- **数据特点**：
  - 包含完整拍卖结果: adSlot, cost, isExposed, conversionAction, leastWinningCost
  - 实时收集: 在拍卖执行过程中收集数据，而非事后计算
- **状态**：✅ 已验证（period-50和period-59均测试通过）

### 2. generate_stats_from_csv.py
- **用途**：从已有的完整CSV文件生成统计报告（适用于补充生成报告）
- **运行示例**：
  - `python generate_stats_from_csv.py results/period-59-complete.csv 90336`
  - `python generate_stats_from_csv.py results/period-50-complete.csv`
- **输出**：
  - JSON格式统计数据 (`*_stats.json`)
  - 文本格式分析报告 (`*_report.txt`)
- **用途场景**：
  - 已有CSV文件但缺少统计报告
  - 重新生成统计（例如修改了统计逻辑）
- **状态**：✅ 可用

### 3. test_reasoningbank_env.py
- **用途**：测试ReasoningBank环境的基本功能
- **运行**：`conda run -n maab python test_reasoningbank_env.py`
- **状态**：✅ 可用

## Unsold逻辑验证脚本

### 4. test_unsold_logic_maab.py
- **用途**：验证MAAB项目中的unsold逻辑是否正确实现
- **运行**：`conda run -n maab python test_unsold_logic_maab.py`
- **测试内容**：
  - 正常拍卖（出价高于保底价）
  - 次高出价 < reserve_price（触发unsold）
  - 边界情况（次高出价 = reserve_price）
  - 混合场景
- **状态**：✅ 所有测试通过

### 5. verify_unsold_consistency.py
- **用途**：验证MAAB与AuctionNet的unsold逻辑一致性
- **运行**：`python verify_unsold_consistency.py`
- **状态**：✅ 已确认完全一致

## 重要文档

### 项目使用说明
- **FINAL_USAGE.md**：最终使用说明
- **快速使用指南.md**：快速开始指南
- **使用说明-重要.md**：重要使用说明

### 训练相关
- **GPU_TRAINING_SUCCESS.md**：GPU训练成功记录
- **TRAINING_STATUS.md**：训练状态
- **TRAINING_TESTING_WORKFLOW.md**：训练测试工作流

### ReasoningBank相关
- **README_REASONINGBANK.md**：ReasoningBank项目说明
- **SUMMARY_REASONINGBANK.md**：ReasoningBank总结

### 测试结果
- **PERIOD59_FULL_TEST_RESULTS.md**：Period-59完整测试结果
- **REAL_AUCTION_IMPLEMENTATION.md**：真实拍卖实现说明

### Bug修复记录
- **MODIFICATION_EXPLANATION.md**：修改说明
- **SOCIAL_WELFARE_FIX.md**：社会福利计算修复
- **UNSOLD_LOGIC_VERIFICATION.md**：Unsold逻辑验证报告（2025-12-04修复）
- **unsold_logic_summary.txt**：Unsold逻辑总结

## 数据文件

### 生成的结果
- `results/period-59-auction-details.csv` - Period-59详细拍卖数据（1.4GB）

## 环境配置

### Conda环境
- 环境名：`maab`
- 激活：`conda activate maab`

### 依赖文件
- `environment.yml` - Conda环境配置（如果存在）
- `requirements.txt` - Python包依赖（如果存在）

## 关键发现和修复

### 2025-12-03：P和R计算Bug修复
发现并修复了两个关键bug：
1. **pvalue计算**：之前计算所有PV，现在只计算isExposed=1的PV
2. **cost计算**：之前未乘以isExposed，现在正确计算

修复后结果从异常的 P=103,533, R=3.47 变为合理的 P=1,217.47, R=784.20

### 2025-12-04：Unsold逻辑修复
发现MAAB项目中的unsold逻辑被错误禁用：
- **问题**：`_handle_unsold_slots()` 方法只有pass语句
- **修复**：重新实现unsold逻辑，与AuctionNet完全一致
- **验证**：所有测试通过

### 三项目Unsold逻辑统一
确认三个项目的unsold逻辑现在完全一致：
- ✅ AuctionNet（原始）
- ✅ MAAB（已修复）
- ✅ ReasoningBank（已添加）

触发条件：`cost == reserve_price (0.01)`  
效果：slot=0, cost=0, isExposed=0, conversionAction=0

## 常见问题

### Q: Period-59的P和R为什么这么小？
A: Period-59数据特点：
- 平均pValue = 0.0045
- 91.42%的pValue < 0.01 (reserve_price)
- 大量PV触发unsold逻辑（次高出价 < reserve_price）
- 因此实际交易量少，P和R都较小，这是正常的

### Q: 如何保存和查看详细的拍卖数据？
A: 使用统一测试脚本 `test_and_save_results.py`，例如：
```bash
# 测试period-59并保存18列完整数据（会自动生成3个文件）
conda run -n maab python test_and_save_results.py --period 59 --checkpoint 90336

# 输出文件:
# - results/period-59-complete.csv (18列原始数据)
# - results/period-59-complete_stats.json (JSON格式统计)
# - results/period-59-complete_report.txt (文本报告，包含各广告主详细统计)

# 测试period-50
conda run -n maab python test_and_save_results.py --period 50 --checkpoint 90336

# 如果只有CSV文件，想补充生成统计报告
python generate_stats_from_csv.py results/period-59-complete.csv 90336
```
输出文件包含18列：deliveryPeriodIndex, advertiserNumber, ..., bid, xi, adSlot, cost, isExposed, conversionAction, leastWinningCost

### Q: 统计报告包含什么信息？
A: 统计报告(`*_report.txt`)包含：
- 整体统计：总记录数、PV数、时间步数、中标次数、曝光次数、转化次数
- 平台指标：平台收益(R)、社会福利(P)、P/R比率
- 各广告主详细统计：每个广告主的wins/exposures/conversions/cost/welfare/P_R比率（48行）
- JSON文件(`*_stats.json`)包含相同信息的机器可读格式

### Q: 如果不指定checkpoint参数，默认值是什么？
A: 默认checkpoint是90336（训练完成的最终模型）

### Q: 如何验证unsold逻辑是否正确？
A: 运行 `test_unsold_logic_maab.py` 进行单元测试

## 更新日志

- 2025-12-04：
  - 统一测试代码为 `test_and_save_results.py`，支持命令行参数
  - 实现18列完整数据格式（与ReasoningBank一致，移除bid_base/lambda_base/lambda_lk）
  - 实时收集拍卖结果，包含adSlot/cost/isExposed/conversionAction/leastWinningCost
  - 修复unsold逻辑，清理无用文件
- 2025-12-03：修复P和R计算bug，添加ReasoningBank unsold逻辑
- 2025-11-30：完成90336步模型训练
