#!/usr/bin/env python3
"""
正确的测试流程 - 每个广告主单独计算，与 ReasoningBank 格式一致

测试逻辑：
1. 加载 traffic 数据（period-N.csv）
2. 逐 timestep 执行：
   - 按广告主更新 remainingBudget（基于累积花费）
   - 为每个广告主单独构建 16 维 state（与 trajectory_converter.py 一致）
   - 将组内广告主的 state 取均值作为 MAAB 模型输入
   - 模型输出 bid_factor（per group），计算每个广告主的出价
   - 执行拍卖，获取 per-pv 结果
   - 更新每个广告主的累积成本
3. 输出与 ReasoningBank 格式一致的两个文件：
   - period-{N}-trajectory-test.csv：per-advertiser per-timestep trajectory
   - period-{N}-complete.csv：traffic 原始数据 + 拍卖结果回写（per-pv per-advertiser）

用法:
  python test_with_trajectory_construction.py --period 59 --checkpoint 190656
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from pathlib import Path
from collections import defaultdict

MAAB_ROOT = Path(__file__).parent
sys.path.insert(0, str(MAAB_ROOT / "src"))
sys.path.insert(0, "/home/yuanhx/storage/second/ReasoningBank")

from modules.agents.mlp_agent import MLPAgent


def _find_latest_checkpoint_dir(base_dir: Path) -> Path | None:
    """Return the numerically largest checkpoint directory that contains agent.th."""
    if not base_dir.exists() or not base_dir.is_dir():
        return None

    candidates = []
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        if not child.name.isdigit():
            continue
        if not (child / "agent.th").exists():
            continue
        candidates.append((int(child.name), child))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


# ---------------------------------------------------------------------------
# 与 ReasoningBank/trajectory_converter.py 逻辑一致的 per-advertiser 状态构建
# ---------------------------------------------------------------------------

class TrajectoryConverter:
    """
    Per-advertiser 轨迹转换器
    与 ReasoningBank/reasoningbank/multi_agent_bidding/trajectory_converter.py 逻辑完全一致
    """

    def __init__(self, num_timesteps: int = 48):
        self.num_timesteps = num_timesteps
        self.history = defaultdict(lambda: {
            'timestep_volumes': [],
            'avg_bid': [],
            'avg_leastWinningCost': [],
            'avg_pValue': [],
            'avg_conversionAction': [],
            'avg_xi': [],
        })

    def reset_for_period(self, period_idx: int):
        keys = [k for k in self.history if k[0] == period_idx]
        for k in keys:
            del self.history[k]

    def convert_to_state_per_advertiser(
        self,
        timestep_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int,
        cumulative_costs: dict,
    ) -> pd.DataFrame:
        """
        为每个广告主构建 16 维 state（与 trajectory_converter.py 完全一致）。

        Args:
            timestep_df:      当前 timestep 的 traffic 数据（含更新后的 remainingBudget）
            period_idx:       period 索引
            timestep_idx:     timestep 索引
            cumulative_costs: {adv_num: {'cost': float, 'conversion': float, 'value': float}}

        Returns:
            DataFrame，每行是一个广告主的 trajectory 记录（state 已填充，reward 待填）
        """
        records = []
        for adv_num in timestep_df['advertiserNumber'].unique():
            adv_data = timestep_df[timestep_df['advertiserNumber'] == adv_num]
            if len(adv_data) == 0:
                continue

            budget   = float(adv_data['budget'].iloc[0])
            cpa      = float(adv_data['CPAConstraint'].iloc[0])
            adv_cat  = int(adv_data['advertiserCategoryIndex'].iloc[0])
            remaining = float(adv_data['remainingBudget'].iloc[0])
            is_end   = float(adv_data['isEnd'].iloc[0]) if 'isEnd' in adv_data.columns else 0.0

            pValue_agg = float(adv_data['pValue'].mean())
            volume     = len(adv_data)

            hist_key = (period_idx, int(adv_num))
            hist     = self.history[hist_key]

            historical_volume = sum(hist['timestep_volumes'])
            last_3_volumes  = sum(hist['timestep_volumes'][-3:]) if hist['timestep_volumes'] else 0

            timeleft = (self.num_timesteps - timestep_idx) / self.num_timesteps
            raw_bgtleft = remaining / budget if budget > 0 else 0.0
            # Keep state[1] strictly normalized to [0, 1], matching ReasoningBank expectation.
            bgtleft = raw_bgtleft

            state = (
                timeleft,                                                                       # 0
                bgtleft,                                                                        # 1
                np.mean(hist['avg_bid'])              if hist['avg_bid']              else 0.0, # 2
                np.mean(hist['avg_bid'][-3:])         if hist['avg_bid']              else 0.0, # 3
                np.mean(hist['avg_leastWinningCost']) if hist['avg_leastWinningCost'] else 0.0, # 4
                np.mean(hist['avg_pValue'])            if hist['avg_pValue']           else 0.0, # 5
                np.mean(hist['avg_conversionAction'])  if hist['avg_conversionAction'] else 0.0, # 6
                np.mean(hist['avg_xi'])                if hist['avg_xi']               else 0.0, # 7
                np.mean(hist['avg_leastWinningCost'][-3:]) if hist['avg_leastWinningCost'] else 0.0, # 8
                np.mean(hist['avg_pValue'][-3:])      if hist['avg_pValue']            else 0.0, # 9
                np.mean(hist['avg_conversionAction'][-3:]) if hist['avg_conversionAction'] else 0.0, # 10
                np.mean(hist['avg_xi'][-3:])           if hist['avg_xi']               else 0.0, # 11
                pValue_agg,                                                                     # 12
                volume,                                                                         # 13
                last_3_volumes,                                                                 # 14
                historical_volume,                                                              # 15
            )

            done = 1 if (timestep_idx == self.num_timesteps - 1 or is_end == 1.0) else 0

            # realAllCost / realAllConversion：截至上一 timestep 的累积值
            cum = cumulative_costs.get(int(adv_num), {'cost': 0.0, 'conversion': 0.0, 'value': 0.0})

            records.append({
                'deliveryPeriodIndex':     period_idx,
                'advertiserNumber':        int(adv_num),
                'advertiserCategoryIndex': adv_cat,
                'budget':                  budget,
                'CPAConstraint':           cpa,
                'timeStepIndex':           timestep_idx,
                'state':                   state,
                'done':                    done,
                'action':                  None,   # 待填
                'reward':                  None,   # 待填
                'reward_continuous':       None,   # 待填
                'realAllCost':             cum['cost'],
                'realAllConversion':       cum['conversion'],
            })

        return pd.DataFrame(records)

    def fill_rewards(
        self,
        traj_df: pd.DataFrame,
        timestep_traffic: pd.DataFrame,
        period_idx: int,
        timestep_idx: int,
    ) -> pd.DataFrame:
        """从拍卖结果（已写回 traffic）填充 reward。兼容旧接口。"""
        current = timestep_traffic[
            (timestep_traffic['deliveryPeriodIndex'] == period_idx) &
            (timestep_traffic['timeStepIndex'] == timestep_idx)
        ]
        return self.fill_rewards_from_slice(traj_df, current, period_idx, timestep_idx)

    def fill_rewards_from_slice(
        self,
        traj_df: pd.DataFrame,
        current: pd.DataFrame,
        period_idx: int,
        timestep_idx: int,
    ) -> pd.DataFrame:
        """
        直接接收当前 timestep 的子 DataFrame，填充 reward，更新历史。
        避免全表扫描。
        """
        traj_df = traj_df.copy()

        exposed = current[current['isExposed'] == 1.0]
        if len(exposed) > 0:
            reward_stats = exposed.groupby('advertiserNumber').agg(
                reward=('conversionAction', 'sum'),
                reward_continuous=('pValue', 'sum'),
            )
        else:
            reward_stats = pd.DataFrame(columns=['reward', 'reward_continuous'])

        # 历史统计（全部聚合）
        adv_stats   = pd.DataFrame()
        adv_volumes = pd.Series(dtype=int)
        if len(current) > 0:
            adv_stats = current.groupby('advertiserNumber').agg(
                bid=('bid', 'mean'),
                leastWinningCost=('leastWinningCost', 'mean'),
                pValue=('pValue', 'mean'),
                conversionAction=('conversionAction', 'mean'),
                xi=('xi', 'mean'),
            )
            adv_volumes = current.groupby('advertiserNumber').size()

        mask_ts = traj_df['timeStepIndex'] == timestep_idx
        for adv_num in traj_df.loc[mask_ts, 'advertiserNumber'].unique():
            mask = mask_ts & (traj_df['advertiserNumber'] == adv_num)
            if adv_num in reward_stats.index:
                traj_df.loc[mask, 'reward']            = reward_stats.loc[adv_num, 'reward']
                traj_df.loc[mask, 'reward_continuous'] = reward_stats.loc[adv_num, 'reward_continuous']
            else:
                traj_df.loc[mask, 'reward']            = 0.0
                traj_df.loc[mask, 'reward_continuous'] = 0.0

            hist_key = (period_idx, int(adv_num))
            hist = self.history[hist_key]
            hist['timestep_volumes'].append(int(adv_volumes.get(adv_num, 0)))
            if adv_num in adv_stats.index:
                hist['avg_bid'].append(float(adv_stats.loc[adv_num, 'bid']))
                hist['avg_leastWinningCost'].append(float(adv_stats.loc[adv_num, 'leastWinningCost']))
                hist['avg_pValue'].append(float(adv_stats.loc[adv_num, 'pValue']))
                hist['avg_conversionAction'].append(float(adv_stats.loc[adv_num, 'conversionAction']))
                hist['avg_xi'].append(float(adv_stats.loc[adv_num, 'xi']))
            else:
                for key in ['avg_bid', 'avg_leastWinningCost', 'avg_pValue', 'avg_conversionAction', 'avg_xi']:
                    hist[key].append(0.0)

        return traj_df


# ---------------------------------------------------------------------------
# 拍卖引擎（向量化实现，避免 iterrows）
# ---------------------------------------------------------------------------

class AuctionEngine:
    """调用 SimpleBiddingEnv 或后备简化拍卖（全向量化，支持 50 万行/step）"""

    def __init__(self, n_slots: int = 3, reserve_price: float = 0.01):
        self.n_slots       = n_slots
        self.reserve_price = reserve_price
        try:
            AUCTIONNET_PATH = "/home/yuanhx/storage/second/AuctionNet"
            if AUCTIONNET_PATH not in sys.path:
                sys.path.insert(0, AUCTIONNET_PATH)
            from envs.auction_reasoningbank.bidding_env_simple import SimpleBiddingEnv
            self.bidding_env  = SimpleBiddingEnv(
                reserve_pv_price=reserve_price,
                min_remaining_budget=0.1,
                n_slots=n_slots
            )
            self.use_real_env = True
            print("✓ 使用SimpleBiddingEnv执行拍卖")
        except Exception as e:
            print(f"⚠️  SimpleBiddingEnv导入失败: {e}")
            print("⚠️  将使用简化拍卖逻辑")
            self.bidding_env = None
            self.use_real_env = False

    def run_auction(
        self,
        traffic_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int,
        bids_dict: dict,
        remaining_budget_map: dict = None,  # {adv_num: remaining_budget}
        n_advertisers: int = 48,
        ts_mask=None,           # 可选：预先计算的 boolean mask
    ) -> pd.DataFrame:
        """
        执行拍卖，将结果写回 traffic_df 并返回。
        若传入 remaining_budget_map，则启用 AuctionNet/ReasoningBank 风格的
        超支重试循环：拍完后若有广告主超出剩余预算，随机丢弃部分胜出 PV，
        重拍直到无超支。
        """
        if ts_mask is None:
            ts_mask = (
                (traffic_df['deliveryPeriodIndex'] == period_idx) &
                (traffic_df['timeStepIndex'] == timestep_idx)
            )

        if not ts_mask.any():
            return traffic_df

        current_idx = traffic_df.index[ts_mask]

        # 向量化写入 bid / xi（bid = lambda_lk * per_PV_pValue）
        adv_arr    = traffic_df.loc[current_idx, 'advertiserNumber'].astype(int).values
        pv_float   = traffic_df.loc[current_idx, 'pValue'].astype(float).values
        lambda_arr = np.array([bids_dict.get(a, 0.0) for a in adv_arr], dtype=np.float64)
        bid_vals   = lambda_arr * pv_float
        traffic_df.loc[current_idx, 'bid'] = bid_vals
        traffic_df.loc[current_idx, 'xi']  = bid_vals

        if remaining_budget_map is not None:
            # 优先使用与 ReasoningBank/AuctionNet 一致的超支重试循环
            traffic_df = self._run_with_overcost_loop(
                traffic_df, current_idx, remaining_budget_map
            )
        elif self.use_real_env:
            traffic_df = self._run_with_env_vectorized(
                traffic_df, current_idx, bids_dict, n_advertisers
            )
        else:
            traffic_df = self._run_simple_vectorized(traffic_df, current_idx)

        return traffic_df

    def _run_with_overcost_loop(
        self,
        traffic_df: pd.DataFrame,
        current_idx,
        remaining_budget_map: dict,
    ) -> pd.DataFrame:
        """
        GSP 拍卖 + 超支重试循环（与 ReasoningBank training_orchestrator 保持一致）。
        - 先运行 GSP 拍卖
        - 若任意广告主 total_cost > remaining_budget，随机丢弃超支比例的胜出 PV（bid→0），重拍
        - 直到无广告主超支为止
        """
        import math
        rng = np.random.default_rng(seed=1)
        reserve = self.reserve_price
        n_slots = self.n_slots

        # 在工作副本上操作（不改原 traffic_df 的 bid 列，仅修改工作副本的 bid）
        cols_needed = ['advertiserNumber', 'pvIndex', 'bid', 'pValue']
        if 'pValueSigma' in traffic_df.columns:
            cols_needed.append('pValueSigma')
        work = traffic_df.loc[current_idx, cols_needed].copy()

        while True:
            # ── GSP 拍卖（向量化） ──
            work = work.sort_values(['pvIndex', 'bid'], ascending=[True, False])
            work['_rank'] = work.groupby('pvIndex', sort=False).cumcount()
            work['_next_bid'] = work.groupby('pvIndex', sort=False)['bid'].shift(-1).fillna(reserve)

            nth_bids = work.groupby('pvIndex', sort=False)['bid'].nth(n_slots - 1).fillna(reserve)
            work['leastWinningCost'] = work['pvIndex'].map(nth_bids).fillna(reserve)

            won = (work['_rank'] < n_slots) & (work['bid'] >= reserve)
            work['adSlot'] = np.where(won, work['_rank'], -1)
            cost_vals = np.where(won, np.maximum(work['_next_bid'].values, reserve), 0.0)

            # 处理 unsold slots（cost == reserve_price）→ 不算胜出
            is_unsold = (cost_vals == reserve) & won.values
            work['adSlot'] = np.where(is_unsold, -1, work['adSlot'])
            cost_vals = np.where(is_unsold, 0.0, cost_vals)
            won = won & ~is_unsold

            work['cost']     = cost_vals
            work['isExposed'] = np.where(won, 1.0, 0.0)
            work['conversionAction'] = np.where(
                won,
                (np.random.random(len(work)) < work['pValue'].values).astype(float),
                0.0,
            )

            # ── 超支检查 ──
            adv_costs = (
                work[work['isExposed'] == 1.0]
                .groupby('advertiserNumber')['cost'].sum()
            )
            overcost = {}
            for adv_num, remaining in remaining_budget_map.items():
                total = float(adv_costs.get(adv_num, 0.0))
                ratio = max(0.0, (total - remaining) / (total + 1e-4))
                if ratio > 0:
                    overcost[int(adv_num)] = ratio

            if not overcost:
                break

            # ── 随机丢弃超支广告主的部分胜出 PV（bid→0），重拍 ──
            for adv_num, ratio in overcost.items():
                winning_pvs = work[
                    (work['advertiserNumber'] == adv_num) & (work['isExposed'] == 1.0)
                ]['pvIndex'].values
                num_to_drop = math.ceil(len(winning_pvs) * ratio)
                if num_to_drop > 0:
                    dropped = set(rng.choice(
                        winning_pvs, min(num_to_drop, len(winning_pvs)), replace=False
                    ))
                    drop_mask = (
                        (work['advertiserNumber'] == adv_num) &
                        (work['pvIndex'].isin(dropped))
                    )
                    work.loc[drop_mask, 'bid'] = 0.0

        # ── 写回 traffic_df（按 original index 对齐，不能用 .values，因为 work 已排序）──
        for col in ['adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']:
            traffic_df.loc[current_idx, col] = work.loc[current_idx, col]

        return traffic_df

    def _run_with_env_vectorized(
        self,
        traffic_df: pd.DataFrame,
        current_idx,
        bids_dict: dict,
        n_advertisers: int,
    ) -> pd.DataFrame:
        """向量化版 SimpleBiddingEnv 拍卖"""
        rows    = traffic_df.loc[current_idx]
        pv_col  = rows['pvIndex'].astype(int).values
        ai_col  = rows['advertiserNumber'].astype(int).values
        pv_vals = rows['pValue'].astype(float).values
        sigma_vals = rows['pValueSigma'].astype(float).values if 'pValueSigma' in rows.columns else np.zeros(len(rows))

        unique_pvs = np.unique(pv_col)
        n_pvs      = len(unique_pvs)
        pv_remap   = np.searchsorted(unique_pvs, pv_col)  # 向量化 pv→idx 映射

        bids      = np.zeros((n_pvs, n_advertisers), dtype=np.float64)
        pv_values = np.zeros((n_pvs, n_advertisers), dtype=np.float64)
        pv_sigmas = np.zeros((n_pvs, n_advertisers), dtype=np.float64)

        bids[pv_remap, ai_col]      = traffic_df.loc[current_idx, 'bid'].values  # 已按 PV 级别计算
        pv_values[pv_remap, ai_col] = pv_vals
        pv_sigmas[pv_remap, ai_col] = sigma_vals

        xi, slot, cost, isExposed, conversionAction, leastWinningCost, _ = \
            self.bidding_env.simulate_ad_bidding(pv_values, pv_sigmas, bids)

        # 向量化回填结果
        traffic_df.loc[current_idx, 'isExposed']        = isExposed[ai_col, pv_remap].astype(float)
        traffic_df.loc[current_idx, 'cost']             = (cost[ai_col, pv_remap] * isExposed[ai_col, pv_remap]).astype(float)
        traffic_df.loc[current_idx, 'conversionAction'] = conversionAction[ai_col, pv_remap].astype(float)
        traffic_df.loc[current_idx, 'leastWinningCost'] = leastWinningCost[pv_remap].astype(float)
        if isinstance(slot, np.ndarray) and slot.ndim == 2:
            traffic_df.loc[current_idx, 'adSlot'] = slot[ai_col, pv_remap].astype(int)

        return traffic_df

    def _run_simple_vectorized(self, traffic_df: pd.DataFrame, current_idx) -> pd.DataFrame:
        """向量化 GSP 简化拍卖"""
        rows = traffic_df.loc[current_idx].copy()
        rows['adSlot']          = -1
        rows['cost']            = 0.0
        rows['isExposed']       = 0.0
        rows['conversionAction'] = 0.0
        rows['leastWinningCost'] = 0.0

        reserve = self.reserve_price
        n_slots = self.n_slots

        def _auction_one_pv(pv_df: pd.DataFrame) -> pd.DataFrame:
            pv_df = pv_df.sort_values('bid', ascending=False)
            bids  = pv_df['bid'].values
            n     = len(bids)
            lwc   = bids[n_slots - 1] if n >= n_slots else reserve
            lwc   = max(lwc, reserve)
            pv_df['leastWinningCost'] = lwc
            for rank in range(min(n_slots, n)):
                if bids[rank] >= reserve:
                    next_bid = bids[rank + 1] if rank + 1 < n else reserve
                    c = max(next_bid, reserve)
                    pv_df.iloc[rank, pv_df.columns.get_loc('adSlot')]          = rank
                    pv_df.iloc[rank, pv_df.columns.get_loc('cost')]             = c
                    pv_df.iloc[rank, pv_df.columns.get_loc('isExposed')]        = 1.0
                    pv_df.iloc[rank, pv_df.columns.get_loc('conversionAction')] = float(
                        np.random.random() < pv_df.iloc[rank]['pValue']
                    )
            return pv_df

        result = rows.groupby('pvIndex', sort=False).apply(_auction_one_pv)
        result = result.reset_index(drop=True) if hasattr(result, 'reset_index') else result
        # 用 original index 回填
        result.index = current_idx
        for col in ['adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']:
            traffic_df.loc[current_idx, col] = result[col].values

        return traffic_df


# ---------------------------------------------------------------------------
# 主测试函数
# ---------------------------------------------------------------------------

def load_advertiser_groups(groups_file: str) -> dict:
    with open(groups_file, 'r') as f:
        return json.load(f)


def test_with_trajectory_construction(
    period_idx: int,
    checkpoint_step: int,
    model_dir: str = None,
    checkpoint_path: str = None,
):
    """
    完整测试流程。

    Per-advertiser 模式，与 ReasoningBank 保持相同口径：
    - 每个广告主单独跟踪预算（cumulative_costs）
    - 每个广告主单独构建 16 维 state（bgtleft = remainingBudget/budget）
    - 组内广告主 state 取均值作为 MAAB 模型输入
    - 出价 = bid_factor * mean_pValue[adv] * action_mapping（per-advertiser）
    - 输出 trajectory CSV：per-advertiser per-timestep（48 adv × 48 ts = 2304 行）
    - 输出 complete CSV：traffic 原始 + 拍卖结果（per-pv per-advertiser）
    """
    print("=" * 80)
    print(f"测试 Period-{period_idx} (Checkpoint {checkpoint_step})")
    print("Per-Advertiser 模式（与 ReasoningBank 格式一致）")
    print("=" * 80)

    # ---- 路径解析 ----
    resolved_checkpoint = checkpoint_step
    if checkpoint_path is not None:
        base_path = Path(checkpoint_path)
        model_path = base_path / str(checkpoint_step) / "agent.th"
        if not model_path.exists():
            latest_dir = _find_latest_checkpoint_dir(base_path)
            if latest_dir is not None:
                resolved_checkpoint = int(latest_dir.name)
                model_path = latest_dir / "agent.th"
                print(
                    f"⚠️  指定 checkpoint {checkpoint_step} 不存在，"
                    f"自动回退到最新 checkpoint: {resolved_checkpoint}"
                )
    else:
        model_dir_path = Path(model_dir or "src/results/models")
        found = []
        if model_dir_path.exists():
            for exp_dir in model_dir_path.iterdir():
                if exp_dir.is_dir():
                    p = exp_dir / str(checkpoint_step) / "agent.th"
                    if p.exists():
                        found.append(p)
        if found:
            model_path = found[0]
            print(f"🔍 自动找到模型: {model_path.parent.parent.name}")
        else:
            # 若找不到指定 checkpoint，则在所有实验目录中自动选择最新 checkpoint。
            latest_global = None
            if model_dir_path.exists():
                for exp_dir in model_dir_path.iterdir():
                    if not exp_dir.is_dir():
                        continue
                    latest_dir = _find_latest_checkpoint_dir(exp_dir)
                    if latest_dir is None:
                        continue
                    step = int(latest_dir.name)
                    if latest_global is None or step > latest_global[0]:
                        latest_global = (step, latest_dir)

            if latest_global is not None:
                resolved_checkpoint = latest_global[0]
                model_path = latest_global[1] / "agent.th"
                print(
                    f"⚠️  指定 checkpoint {checkpoint_step} 未找到，"
                    f"自动回退到最新 checkpoint: {resolved_checkpoint}"
                )
            else:
                model_path = Path(model_dir or "src/results/models") / str(checkpoint_step) / "agent.th"

    traffic_file = f"/home/yuanhx/storage/second/ReasoningBank/data/traffic/period-{period_idx}.csv"
    groups_file  = "/home/yuanhx/storage/second/ReasoningBank/config/advertiser_groups_kk3.json"

    if not model_path.exists():
        print(f"❌ 模型不存在: {model_path}")
        return None
    if not os.path.exists(traffic_file):
        print(f"❌ Traffic数据不存在: {traffic_file}")
        return None
    
    print(f"\n✓ 模型: {model_path}")
    print(f"✓ 实际使用 checkpoint: {resolved_checkpoint}")
    print(f"✓ Traffic: {traffic_file}")

    # ---- 加载数据 ----
    print("\n加载数据...")
    traffic_df = pd.read_csv(traffic_file)
    advertiser_groups = load_advertiser_groups(groups_file)

    adv_to_group = {}
    for gname, advs in advertiser_groups.items():
        gid = int(gname.split('_')[1])
        for a in advs:
            adv_to_group[int(a)] = gid

    print(f"✓ Traffic: {len(traffic_df):,} 条记录")
    print(f"✓ 广告主分组: {len(advertiser_groups)} 组")

    for col in ['bid', 'xi', 'bid_base', 'lambda_base', 'lambda_lk',
                'adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']:
        if col not in traffic_df.columns:
            traffic_df[col] = 0.0 if col != 'adSlot' else -1

    # ---- 加载模型 ----
    print("\n加载模型...")
    
    class Args:
        rnn_hidden_dim = 64

    agent = MLPAgent(input_shape=40, output_shape=21, args=Args())
    ckpt  = torch.load(model_path, map_location='cpu', weights_only=False)
    agent.load_state_dict(ckpt)
    agent.eval()
    print("✓ 模型加载完成 (input_shape=40: 16obs+21action+3id)")

    # ---- 初始化 ----
    converter    = TrajectoryConverter(num_timesteps=48)
    auction_eng  = AuctionEngine(n_slots=3, reserve_price=0.01)
    auc_action   = np.linspace(0, 1.0, 21)
    action_mapping = 10

    ts0 = traffic_df[
        (traffic_df['deliveryPeriodIndex'] == period_idx) &
        (traffic_df['timeStepIndex'] == 0)
    ]
    adv_initial_budget = {}
    for adv_num in ts0['advertiserNumber'].unique():
        row = ts0[ts0['advertiserNumber'] == adv_num].iloc[0]
        adv_initial_budget[int(adv_num)] = float(row['budget'])

    # per-advertiser 累积花费/转化/价值
    cumulative_costs: dict = {}   # {adv_num: {'cost': float, 'conversion': float, 'value': float}}

    last_actions   = [0, 0, 0]   # per-group 上一步 action index
    all_traj_parts: list = []

    print(f"\n💰 广告主预算（共 {len(adv_initial_budget)} 个广告主）:")
    for gname, advs in advertiser_groups.items():
        total = sum(adv_initial_budget.get(a, 0) for a in advs)
        print(f"  {gname}: {len(advs)} 广告主, 总预算={total:,.2f}")

    # ── 预建索引：为每个 timestep 建立 traffic_df 的 boolean mask ──
    # 避免每步都扫描全表
    print("\n建立 timestep 索引...")
    period_mask = traffic_df['deliveryPeriodIndex'] == period_idx
    ts_masks = {}
    for ts_idx, grp in traffic_df[period_mask].groupby('timeStepIndex', sort=False):
        ts_masks[int(ts_idx)] = grp.index  # 存 Index 对象

    # 预建广告主→group 的向量化映射（用于 bid 计算）
    adv_nums_all = sorted(adv_initial_budget.keys())

    print("\n开始逐 timestep 测试（共 48 步）...")
    print("-" * 80)
    
    for timestep_idx in range(48):
        if timestep_idx not in ts_masks:
            print(f"⚠️  Step {timestep_idx}: 无数据，跳过")
            continue

        ts_idx_obj = ts_masks[timestep_idx]
        timestep_df = traffic_df.loc[ts_idx_obj].copy()

        # ── 步骤 1：动态更新 remainingBudget（per-advertiser，向量化） ──
        adv_col   = timestep_df['advertiserNumber'].astype(int).values
        remain_arr = np.array([
            max(0.0, adv_initial_budget.get(a, 0.0) - cumulative_costs.get(a, {}).get('cost', 0.0))
            for a in adv_col
        ])
        timestep_df['remainingBudget'] = remain_arr
        # 同步写回 traffic_df，使 complete.csv 记录每个 timestep 的动态剩余预算
        traffic_df.loc[ts_idx_obj, 'remainingBudget'] = remain_arr

        # ── 步骤 2：per-advertiser state 构建 ──
        traj_df = converter.convert_to_state_per_advertiser(
            timestep_df, period_idx, timestep_idx, cumulative_costs
        )

        # ── 步骤 3：组内均值 state → MAAB 模型 → 每组 action ──
        actions = []
        for group_id in range(3):
            group_name = f"group_{group_id}"
            advs = advertiser_groups[group_name]
            group_traj = traj_df[traj_df['advertiserNumber'].isin(advs)]

            if len(group_traj) == 0:
                actions.append(0)
                continue

            states = list(group_traj['state'])
            mean_state = np.mean(states, axis=0).astype(np.float32)

            last_action_onehot = np.zeros(21, dtype=np.float32)
            last_action_onehot[last_actions[group_id]] = 1.0
            group_id_onehot = np.zeros(3, dtype=np.float32)
            group_id_onehot[group_id] = 1.0
            agent_input = np.concatenate([mean_state, last_action_onehot, group_id_onehot])

            if timestep_idx == 0 and group_id == 0:
                print(f"  🔍 模型输入维度: obs={len(mean_state)}, total={len(agent_input)} (预期 40)")

            hidden = agent.init_hidden()
            q_values, _ = agent(torch.FloatTensor(agent_input).unsqueeze(0), hidden)
            action = int(q_values.argmax(dim=-1).item())
            actions.append(action)

        # 写 action（lambda_lk = bid_factor * action_mapping）到 trajectory
        traj_df['action'] = traj_df['advertiserNumber'].map(
            lambda a: auc_action[actions[adv_to_group.get(int(a), 0)]] * action_mapping
        )
        last_actions = actions

        # ── 步骤 4：per-advertiser lambda 计算，bid = lambda_lk * per_PV_pValue ──
        # lambda_lk = auc_action[group_action] * action_mapping
        # bid 在 run_auction 中按 PV 级别计算：bid[pv] = lambda_lk * pValue[pv]
        bids_dict = {}
        for adv_num in timestep_df['advertiserNumber'].unique():
            ai       = int(adv_num)
            gid      = adv_to_group.get(ai, 0)
            cum_cost = cumulative_costs.get(ai, {'cost': 0.0})['cost']
            init_bgt = adv_initial_budget.get(ai, 0.0)
            remaining = max(0.0, init_bgt - cum_cost)

            if remaining < 0.1:
                lambda_lk = 0.0
            else:
                lambda_lk = auc_action[actions[gid]] * action_mapping  # 例如 0.25*10=2.5

            bids_dict[ai] = lambda_lk  # run_auction 用此 lambda 按 PV 计算出价

            # 写 lambda 列到 traffic_df（供 complete.csv 使用）
            adv_rows = timestep_df.index[timestep_df['advertiserNumber'].astype(int) == ai]
            traffic_df.loc[adv_rows, 'lambda_lk']   = lambda_lk
            traffic_df.loc[adv_rows, 'lambda_base'] = lambda_lk
            traffic_df.loc[adv_rows, 'bid_base']    = lambda_lk * traffic_df.loc[adv_rows, 'pValue']

        # ── 步骤 5：执行拍卖，结果写回 traffic_df（向量化 + 超支重试循环） ──
        ts_bool_mask = period_mask & (traffic_df['timeStepIndex'] == timestep_idx)
        # 构建本 timestep 各广告主剩余预算 map（用于超支重试循环）
        rb_map = {
            ai: max(0.0, adv_initial_budget.get(ai, 0.0) - cumulative_costs.get(ai, {'cost': 0.0})['cost'])
            for ai in bids_dict
        }
        traffic_df = auction_eng.run_auction(
            traffic_df, period_idx, timestep_idx, bids_dict,
            remaining_budget_map=rb_map,
            ts_mask=ts_bool_mask,
        )

        # ── 步骤 6：更新 cumulative_costs per-advertiser（向量化） ──
        updated_rows = traffic_df.loc[ts_idx_obj]
        exposed_mask_local = updated_rows['isExposed'].astype(float) == 1.0
        exposed_rows = updated_rows[exposed_mask_local]

        if len(exposed_rows) > 0:
            cost_by_adv = exposed_rows.groupby('advertiserNumber').agg(
                cost=('cost', 'sum'),
                conv=('conversionAction', 'sum'),
                pval=('pValue', 'sum'),
            )
            for adv_num, row in cost_by_adv.iterrows():
                ai = int(adv_num)
                if ai not in cumulative_costs:
                    cumulative_costs[ai] = {'cost': 0.0, 'conversion': 0.0, 'value': 0.0}
                cumulative_costs[ai]['cost']       += float(row['cost'])
                cumulative_costs[ai]['conversion'] += float(row['conv'])
                cumulative_costs[ai]['value']      += float(row['pval'])

        # 更新 trajectory realAllCost/realAllConversion/realAllValue（截至本步结束后的累积值）
        for adv_num in traj_df['advertiserNumber'].unique():
            ai  = int(adv_num)
            cum = cumulative_costs.get(ai, {'cost': 0.0, 'conversion': 0.0, 'value': 0.0})
            m   = traj_df['advertiserNumber'] == adv_num
            traj_df.loc[m, 'realAllCost']      = cum['cost']
            traj_df.loc[m, 'realAllConversion'] = cum['conversion']
            traj_df.loc[m, 'realAllValue']     = cum['value']

        # ── 步骤 7：填充 reward（直接传 timestep_df 子集，避免全表扫描） ──
        traj_df = converter.fill_rewards_from_slice(
            traj_df, traffic_df.loc[ts_idx_obj], period_idx, timestep_idx
        )

        all_traj_parts.append(traj_df)

        if (timestep_idx + 1) % 10 == 0:
            total_cost   = sum(v['cost'] for v in cumulative_costs.values())
            total_budget = sum(adv_initial_budget.values())
            used_pct     = total_cost / total_budget * 100 if total_budget > 0 else 0
            total_P      = float(traj_df['reward_continuous'].fillna(0).sum())
            print(f"  Step {timestep_idx + 1:2d}: 总预算使用 {used_pct:.1f}% "
                  f"({total_cost:,.0f}/{total_budget:,.0f}), P_step={total_P:.2f}")

    print("-" * 80)

    # ---- 合并 trajectory ----
    if not all_traj_parts:
        print("❌ 无 trajectory 数据")
        return None

    full_traj = pd.concat(all_traj_parts, ignore_index=True)

    # ---- 汇总统计 ----
    total_P = float(full_traj['reward_continuous'].fillna(0).sum())
    exposed = traffic_df[
        (traffic_df['deliveryPeriodIndex'] == period_idx) &
        (traffic_df['isExposed'] == 1.0)
    ]
    total_R = float((exposed['cost']).sum()) if len(exposed) > 0 else sum(v['cost'] for v in cumulative_costs.values())

    print("\n" + "=" * 80)
    print("测试结果")
    print("=" * 80)
    print(f"\n📊 总体指标:")
    print(f"  社会福利  (P): {total_P:,.4f}")
    print(f"  平台收益  (R): {total_R:,.4f}")
    print(f"  P/R 比率:      {total_P / total_R if total_R > 0 else 0:.4f}")

    print(f"\n💰 各组预算使用（per-advertiser 汇总）:")
    print(f"  {'Group':<10} {'广告主数':>8} {'初始预算':>14} {'已用预算':>14} {'使用率':>10}")
    print("  " + "-" * 60)
    for gname, advs in advertiser_groups.items():
        init  = sum(adv_initial_budget.get(a, 0) for a in advs)
        used  = sum(cumulative_costs.get(a, {}).get('cost', 0) for a in advs)
        pct   = used / init * 100 if init > 0 else 0
        print(f"  {gname:<10} {len(advs):>8} {init:>14,.2f} {used:>14,.2f} {pct:>9.2f}%")

    # ---- 保存输出 ----
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    # Trajectory CSV（per-advertiser per-timestep，与 ReasoningBank 格式一致）
    traj_file = output_dir / f"period-{period_idx}-trajectory-test.csv"
    full_traj.to_csv(traj_file, index=False)
    n_adv = full_traj['advertiserNumber'].nunique()
    n_ts  = full_traj['timeStepIndex'].nunique()
    print(f"\n✓ Trajectory 已保存: {traj_file}")
    print(f"  行数: {len(full_traj)} = {n_adv} 广告主 × {n_ts} timesteps")

    # Complete CSV（traffic + 拍卖结果，与 ReasoningBank period-{N}-complete.csv 格式一致）
    # remainingBudget 已在循环内每步写回 traffic_df（反映每步开始时的动态剩余预算）
    period_traffic = traffic_df[traffic_df['deliveryPeriodIndex'] == period_idx].copy()

    # 对齐 ReasoningBank complete.csv 列顺序（21 列）
    ref_cols = [
        'deliveryPeriodIndex', 'timeStepIndex', 'advertiserNumber',
        'advertiserCategoryIndex', 'budget', 'CPAConstraint', 'remainingBudget',
        'pvIndex', 'pValue', 'pValueSigma', 'isEnd', 'bid', 'xi',
        'bid_base', 'lambda_base', 'lambda_lk', 'adSlot', 'cost',
        'isExposed', 'conversionAction', 'leastWinningCost',
    ]
    period_traffic = period_traffic[[c for c in ref_cols if c in period_traffic.columns]]

    complete_file = output_dir / f"period-{period_idx}-complete.csv"
    period_traffic.to_csv(complete_file, index=False)
    print(f"✓ Complete traffic 已保存: {complete_file}")
    print(f"  行数: {len(period_traffic):,}")

    print("\n" + "=" * 80)
    print("✅ 测试完成")
    print("=" * 80)

    return {
        'period':             period_idx,
        'checkpoint':         resolved_checkpoint,
        'social_welfare_P':   total_P,
        'platform_revenue_R': total_R,
        'p_r_ratio':          total_P / total_R if total_R > 0 else 0,
        'trajectory_file':    str(traj_file),
        'complete_file':      str(complete_file),
    }


def main():
    parser = argparse.ArgumentParser(description='测试模型（per-advertiser，与 ReasoningBank 格式一致）')
    parser.add_argument('--period',          type=int, default=None,                 help='测试单个 period')
    parser.add_argument('--period-start',    type=int, default=None,                 help='批量测试起始 period（含）')
    parser.add_argument('--period-end',      type=int, default=None,                 help='批量测试结束 period（含）')
    parser.add_argument('--checkpoint',      type=int, default=190656,               help='Checkpoint 步数')
    parser.add_argument('--model-dir',       type=str, default='src/results/models', help='模型基础目录')
    parser.add_argument('--checkpoint-path', type=str, default=None,
                        help='完整 checkpoint 路径（优先级高于 model-dir）')

    args = parser.parse_args()
    
    has_single = args.period is not None
    has_range = (args.period_start is not None) or (args.period_end is not None)

    if not has_single and not has_range:
        parser.error('必须提供 --period，或同时提供 --period-start/--period-end')
    if has_single and has_range:
        parser.error('--period 与 --period-start/--period-end 不能同时使用')
    if has_range and (args.period_start is None or args.period_end is None):
        parser.error('批量模式必须同时提供 --period-start 和 --period-end')
    if has_range and args.period_start > args.period_end:
        parser.error('--period-start 不能大于 --period-end')

    if has_single:
        result = test_with_trajectory_construction(
            args.period,
            args.checkpoint,
            args.model_dir,
            args.checkpoint_path,
        )

        if result:
            print(f"\n✅ 测试成功")
            print(f"   P={result['social_welfare_P']:.4f},  R={result['platform_revenue_R']:.4f}")
            print(f"   Trajectory: {result['trajectory_file']}")
            print(f"   Complete:   {result['complete_file']}")
        else:
            print(f"\n❌ 测试失败")
            sys.exit(1)
    else:
        periods = list(range(args.period_start, args.period_end + 1))
        all_results = []
        failed_periods = []

        print("\n" + "=" * 100)
        print(f"🚀 开始批量测试 Period {args.period_start}-{args.period_end}（共 {len(periods)} 个）")
        print("=" * 100)

        for p in periods:
            result = test_with_trajectory_construction(
                p,
                args.checkpoint,
                args.model_dir,
                args.checkpoint_path,
            )
            if result is None:
                failed_periods.append(p)
            else:
                all_results.append(result)

        if not all_results:
            print("\n❌ 批量测试失败：所有 period 均失败")
            sys.exit(1)

        p_values = [float(r['social_welfare_P']) for r in all_results]
        r_values = [float(r['platform_revenue_R']) for r in all_results]
        ratio_values = [float(r['p_r_ratio']) for r in all_results]

        summary = {
            'test_summary': {
                'num_periods': len(all_results),
                'periods': [int(r['period']) for r in all_results],
                'failed_periods': failed_periods,
                'checkpoint': int(all_results[0]['checkpoint']),
                'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            },
            'social_welfare_P': {
                'mean': float(np.mean(p_values)),
                'std': float(np.std(p_values)),
                'min': float(np.min(p_values)),
                'max': float(np.max(p_values)),
                'values': p_values,
            },
            'platform_revenue_R': {
                'mean': float(np.mean(r_values)),
                'std': float(np.std(r_values)),
                'min': float(np.min(r_values)),
                'max': float(np.max(r_values)),
                'values': r_values,
            },
            'p_r_ratio': {
                'mean': float(np.mean(ratio_values)),
                'std': float(np.std(ratio_values)),
                'min': float(np.min(ratio_values)),
                'max': float(np.max(ratio_values)),
                'values': ratio_values,
            },
            'period_details': [
                {
                    'period': int(r['period']),
                    'social_welfare_P': float(r['social_welfare_P']),
                    'platform_revenue_R': float(r['platform_revenue_R']),
                    'p_r_ratio': float(r['p_r_ratio']),
                }
                for r in all_results
            ],
        }

        output_dir = Path('results')
        output_dir.mkdir(exist_ok=True)
        name_span = f"{args.period_start}-{args.period_end}"

        aggregate_json = output_dir / f"periods_{name_span}_aggregate_stats.json"
        aggregate_report = output_dir / f"periods_{name_span}_aggregate_report.txt"

        # 兼容历史命名，方便已有分析脚本继续读取
        legacy_json = output_dir / f"aggregate_stats_period_{name_span}.json"
        legacy_report = output_dir / f"aggregate_report_period_{name_span}.txt"

        for fp in [aggregate_json, legacy_json]:
            with open(fp, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append(f"MAAB 批量测试聚合报告 - Period {name_span}")
        report_lines.append("=" * 100)
        report_lines.append("")
        report_lines.append(f"测试 period: {args.period_start}-{args.period_end}")
        report_lines.append(f"成功 period: {len(all_results)}")
        report_lines.append(f"失败 period: {failed_periods if failed_periods else '无'}")
        report_lines.append(f"checkpoint: {args.checkpoint}")
        report_lines.append("")
        report_lines.append("各 period 结果:")
        report_lines.append("  Period     P(社会福利)      R(平台收益)      P/R")
        report_lines.append("  " + "-" * 60)
        for r in all_results:
            report_lines.append(
                f"  {int(r['period']):>6}  {float(r['social_welfare_P']):>12.4f}  "
                f"{float(r['platform_revenue_R']):>12.4f}  {float(r['p_r_ratio']):>8.4f}"
            )
        report_lines.append("  " + "-" * 60)
        report_lines.append(f"  {'均值':>6}  {summary['social_welfare_P']['mean']:>12.4f}  {summary['platform_revenue_R']['mean']:>12.4f}  {summary['p_r_ratio']['mean']:>8.4f}")
        report_lines.append(f"  {'标准差':>6}  {summary['social_welfare_P']['std']:>12.4f}  {summary['platform_revenue_R']['std']:>12.4f}  {summary['p_r_ratio']['std']:>8.4f}")
        report_lines.append("")
        report_lines.append("=" * 100)

        report_text = "\n".join(report_lines) + "\n"
        for fp in [aggregate_report, legacy_report]:
            with open(fp, 'w', encoding='utf-8') as f:
                f.write(report_text)

        print("\n" + "=" * 100)
        print("✅ 批量测试完成")
        print("=" * 100)
        print(f"社会福利 P 均值: {summary['social_welfare_P']['mean']:.4f}")
        print(f"平台收益 R 均值: {summary['platform_revenue_R']['mean']:.4f}")
        print(f"P/R 均值      : {summary['p_r_ratio']['mean']:.4f}")
        print(f"聚合 JSON: {aggregate_json}")
        print(f"聚合 报告: {aggregate_report}")


if __name__ == '__main__':
    main()
