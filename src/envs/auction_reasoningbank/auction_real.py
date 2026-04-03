"""
Real auction implementation methods for AuctionReasoningBank.
This file contains the auction logic that should be integrated into auction_reasoningbank.py
"""

import numpy as np
import pandas as pd
from absl import logging


def update_units_with_real_auction(self, actions_int, test_mode=False):
    """
    Update agent states using REAL AUCTION (instead of reading from trajectory).
    
    完整流程:
    1. 从actions计算bid_factors
    2. 加载当前timestep的traffic数据
    3. 计算个性化出价
    4. 执行GSP拍卖
    5. 从拍卖结果计算真实reward
    """
    # Get current timestep traffic data
    current_traffic = self._get_current_timestep_traffic(test_mode)
    
    if current_traffic is None or len(current_traffic) == 0:
        logging.warning(f"No traffic data for timestep {self._episode_steps}")
        # Fallback to trajectory-based rewards
        return self._update_units_from_trajectory(actions_int, test_mode)
    
    # Step 1: Convert actions to bid factors
    bid_factors = np.array([self.auc_action[a] for a in actions_int])
    
    # Step 2: Compute personalized bids for each advertiser
    bids_dict = self._compute_personalized_bids(bid_factors, current_traffic)
    
    # Step 3: Run auction
    auction_results = self._run_gsp_auction(current_traffic, bids_dict)
    
    # Step 4: Calculate rewards from auction results
    rewards = self._compute_rewards_from_auction(auction_results, actions_int)
    
    # Step 5: Update agent statistics
    self._update_agent_stats(auction_results)
    
    return rewards


def _get_current_timestep_traffic(self, test_mode=False):
    """Get traffic data for current timestep."""
    if self.traffic_data.empty:
        return None
    
    # Get current period index
    if test_mode:
        periods = sorted(self.traffic_data['deliveryPeriodIndex'].unique())
        period_idx = periods[self.cur_episode_test - 1] if self.cur_episode_test > 0 else periods[0]
    else:
        periods = sorted(self.traffic_data['deliveryPeriodIndex'].unique())
        period_idx = periods[self.cur_episode_train - 1] if self.cur_episode_train > 0 else periods[0]
    
    # Filter traffic for current period and timestep
    current_traffic = self.traffic_data[
        (self.traffic_data['deliveryPeriodIndex'] == period_idx) &
        (self.traffic_data['timeStepIndex'] == self._episode_steps)
    ].copy()
    
    return current_traffic


def _compute_personalized_bids(self, bid_factors, current_traffic):
    """
    Compute personalized bids for each advertiser based on group bid factors.
    
    逻辑:
    - 每个group有一个bid_factor (从action转换而来)
    - 组内每个advertiser根据价值优势调整出价
    - bid_{l,k} = bid_factor_l * pValue_{l,k}
    """
    bids_dict = {}
    
    for group_id in range(self.n_agents):
        group_advertisers = self.agents[group_id]["advertisers"]
        group_bid_factor = bid_factors[group_id]
        
        # Get traffic for this group's advertisers
        group_mask = current_traffic['advertiserNumber'].isin(group_advertisers)
        group_traffic = current_traffic[group_mask]
        
        if len(group_traffic) == 0:
            continue
        
        # Compute bids for each PV
        # bid = bid_factor * pValue
        for _, row in group_traffic.iterrows():
            adv_num = int(row['advertiserNumber'])
            pv_idx = int(row['pvIndex'])
            pv_value = float(row['pValue'])
            
            # Compute bid with action_mapping multiplier
            bid = group_bid_factor * pv_value * self.action_mapping
            
            if adv_num not in bids_dict:
                bids_dict[adv_num] = {}
            bids_dict[adv_num][pv_idx] = bid
    
    return bids_dict


def _run_gsp_auction(self, current_traffic, bids_dict):
    """
    Run GSP auction using AuctionNet's BiddingEnv.
    
    输入: 
    - current_traffic: 当前timestep的PV数据
    - bids_dict: {advertiser: {pvIndex: bid}}
    
    输出:
    - auction_results: {advertiser: {'cost': total_cost, 'conversions': total_conversions, ...}}
    """
    # Prepare data for auction
    unique_pvs = current_traffic['pvIndex'].unique()
    n_pvs = len(unique_pvs)
    n_advertisers = 48  # Fixed number
    
    # Create bid matrix: [n_pvs, n_advertisers]
    bids = np.zeros((n_pvs, n_advertisers))
    pv_values = np.zeros((n_pvs, n_advertisers))
    pv_sigmas = np.zeros((n_pvs, n_advertisers))
    
    pv_to_idx = {pv: idx for idx, pv in enumerate(unique_pvs)}
    
    for _, row in current_traffic.iterrows():
        pv_idx = pv_to_idx[int(row['pvIndex'])]
        adv_num = int(row['advertiserNumber'])
        
        # Set bid
        if adv_num in bids_dict and int(row['pvIndex']) in bids_dict[adv_num]:
            bids[pv_idx, adv_num] = bids_dict[adv_num][int(row['pvIndex'])]
        
        # Set pValue and sigma
        pv_values[pv_idx, adv_num] = float(row['pValue'])
        if 'pValueSigma' in row:
            pv_sigmas[pv_idx, adv_num] = float(row['pValueSigma'])
    
    # Run auction
    if self.auction_env is not None:
        try:
            xi, slot, cost, isExposed, conversionAction, leastWinningCost, market_prices = \
                self.auction_env.simulate_ad_bidding(pv_values, pv_sigmas, bids)
            
            # Aggregate results by advertiser
            auction_results = {}
            for adv_num in range(n_advertisers):
                total_cost = cost[:, adv_num].sum()
                total_conversions = conversionAction[:, adv_num].sum()
                total_exposed = isExposed[:, adv_num].sum()
                
                auction_results[adv_num] = {
                    'cost': total_cost,
                    'conversions': total_conversions,
                    'exposed': total_exposed,
                    'pvalue': pv_values[:, adv_num].sum()
                }
            
            return auction_results
            
        except Exception as e:
            logging.error(f"Auction simulation failed: {e}")
            return {}
    else:
        logging.warning("Auction engine not available")
        return {}


def _compute_rewards_from_auction(self, auction_results, actions_int):
    """
    Calculate rewards from auction results.
    
    Returns 7-element array:
    [train_reward_0, train_reward_1, train_reward_2,
     eval_reward_0, eval_reward_1, eval_reward_2, 
     platform_reward]
    """
    train_rewards = np.zeros(self.n_agents)
    eval_rewards = np.zeros(self.n_agents)
    platform_reward = 0.0
    
    for group_id in range(self.n_agents):
        group_advertisers = self.agents[group_id]["advertisers"]
        
        # Aggregate results for this group
        group_conversions = 0
        group_cost = 0
        group_pvalue = 0
        
        for adv_num in group_advertisers:
            if adv_num in auction_results:
                group_conversions += auction_results[adv_num]['conversions']
                group_cost += auction_results[adv_num]['cost']
                group_pvalue += auction_results[adv_num]['pvalue']
        
        # Eval reward: total conversions or pValue
        eval_rewards[group_id] = group_pvalue
        
        # Train reward: normalized
        n_advertisers = len(group_advertisers)
        train_rewards[group_id] = group_pvalue / n_advertisers if n_advertisers > 0 else 0
        
        # Platform reward
        platform_reward += group_cost
        
        # Update agent stats
        self.agents[group_id]["total_conversions"] += group_conversions
        self.agents[group_id]["total_cost"] += group_cost
        self.agents[group_id]["last_bid"] = self.auc_action[actions_int[group_id]]
    
    # Apply reward scaling if enabled
    if self.reward_scale:
        eval_rewards = eval_rewards / self.reward_scale_rate
        platform_reward = platform_reward / self.reward_scale_rate
    
    # Concatenate rewards
    rewards = np.concatenate([train_rewards, eval_rewards, [platform_reward]])
    
    return rewards


def _update_agent_stats(self, auction_results):
    """Update agent statistics from auction results."""
    for group_id in range(self.n_agents):
        group_advertisers = self.agents[group_id]["advertisers"]
        
        n_wins = 0
        for adv_num in group_advertisers:
            if adv_num in auction_results:
                n_wins += auction_results[adv_num]['exposed']
        
        self.agents[group_id]["n_wins"] += int(n_wins)
        self.agents[group_id]["last_win_rate"] = (
            self.agents[group_id]["n_wins"] / ((self._episode_steps + 1) * len(group_advertisers))
            if len(group_advertisers) > 0 else 0
        )


def _update_units_from_trajectory(self, actions_int, test_mode=False):
    """Fallback: original trajectory-based reward (for training)."""
    # Get current timestep data from trajectory
    timestep_data = self.current_episode_data[
        self.current_episode_data['timeStepIndex'] == self._episode_steps
    ]
    
    # Initialize rewards
    train_rewards = np.zeros(self.n_agents)
    eval_rewards = np.zeros(self.n_agents)
    platform_reward = 0.0
    
    # Process each group
    for group_id in range(self.n_agents):
        advertisers = self.agents[group_id]["advertisers"]
        group_data = timestep_data[timestep_data['advertiserNumber'].isin(advertisers)]
        
        if len(group_data) == 0:
            continue
        
        # Aggregate rewards
        group_reward = group_data['reward'].sum() if 'reward' in group_data.columns else 0
        group_reward_continuous = group_data['reward_continuous'].sum() if 'reward_continuous' in group_data.columns else 0
        
        # Update stats
        self.agents[group_id]["total_conversions"] += group_reward
        self.agents[group_id]["n_wins"] += len(group_data)
        
        # Rewards
        eval_rewards[group_id] = group_reward_continuous
        train_rewards[group_id] = group_reward_continuous / len(advertisers) if len(advertisers) > 0 else 0
        platform_reward += group_cost
        
        # Update tracking
        self.agents[group_id]["last_bid"] = self.auc_action[actions_int[group_id]]
        self.agents[group_id]["last_win_rate"] = self.agents[group_id]["n_wins"] / (self._episode_steps + 1)
    
    # Apply cooperative scaling if needed
    if self.coop != 0:
        joint_action = [self.auc_action[x] for x in actions_int]
        train_rewards = self._apply_coop_scaling(train_rewards, joint_action)
    
    # Apply reward scaling
    if self.reward_scale:
        eval_rewards = eval_rewards / self.reward_scale_rate
        platform_reward = platform_reward / self.reward_scale_rate
    
    rewards = np.concatenate([train_rewards, eval_rewards, [platform_reward]])
    
    return rewards
