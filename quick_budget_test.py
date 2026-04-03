#!/usr/bin/env python3
"""
快速预算使用测试 - 直接测试模型的预算使用情况
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import functools

print = functools.partial(print, flush=True)

MAAB_ROOT = "/home/yuanhx/storage/second/maab"
sys.path.insert(0, os.path.join(MAAB_ROOT, "src"))

from envs.auction_reasoningbank.auction_reasoningbank import AuctionReasoningBank
from modules.agents.mlp_agent import MLPAgent

class Args:
    def __init__(self):
        self.rnn_hidden_dim = 64


def quick_budget_test(model_dir, checkpoint_step, period_idx=59):
    """快速测试预算使用情况"""
    
    print("="*80)
    print(f"快速预算测试: Period-{period_idx}, Checkpoint-{checkpoint_step}")
    print("="*80)
    
    # 模型路径
    model_path = f"{model_dir}/{checkpoint_step}/agent.th"
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    # Traffic数据路径
    traffic_file = f"/home/yuanhx/storage/second/ReasoningBank/data/old/test_period_{period_idx}.csv"
    if not os.path.exists(traffic_file):
        print(f"❌ Traffic文件不存在: {traffic_file}")
        return
    
    print(f"\n✓ 模型: {model_path}")
    print(f"✓ Traffic: {traffic_file}")
    
    # 创建环境 - 真实拍卖模式
    print("\n创建真实拍卖环境...")
    env = AuctionReasoningBank(
        n_agents=3,
        limit=48,
        n_actions=21,
        test_trajectory=traffic_file,  # 用于初始化
        test_traffic=traffic_file,      # 真实拍卖数据
        enable_real_auction=True,       # 启用真实拍卖
        n_slots=3,
        reserve_price=0.01,
        obs_last_win_rate=False,
        reward_scale=True,
        reward_scale_rate=5,
        debug=False,
        action_mapping=10,
        test_period_index=period_idx
    )
    print("✓ 环境已创建 (enable_real_auction=True)")
    
    # 加载模型
    print("\n加载模型...")
    args = Args()
    agent = MLPAgent(input_shape=27, output_shape=21, args=args)
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    agent.load_state_dict(checkpoint)
    agent.eval()
    print(f"✓ 模型已加载 (checkpoint-{checkpoint_step})")
    
    # 重置环境并获取初始状态
    print("\n开始测试...")
    env.reset(test_mode=True)
    
    # 获取初始预算
    initial_budgets = []
    for agent_id in range(3):
        initial_budgets.append(env.agents[agent_id]["remain_budget"])
    
    print(f"\n初始预算:")
    for i, budget in enumerate(initial_budgets):
        print(f"  Group {i}: {budget:,.2f}")
    
    # 运行48个timesteps
    last_actions = [0, 0, 0]
    all_actions = []
    total_rewards = [0.0, 0.0, 0.0]
    
    for step in range(48):
        # 获取观察并选择动作
        obs_list = env.get_obs()
        actions = []
        
        for agent_id in range(3):
            agent_obs = obs_list[agent_id]
            last_action_onehot = np.zeros(21)
            last_action_onehot[last_actions[agent_id]] = 1.0
            agent_id_onehot = np.zeros(3)
            agent_id_onehot[agent_id] = 1.0
            
            agent_input = np.concatenate([agent_obs, last_action_onehot, agent_id_onehot])
            
            hidden = agent.init_hidden()
            input_tensor = torch.FloatTensor(agent_input).unsqueeze(0)
            q_values, _ = agent(input_tensor, hidden)
            
            action = q_values.argmax(dim=-1).item()
            actions.append(action)
        
        all_actions.append(actions)
        
        # 执行动作
        rewards, terminated, info = env.step(actions, test_mode=True)
        
        for i in range(3):
            total_rewards[i] += rewards[i]
        
        last_actions = actions
        
        if (step + 1) % 10 == 0:
            # 获取当前剩余预算
            remaining = [env.agents[i]["remain_budget"] for i in range(3)]
            used_pct = [(1 - remaining[i]/initial_budgets[i])*100 for i in range(3)]
            print(f"  Step {step+1:2d}: " + 
                  f"actions={actions}, " +
                  f"budget_used=[{used_pct[0]:.1f}%, {used_pct[1]:.1f}%, {used_pct[2]:.1f}%]")
        
        if terminated:
            print(f"\n⚠️  Episode在step {step}提前终止")
            break
    
    # 最终统计
    print("\n" + "="*80)
    print("测试结果")
    print("="*80)
    
    final_budgets = []
    for agent_id in range(3):
        final_budgets.append(env.agents[agent_id]["remain_budget"])
    
    print(f"\n💰 预算使用情况:")
    print(f"  {'Group':<6} {'初始预算':>15} {'剩余预算':>15} {'已使用':>15} {'使用率':>10}")
    print("  " + "-"*70)
    for i in range(3):
        initial = initial_budgets[i]
        remaining = final_budgets[i]
        used = initial - remaining
        usage_pct = (used / initial * 100) if initial > 0 else 0
        print(f"  Group{i} {initial:>15,.2f} {remaining:>15,.2f} {used:>15,.2f} {usage_pct:>9.2f}%")
    
    print(f"\n📊 其他统计:")
    print(f"  总奖励: {total_rewards}")
    print(f"  平均奖励: {[f'{r:.2f}' for r in total_rewards]}")
    
    # 动作统计
    all_actions_flat = [a for step_actions in all_actions for a in step_actions]
    print(f"\n🎯 动作统计:")
    print(f"  平均动作: {np.mean(all_actions_flat):.2f}")
    print(f"  动作范围: {min(all_actions_flat)} - {max(all_actions_flat)}")
    
    print("\n" + "="*80)
    print("✅ 测试完成")
    print("="*80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='快速预算使用测试')
    parser.add_argument('--model-dir', type=str, required=True, help='模型目录路径')
    parser.add_argument('--checkpoint', type=int, required=True, help='Checkpoint步数')
    parser.add_argument('--period', type=int, default=59, help='测试period')
    
    args = parser.parse_args()
    
    quick_budget_test(args.model_dir, args.checkpoint, args.period)
