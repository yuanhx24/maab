#!/usr/bin/env python3
"""
正确的测试脚本 - 实现 Traffic → State → Action → Auction → Reward 流程

用法:
    python test_checkpoint_correct_flow.py \
        --checkpoint-dir results/models/your_model/190656 \
        --config iql_reasoningbank_improved_v2 \
        --env-config auction_reasoningbank_improved \
        --obs-dim 3  # 旧模型用3，新模型用16

特性：
    1. ✅ 从traffic数据开始（而不是完整trajectory）
    2. ✅ 环境自动构造16维state（包含真实traffic特征）
    3. ✅ 兼容旧checkpoint：自动从16维提取3维
    4. ✅ 执行真实拍卖
    5. ✅ 计算完整评估指标（预算使用率、ROI、CPA等）
"""

import os
import sys
import argparse
import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent / "src"
sys.path.insert(0, str(project_root))

from config import get_config
from envs import REGISTRY as env_REGISTRY
from components.episode_buffer import EpisodeBatch
from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def extract_obs_for_model(obs_16dim, obs_dim=16):
    """
    从环境的16维observation提取适合模型的observation
    
    Args:
        obs_16dim: 环境返回的16维observation (shape: [n_agents, 16])
        obs_dim: 模型期望的维度 (3 for old models, 16 for new models)
    
    Returns:
        适合模型的observation
    """
    if obs_dim == 3:
        # 旧模型：提取 [budget_ratio, time_progress, avg_pValue]
        # 对应原始3维: [budget, time, CPA]
        # 从16维提取: [1, 0, 5] -> [budget_ratio, time_progress, avg_pValue]
        obs_3dim = obs_16dim[:, [1, 0, 5]]  # Extract dims 1, 0, 5
        logging.debug(f"Extracted 3-dim obs from 16-dim: {obs_3dim.shape}")
        return obs_3dim
    elif obs_dim == 16:
        # 新模型：直接使用完整16维
        return obs_16dim
    else:
        raise ValueError(f"Unsupported obs_dim: {obs_dim}. Use 3 or 16.")


def test_checkpoint(args):
    """测试checkpoint并计算评估指标"""
    
    # 1. Load configuration
    config = get_config(args.config, args.env_config)
    
    # Override test-specific settings
    config['test_nepisode'] = args.test_episodes
    config['evaluate'] = True
    config['load_step'] = 0  # We'll load manually
    
    logging.info(f"🔧 Configuration loaded: {args.config} + {args.env_config}")
    logging.info(f"   Test episodes: {args.test_episodes}")
    logging.info(f"   Model observation dimension: {args.obs_dim}")
    
    # 2. Create environment (with real auction enabled)
    env_config = config["env_args"].copy()
    env_config["enable_real_auction"] = True
    
    env = env_REGISTRY[config["env"]](env_args=env_config)
    env_info = env.get_env_info()
    
    logging.info(f"✅ Environment created: {config['env']}")
    logging.info(f"   State space: {env_info['obs_shape']} (environment returns 16-dim)")
    logging.info(f"   Action space: {env_info['n_actions']}")
    logging.info(f"   Episode limit: {env_info['episode_limit']}")
    
    # 3. Load model
    checkpoint_path = Path(args.checkpoint_dir) / "agent.th"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Create agent with compatible obs_shape
    if args.obs_dim == 3:
        # Override for old models
        env_info['obs_shape'] = 3
        logging.info(f"⚠️  Using 3-dim compatibility mode for old checkpoint")
    
    config["agent_params"]["obs_shape"] = env_info["obs_shape"]
    config["agent_params"]["n_actions"] = env_info["n_actions"]
    config["agent_params"]["n_agents"] = env_info["n_agents"]
    
    from modules.agents import REGISTRY as agent_REGISTRY
    agent = agent_REGISTRY[config["agent"]](config["agent_params"])
    agent.load_state_dict(checkpoint)
    agent.eval()
    
    logging.info(f"✅ Model loaded from: {checkpoint_path}")
    logging.info(f"   Agent type: {config['agent']}")
    logging.info(f"   Model expects: {args.obs_dim}-dim observation")
    
    # 4. Run test episodes
    logging.info(f"\n{'='*60}")
    logging.info(f"Starting test episodes...")
    logging.info(f"{'='*60}\n")
    
    all_returns = []
    all_budget_usage = []
    all_roi = []
    all_cpa_actual = []
    all_cpa_constraint = []
    
    for episode_idx in range(args.test_episodes):
        logging.info(f"\n--- Episode {episode_idx + 1}/{args.test_episodes} ---")
        
        # Reset environment
        env.reset(test_mode=True)
        terminated = False
        episode_return = 0
        episode_steps = 0
        
        # Episode loop
        while not terminated:
            # Get observation (environment returns 16-dim with real traffic features)
            obs = env.get_obs()  # Shape: [n_agents, 16]
            
            # Extract compatible observation for model
            model_obs = extract_obs_for_model(obs, args.obs_dim)
            
            # Get available actions
            avail_actions = env.get_avail_actions()
            
            # Model inference
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(model_obs).unsqueeze(0)  # [1, n_agents, obs_dim]
                avail_tensor = torch.FloatTensor(avail_actions).unsqueeze(0)
                
                agent_outs = agent.forward(obs_tensor)
                
                # Mask unavailable actions
                agent_outs[avail_tensor == 0] = -1e10
                
                # Select actions (greedy for testing)
                actions = agent_outs.max(dim=-1)[1].squeeze(0).numpy()
            
            # Execute actions in environment (with real auction)
            reward, terminated, info = env.step(actions, test_mode=True)
            
            episode_return += reward
            episode_steps += 1
            
            if episode_steps % 10 == 0:
                logging.info(f"  Step {episode_steps}: reward={reward:.2f}, cumulative={episode_return:.2f}")
        
        # Collect episode statistics
        all_returns.append(episode_return)
        
        # Get final statistics from environment
        final_stats = env.get_stats()
        
        if final_stats:
            # Extract metrics for each group
            for group_id in range(env_info['n_agents']):
                if f'group_{group_id}_budget_usage' in final_stats:
                    budget_usage = final_stats[f'group_{group_id}_budget_usage']
                    all_budget_usage.append(budget_usage)
                    
                if f'group_{group_id}_roi' in final_stats:
                    roi = final_stats[f'group_{group_id}_roi']
                    all_roi.append(roi)
                    
                if f'group_{group_id}_actual_cpa' in final_stats:
                    cpa_actual = final_stats[f'group_{group_id}_actual_cpa']
                    all_cpa_actual.append(cpa_actual)
                    
                if f'group_{group_id}_cpa_constraint' in final_stats:
                    cpa_constraint = final_stats[f'group_{group_id}_cpa_constraint']
                    all_cpa_constraint.append(cpa_constraint)
        
        logging.info(f"✅ Episode {episode_idx + 1} finished:")
        logging.info(f"   Total return: {episode_return:.2f}")
        logging.info(f"   Steps: {episode_steps}")
    
    # 5. Print summary statistics
    logging.info(f"\n{'='*60}")
    logging.info(f"TEST SUMMARY")
    logging.info(f"{'='*60}")
    logging.info(f"Checkpoint: {args.checkpoint_dir}")
    logging.info(f"Episodes: {args.test_episodes}")
    logging.info(f"Model observation dim: {args.obs_dim}")
    logging.info(f"")
    logging.info(f"📊 Performance Metrics:")
    logging.info(f"   Average Return: {np.mean(all_returns):.2f} ± {np.std(all_returns):.2f}")
    
    if all_budget_usage:
        logging.info(f"   Budget Usage: {np.mean(all_budget_usage)*100:.2f}% ± {np.std(all_budget_usage)*100:.2f}%")
    
    if all_roi:
        logging.info(f"   ROI: {np.mean(all_roi):.4f} ± {np.std(all_roi):.4f}")
    
    if all_cpa_actual and all_cpa_constraint:
        avg_cpa_actual = np.mean(all_cpa_actual)
        avg_cpa_constraint = np.mean(all_cpa_constraint)
        cpa_satisfaction = (avg_cpa_actual <= avg_cpa_constraint)
        logging.info(f"   Actual CPA: {avg_cpa_actual:.2f}")
        logging.info(f"   CPA Constraint: {avg_cpa_constraint:.2f}")
        logging.info(f"   CPA Satisfied: {'✅ Yes' if cpa_satisfaction else '❌ No'}")
    
    logging.info(f"{'='*60}\n")
    
    # 6. Save results
    results = {
        'checkpoint': str(args.checkpoint_dir),
        'test_episodes': args.test_episodes,
        'obs_dim': args.obs_dim,
        'avg_return': float(np.mean(all_returns)),
        'std_return': float(np.std(all_returns)),
        'avg_budget_usage': float(np.mean(all_budget_usage)) if all_budget_usage else None,
        'avg_roi': float(np.mean(all_roi)) if all_roi else None,
        'avg_cpa_actual': float(np.mean(all_cpa_actual)) if all_cpa_actual else None,
        'avg_cpa_constraint': float(np.mean(all_cpa_constraint)) if all_cpa_constraint else None,
        'timestamp': datetime.now().isoformat()
    }
    
    output_file = f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    import json
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logging.info(f"📁 Results saved to: {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Test checkpoint with correct traffic→state→action→auction flow')
    
    parser.add_argument('--checkpoint-dir', type=str, required=True,
                        help='Path to checkpoint directory (containing agent.th)')
    parser.add_argument('--config', type=str, default='iql_reasoningbank_improved_v2',
                        help='Algorithm config name')
    parser.add_argument('--env-config', type=str, default='auction_reasoningbank_improved',
                        help='Environment config name')
    parser.add_argument('--obs-dim', type=int, default=16, choices=[3, 16],
                        help='Observation dimension for model (3 for old checkpoints, 16 for new)')
    parser.add_argument('--test-episodes', type=int, default=5,
                        help='Number of test episodes')
    parser.add_argument('--gpu', type=int, default=None,
                        help='GPU device ID (None for CPU)')
    
    args = parser.parse_args()
    
    # Set GPU
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        logging.info(f"🎮 Using GPU: {args.gpu}")
    else:
        logging.info(f"💻 Using CPU")
    
    # Run test
    test_checkpoint(args)


if __name__ == '__main__':
    main()
