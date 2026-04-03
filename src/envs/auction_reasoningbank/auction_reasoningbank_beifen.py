from envs.multiagentenv import MultiAgentEnv
import warnings
from copy import deepcopy
from utils.rl_utils import softmax
import numpy as np
from absl import logging
import pandas as pd
import json
import ast
from pathlib import Path
import sys

# Add AuctionNet path for BiddingEnv
AUCTIONNET_PATH = "/home/yuanhx/storage/second/AuctionNet"
if AUCTIONNET_PATH not in sys.path:
    sys.path.insert(0, AUCTIONNET_PATH)

pd.options.mode.chained_assignment = None


class AuctionReasoningBank(MultiAgentEnv):
    """
    Multi-agent auction environment for ReasoningBank trajectory data.
    Supports 3 groups of advertisers with CPA and Budget constraints.
    """
    
    def __init__(self, **kwargs):
        # Data paths
        self.train_trajectories = kwargs.get("train_trajectories", [])
        self.test_trajectory = kwargs.get("test_trajectory", "")
        self.test_traffic = kwargs.get("test_traffic", "")  # NEW: traffic data for real auction
        self.advertiser_groups_path = kwargs.get("advertiser_groups_path", "")
        
        # Environment parameters
        self.n_agents = kwargs["n_agents"]  # 3 groups
        self.episode_limit = kwargs["limit"]  # 48 timesteps
        self.coop = kwargs.get("coop", 0)
        
        # Auction parameters
        self.enable_real_auction = kwargs.get("enable_real_auction", False)
        self.n_slots = kwargs.get("n_slots", 3)
        self.reserve_price = kwargs.get("reserve_price", 0.01)
        
        # Observations and state
        self.obs_last_win_rate = kwargs.get("obs_last_win_rate", False)
        self.obs_instead_of_state = kwargs.get("obs_instead_of_state", True)
        
        # Rewards args
        self.reward_scale = kwargs.get("reward_scale", True)
        self.reward_scale_rate = kwargs.get("reward_scale_rate", 20)
        
        # Other
        self._seed = kwargs.get("seed", 0)
        self.debug = kwargs.get("debug", False)
        self.action_mapping = kwargs.get("action_mapping", 10)  # Bidding multiplier for ReasoningBank data
        self.test_period_index = kwargs.get("test_period_index", None)  # Specific period to test (e.g., 59)
        
        # Actions
        self.n_actions = kwargs["n_actions"]
        self.auc_action = np.linspace(0, 1.0, self.n_actions)
        
        # Load advertiser groups
        self._load_advertiser_groups()
        
        # Load trajectory data
        self._load_trajectory_data()
        
        # Load traffic data (for real auction)
        self.traffic_data = pd.DataFrame()
        if self.enable_real_auction and self.test_traffic:
            self._load_traffic_data()
        
        # Initialize auction engine (if enabled)
        self.auction_env = None
        if self.enable_real_auction:
            try:
                from envs.auction_reasoningbank.bidding_env_simple import SimpleBiddingEnv
                self.auction_env = SimpleBiddingEnv(
                    reserve_pv_price=self.reserve_price,
                    min_remaining_budget=0.1,
                    n_slots=self.n_slots
                )
                logging.info("✓ Auction engine initialized for real auction testing")
            except Exception as e:
                logging.warning(f"Failed to initialize auction engine: {e}")
                logging.warning("Falling back to trajectory-based rewards")
                import traceback
                traceback.print_exc()
                self.enable_real_auction = False
        
        # Episode tracking
        self.cur_episode_train = 0
        self.cur_episode_test = 0
        self.n_episodes_train = 0
        self.n_episodes_test = 0
        
        # Map info
        self.agents = {}
        self._episode_count = 0
        self._episode_steps = 0
        self._total_steps = 0
        self._obs = None
        self.last_action = np.zeros((self.n_agents, self.n_actions))
        
        # Current episode data
        self.current_episode_data = None
        self.period_budgets = {}  # Budget for each advertiser in current period
        self.period_cpa_constraints = {}  # CPA constraints for each advertiser
        
        # 🔧 Historical tracking for state construction (like ReasoningBank)
        self.group_history = {}  # {group_id: {"avg_bid": [], "avg_pValue": [], ...}}
        
    def _load_advertiser_groups(self):
        """Load advertiser group configuration from JSON file."""
        if not self.advertiser_groups_path or not Path(self.advertiser_groups_path).exists():
            # Default grouping
            logging.warning("Advertiser groups file not found, using default grouping")
            self.advertiser_groups = {
                "group_0": list(range(0, 16)),
                "group_1": list(range(16, 32)),
                "group_2": list(range(32, 48))
            }
        else:
            with open(self.advertiser_groups_path, 'r') as f:
                self.advertiser_groups = json.load(f)
        
        # Create reverse mapping: advertiser -> group_id
        self.advertiser_to_group = {}
        for group_id, (group_name, advertisers) in enumerate(self.advertiser_groups.items()):
            for adv in advertisers:
                self.advertiser_to_group[adv] = group_id
        
        logging.info(f"Loaded advertiser groups: {len(self.advertiser_groups)} groups")
        for group_name, advertisers in self.advertiser_groups.items():
            logging.info(f"  {group_name}: {len(advertisers)} advertisers")
    
    def _load_trajectory_data(self):
        """Load trajectory data from CSV files."""
        # Load training trajectories
        train_dfs = []
        for traj_path in self.train_trajectories:
            if Path(traj_path).exists():
                df = pd.read_csv(traj_path)
                train_dfs.append(df)
                logging.info(f"Loaded training trajectory: {traj_path} ({len(df)} rows)")
        
        if train_dfs:
            self.train_data = pd.concat(train_dfs, axis=0, ignore_index=True)
            # Parse state and next_state from string to tuple
            self.train_data['state'] = self.train_data['state'].apply(self._parse_state)
            if 'next_state' in self.train_data.columns:
                self.train_data['next_state'] = self.train_data['next_state'].apply(self._parse_state)
            
            # Count episodes (unique deliveryPeriodIndex, advertiserNumber combinations)
            episode_groups = self.train_data.groupby(['deliveryPeriodIndex', 'advertiserNumber']).ngroups
            self.n_episodes_train = len(self.train_data['deliveryPeriodIndex'].unique())
            logging.info(f"Training data loaded: {len(self.train_data)} samples, {self.n_episodes_train} periods")
        else:
            self.train_data = pd.DataFrame()
            logging.warning("No training data loaded")
        
        # Load test trajectory
        if self.test_trajectory and Path(self.test_trajectory).exists():
            self.test_data = pd.read_csv(self.test_trajectory)
            # Only parse state columns if they exist (some test data may not have pre-computed states)
            if 'state' in self.test_data.columns:
                logging.info("Parsing test state column...")
                self.test_data['state'] = self.test_data['state'].apply(self._parse_state)
            if 'next_state' in self.test_data.columns:
                self.test_data['next_state'] = self.test_data['next_state'].apply(self._parse_state)
            
            self.n_episodes_test = len(self.test_data['deliveryPeriodIndex'].unique())
            logging.info(f"Test data loaded: {len(self.test_data)} samples, {self.n_episodes_test} periods")
        else:
            self.test_data = pd.DataFrame()
            logging.warning("No test data loaded")
    
    def _parse_state(self, state_str):
        """Parse state string to tuple."""
        if pd.isna(state_str) or state_str is None:
            return None
        if isinstance(state_str, tuple):
            return state_str
        try:
            return ast.literal_eval(state_str)
        except:
            return None
    
    def _load_traffic_data(self):
        """Load traffic data for real auction testing."""
        if not self.test_traffic or not Path(self.test_traffic).exists():
            logging.warning(f"Traffic data file not found: {self.test_traffic}")
            return
        
        try:
            print(f"   Loading traffic data from {self.test_traffic}...", flush=True)
            self.traffic_data = pd.read_csv(self.test_traffic)
            print(f"   ✓ Traffic data loaded: {len(self.traffic_data)} PVs", flush=True)
            logging.info(f"Traffic data loaded: {len(self.traffic_data)} PVs, "
                        f"{self.traffic_data['deliveryPeriodIndex'].nunique()} periods")
        except Exception as e:
            logging.error(f"Failed to load traffic data: {e}")
            self.traffic_data = pd.DataFrame()
    
    def reset(self, test_mode=False):
        """Reset the environment for a new episode."""
        self._episode_steps = 0
        
        # Get episode data
        self.current_episode_data = self._get_episode_data(test_mode=test_mode)
        
        # Initialize agents (groups)
        self.init_units(test_mode=test_mode)
        
        # Reset tracking
        self.death_tracker_units = np.zeros(self.n_agents)
        self.last_action = np.zeros((self.n_agents, self.n_actions))
        
        if self.debug:
            logging.debug("Started Episode {}".format(self._episode_count).center(60, "*"))
        
        return self.get_obs(), self.get_state()
    
    def _get_episode_data(self, test_mode=False):
        """Get data for current episode (one delivery period)."""
        if test_mode:
            # 如果没有测试数据，使用训练数据进行测试
            if self.test_data.empty:
                if self.train_data.empty:
                    raise ValueError("No data available for testing")
                periods = sorted(self.train_data['deliveryPeriodIndex'].unique())
                period_idx = periods[self.cur_episode_test % len(periods)]
                self.cur_episode_test += 1
                data = self.train_data[self.train_data['deliveryPeriodIndex'] == period_idx]
            else:
                periods = sorted(self.test_data['deliveryPeriodIndex'].unique())
                # Support testing specific period via test_period_index config
                if hasattr(self, 'test_period_index') and self.test_period_index is not None:
                    # Only test the specified period
                    period_idx = self.test_period_index
                    logging.info(f"Testing specific period: {period_idx}")
                else:
                    # Default: cycle through all periods
                    period_idx = periods[self.cur_episode_test % len(periods)]
                self.cur_episode_test += 1
                data = self.test_data[self.test_data['deliveryPeriodIndex'] == period_idx]
        else:
            # 训练模式：如果没有训练数据，使用测试数据（仅用于evaluate=True的情况）
            if self.train_data.empty:
                if self.test_data.empty:
                    raise ValueError("No data available for training")
                # Use test data as fallback when no training data (e.g., evaluate-only mode)
                logging.warning("No training data available, using test data for initialization")
                periods = sorted(self.test_data['deliveryPeriodIndex'].unique())
                period_idx = periods[self.cur_episode_train % len(periods)]
                self.cur_episode_train += 1
                data = self.test_data[self.test_data['deliveryPeriodIndex'] == period_idx]
                return data
            
            periods = sorted(self.train_data['deliveryPeriodIndex'].unique())
            period_idx = periods[self.cur_episode_train % len(periods)]
            self.cur_episode_train += 1
            data = self.train_data[self.train_data['deliveryPeriodIndex'] == period_idx]
        
        # Store budget and CPA constraints for this period
        self.period_budgets = {}
        self.period_cpa_constraints = {}
        for adv_num in data['advertiserNumber'].unique():
            adv_data = data[data['advertiserNumber'] == adv_num].iloc[0]
            self.period_budgets[int(adv_num)] = float(adv_data['budget'])
            self.period_cpa_constraints[int(adv_num)] = float(adv_data['CPAConstraint'])
        
        return data
    
    def init_units(self, test_mode=False):
        """Initialize agent (group) states."""
        # Initialize each group
        for group_id in range(self.n_agents):
            group_name = f"group_{group_id}"
            advertisers = self.advertiser_groups.get(group_name, [])
            
            # Calculate total budget for this group
            total_budget = sum(self.period_budgets.get(adv, 0) for adv in advertisers)
            
            # Get average CPA constraint
            cpa_values = [self.period_cpa_constraints.get(adv, 0) for adv in advertisers if adv in self.period_cpa_constraints]
            avg_cpa = np.mean(cpa_values) if cpa_values else 0
            
            # 🔧 Get initial state from trajectory data (first timestep, first advertiser in group)
            initial_state = None
            state_loaded_from_data = False
            
            if advertisers and not self.current_episode_data.empty:
                # Get first timestep data for first advertiser in this group
                first_adv = advertisers[0]
                first_timestep_data = self.current_episode_data[
                    (self.current_episode_data['timeStepIndex'] == 0) &
                    (self.current_episode_data['advertiserNumber'] == first_adv)
                ]
                
                # Check if state column exists
                if 'state' not in self.current_episode_data.columns:
                    # Only allow missing state column for test mode with enable_real_auction
                    if not (test_mode and self.enable_real_auction):
                        raise ValueError(
                            f"❌ Trajectory data missing 'state' column!\n"
                            f"   Training mode MUST have state column in trajectory data.\n"
                            f"   File: {self.test_trajectory if test_mode else self.train_trajectories}\n"
                            f"   Either:\n"
                            f"   1. Use trajectory files with 'state' column (from trajectory_converter)\n"
                            f"   2. Enable real auction mode (enable_real_auction=True) for testing\n"
                        )
                    # Test mode with real auction: construct initial state with zeros (reasonable at t=0)
                    logging.info(f"⚠️  Group {group_id}: No state column, using initial zeros (real auction mode)")
                elif len(first_timestep_data) > 0:
                    state_val = first_timestep_data['state'].iloc[0]
                    if not pd.isna(state_val) and state_val is not None:
                        initial_state = list(state_val) if isinstance(state_val, tuple) else state_val
                        state_loaded_from_data = True
                        logging.debug(f"✓ Group {group_id}: Loaded initial state from trajectory data")
            
            # Fallback: construct initial state with zeros (only reasonable at t=0)
            if initial_state is None:
                initial_state = [
                    1.0,                        # state[0]: time progress (start at t=0)
                    1.0,                        # state[1]: budget ratio (full budget)
                    0.0, 0.0, 0.0, 0.0,        # state[2-5]: historical metrics (no history yet)
                    0.0, 0.0, 0.0, 0.0,        # state[6-9]: other features
                    0.0, 0.0,                   # state[10-11]: more features
                    0.0,                        # state[12]: current pValue
                    0.0, 0.0, 0.0,             # state[13-15]: traffic features
                ]
                if not state_loaded_from_data and not self.current_episode_data.empty:
                    logging.warning(
                        f"⚠️  Group {group_id}: Could not load initial state from data, using zeros. "
                        f"This is OK at t=0 but check trajectory data quality."
                    )
            
            # 🔧 Initialize historical tracking
            self.group_history[group_id] = {
                "avg_bid": [],
                "avg_leastWinningCost": [],
                "avg_pValue": [],
                "avg_conversionAction": [],
                "avg_xi": [],
                "timestep_volumes": [],
            }
            
            self.agents[group_id] = {
                "advertisers": advertisers,
                "initial_budget": total_budget,
                "remain_budget": total_budget,
                "avg_cpa_constraint": avg_cpa,
                "last_bid": 0,
                "last_win_rate": 0,
                "n_wins": 0,
                "total_conversions": 0,
                "total_cost": 0,
                "current_state": initial_state,  # 16-dim state from data
            }
    
    def step(self, actions, test_mode=False):
        """Execute one step in the environment."""
        if self.debug:
            logging.debug("".center(80, "-"))
            logging.debug("episode={}, t={}".format(self._episode_count, self._episode_steps).center(80, "-"))
        
        actions_int = [int(a) for a in actions]
        self.last_action = np.eye(self.n_actions)[np.array(actions_int)]
        
        self._total_steps += 1
        self._episode_steps += 1
        
        # Update units and get rewards
        rewards = self.update_units(actions_int, test_mode=test_mode)
        
        terminated = False
        info = {}
        
        # Track budget ratios
        for i in range(self.n_agents):
            info[f"remain_budget_ratio{i}"] = (
                self.agents[i]["remain_budget"] / self.agents[i]["initial_budget"]
                if self.agents[i]["initial_budget"] > 0 else 0
            )
        
        if self._episode_steps >= self.episode_limit:
            terminated = True
            for i in range(self.n_agents):
                info[f"n_wins{i}"] = self.agents[i]["n_wins"]
                info[f"total_conversions{i}"] = self.agents[i]["total_conversions"]
                info[f"avg_cpa{i}"] = (
                    self.agents[i]["total_cost"] / self.agents[i]["total_conversions"]
                    if self.agents[i]["total_conversions"] > 0 else 0
                )
        
        return rewards, terminated, info
    
    def update_units(self, actions_int, test_mode=False):
        """Update agent states based on actions.
        
        训练模式(test_mode=False): 使用trajectory数据（已有reward，快速）
        测试模式(test_mode=True): 使用真实拍卖（需要test_traffic数据）
        """
        if test_mode and self.enable_real_auction and not self.traffic_data.empty:
            # 测试：用真实拍卖
            return self._update_units_with_real_auction(actions_int, test_mode)
        elif not test_mode or not self.enable_real_auction:
            # 训练或测试(无real auction)：用trajectory数据
            return self._update_units_from_trajectory(actions_int, test_mode)
        else:
            # FAIL FAST: test mode需要traffic data或trajectory data
            raise RuntimeError(
                f"❌ Test mode enabled but no data available!\n"
                f"   enable_real_auction={self.enable_real_auction}\n"
                f"   traffic_data.empty={self.traffic_data.empty}\n"
                f"   test_trajectory={self.test_trajectory}\n"
                f"   Either:\n"
                f"   1. Provide test_traffic for real auction (enable_real_auction=True)\n"
                f"   2. Provide test_trajectory with state/next_state columns\n"
            )
    
    def _update_units_with_real_auction(self, actions_int, test_mode=False):
        """Update using REAL AUCTION execution."""
        # Get current timestep traffic data
        current_traffic = self._get_current_timestep_traffic(test_mode)
        
        if current_traffic is None or len(current_traffic) == 0:
            logging.warning(f"No traffic data for timestep {self._episode_steps}")
            return self._update_units_from_trajectory(actions_int, test_mode)
        
        # Step 1: Convert actions to bid factors
        bid_factors = np.array([self.auc_action[a] for a in actions_int])
        
        # Step 2: Compute personalized bids
        bids_dict = self._compute_personalized_bids(bid_factors, current_traffic)
        
        # Step 3: Run GSP auction
        auction_results = self._run_gsp_auction(current_traffic, bids_dict)
        
        # Step 4: Calculate rewards from auction results
        rewards = self._compute_rewards_from_auction(auction_results, actions_int, test_mode)
        
        return rewards
    
    def _get_current_timestep_traffic(self, test_mode=False):
        """Get traffic data for current timestep."""
        # Determine current period
        periods = sorted(self.traffic_data['deliveryPeriodIndex'].unique())
        if test_mode:
            period_idx = periods[self.cur_episode_test - 1] if self.cur_episode_test > 0 and self.cur_episode_test <= len(periods) else periods[0]
        else:
            period_idx = periods[self.cur_episode_train - 1] if self.cur_episode_train > 0 and self.cur_episode_train <= len(periods) else periods[0]
        
        # Filter traffic for current period and timestep
        current_traffic = self.traffic_data[
            (self.traffic_data['deliveryPeriodIndex'] == period_idx) &
            (self.traffic_data['timeStepIndex'] == self._episode_steps)
        ].copy()
        
        return current_traffic
    
    def _compute_personalized_bids(self, bid_factors, current_traffic):
        """Compute personalized bids: bid = bid_factor * pValue."""
        bids_dict = {}
        
        for group_id in range(self.n_agents):
            group_advertisers = self.agents[group_id]["advertisers"]
            group_bid_factor = bid_factors[group_id]
            
            # Get traffic for this group
            group_mask = current_traffic['advertiserNumber'].isin(group_advertisers)
            group_traffic = current_traffic[group_mask]
            
            for _, row in group_traffic.iterrows():
                adv_num = int(row['advertiserNumber'])
                pv_idx = int(row['pvIndex'])
                pv_value = float(row['pValue'])
                
                bid = group_bid_factor * pv_value * self.action_mapping
                
                if adv_num not in bids_dict:
                    bids_dict[adv_num] = {}
                bids_dict[adv_num][pv_idx] = bid
        
        return bids_dict
    
    def _run_gsp_auction(self, current_traffic, bids_dict):
        """Run GSP auction using BiddingEnv."""
        if self.auction_env is None:
            logging.warning("Auction engine not available")
            return {}
        
        # Prepare data
        unique_pvs = sorted(current_traffic['pvIndex'].unique())
        n_pvs = len(unique_pvs)
        n_advertisers = 48
        
        bids = np.zeros((n_pvs, n_advertisers))
        pv_values = np.zeros((n_pvs, n_advertisers))
        pv_sigmas = np.zeros((n_pvs, n_advertisers))
        
        pv_to_idx = {pv: idx for idx, pv in enumerate(unique_pvs)}
        
        for _, row in current_traffic.iterrows():
            pv_idx = pv_to_idx[int(row['pvIndex'])]
            adv_num = int(row['advertiserNumber'])
            
            if adv_num in bids_dict and int(row['pvIndex']) in bids_dict[adv_num]:
                bids[pv_idx, adv_num] = bids_dict[adv_num][int(row['pvIndex'])]
            
            pv_values[pv_idx, adv_num] = float(row['pValue'])
            if 'pValueSigma' in row:
                pv_sigmas[pv_idx, adv_num] = float(row['pValueSigma'])
        
        # Run auction
        try:
            # Output shapes: (n_advertisers, n_pvs) after .T in simulate_ad_bidding
            xi, slot, cost, isExposed, conversionAction, leastWinningCost, market_prices = \
                self.auction_env.simulate_ad_bidding(pv_values, pv_sigmas, bids)
            
            # logging.debug(f"Auction outputs - xi: {xi.shape}, isExposed: {isExposed.shape}, pv_values: {pv_values.shape}")  # 注释掉，影响性能
            
            # Aggregate by advertiser
            # Note: After .T in simulate_ad_bidding, shapes are (n_advertisers, n_pvs)
            auction_results = {}
            for adv_num in range(n_advertisers):
                # isExposed shape: (n_advertisers, n_pvs) = (48, n_pvs)
                # pv_values shape: (n_pvs, n_advertisers) = (n_pvs, 48)
                # cost shape: (n_advertisers, n_pvs) = (48, n_pvs)
                # Need to align them for multiplication
                adv_pvalues = pv_values[:, adv_num]  # (n_pvs,)
                adv_exposed = isExposed[adv_num, :]   # (n_pvs,)
                adv_cost = cost[adv_num, :]           # (n_pvs,)
                
                auction_results[adv_num] = {
                    'cost': (adv_cost * adv_exposed).sum(),  # ✓ 修复：只计算中标(isExposed=1)的cost
                    'conversions': conversionAction[adv_num, :].sum(),
                    'exposed': isExposed[adv_num, :].sum(),
                    'pvalue': (adv_pvalues * adv_exposed).sum()  # ✓ 只计算中标(isExposed=1)的pValue
                }
            
            return auction_results
            
        except Exception as e:
            logging.error(f"Auction simulation failed: {e}")
            logging.error(f"Data shapes - pv_values: {pv_values.shape}, pv_sigmas: {pv_sigmas.shape}, bids: {bids.shape}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _compute_rewards_from_auction(self, auction_results, actions_int, test_mode=False):
        """Calculate rewards from auction results."""
        train_rewards = np.zeros(self.n_agents)
        eval_rewards = np.zeros(self.n_agents)
        platform_reward = 0.0
        
        for group_id in range(self.n_agents):
            group_advertisers = self.agents[group_id]["advertisers"]
            
            # Aggregate auction results
            group_conversions = 0
            group_cost = 0
            group_pvalue = 0
            
            for adv_num in group_advertisers:
                if adv_num in auction_results:
                    group_conversions += auction_results[adv_num]['conversions']
                    group_cost += auction_results[adv_num]['cost']
                    group_pvalue += auction_results[adv_num]['pvalue']
            
            # Eval reward: total pValue
            eval_rewards[group_id] = group_pvalue
            
            # Train reward: normalized
            train_rewards[group_id] = group_pvalue / len(group_advertisers) if len(group_advertisers) > 0 else 0
            
            # Platform reward
            platform_reward += group_cost
            
            # Update agent stats
            self.agents[group_id]["total_conversions"] += group_conversions
            self.agents[group_id]["total_cost"] += group_cost
            # 🔧 扣减预算
            self.agents[group_id]["remain_budget"] -= group_cost
            self.agents[group_id]["remain_budget"] = max(0, self.agents[group_id]["remain_budget"])
            self.agents[group_id]["last_bid"] = self.auc_action[actions_int[group_id]]
            self.agents[group_id]["n_wins"] += int(auction_results[group_advertisers[0]]['exposed']) if group_advertisers and group_advertisers[0] in auction_results else 0
            self.agents[group_id]["last_win_rate"] = (
                self.agents[group_id]["n_wins"] / ((self._episode_steps + 1) * len(group_advertisers))
                if len(group_advertisers) > 0 else 0
            )
            
            # 🔧 Construct 16-dim state with REAL traffic and historical data
            # Match ReasoningBank's trajectory_converter.convert_traffic_to_state() format
            budget_ratio = (self.agents[group_id]["remain_budget"] / 
                          self.agents[group_id]["initial_budget"])
            time_progress = 1 - (self._episode_steps + 1) / self.episode_limit
            
            # Get historical metrics from tracking
            hist = self.group_history[group_id]
            
            # 🔧 Extract current traffic features for this group
            group_advertisers = self.agents[group_id]["advertisers"]
            current_traffic = self._get_current_timestep_traffic(test_mode)  # Get current traffic
            
            if not current_traffic.empty:
                group_mask = current_traffic['advertiserNumber'].isin(group_advertisers)
                group_traffic = current_traffic[group_mask]
                
                current_pValue = group_traffic['pValue'].mean() if len(group_traffic) > 0 else 0.0
                current_volume = len(group_traffic)
            else:
                current_pValue = 0.0
                current_volume = 0
            
            # Update and get historical volumes
            hist["timestep_volumes"].append(current_volume)
            historical_volume = sum(hist["timestep_volumes"])
            last_3_volumes = sum(hist["timestep_volumes"][-3:]) if len(hist["timestep_volumes"]) >= 3 else sum(hist["timestep_volumes"])
            
            # Update historical metrics from current auction results
            current_bid = self.agents[group_id]["last_bid"]
            hist["avg_bid"].append(current_bid)
            hist["avg_pValue"].append(group_pvalue / len(group_advertisers) if len(group_advertisers) > 0 else 0)
            hist["avg_leastWinningCost"].append(group_cost / len(group_advertisers) if len(group_advertisers) > 0 else 0)
            hist["avg_conversionAction"].append(group_conversions / current_volume if current_volume > 0 else 0)
            hist["avg_xi"].append(0.0)  # xi不在当前数据中
            
            # Construct 16-dim state matching ReasoningBank format
            constructed_state = [
                time_progress,                                                      # 0: timeleft
                budget_ratio,                                                       # 1: bgtleft
                np.mean(hist["avg_bid"]) if hist["avg_bid"] else 0.0,            # 2: avg_bid
                np.mean(hist["avg_bid"][-3:]) if hist["avg_bid"] else 0.0,       # 3: avg_bid_last3
                np.mean(hist["avg_leastWinningCost"]) if hist["avg_leastWinningCost"] else 0.0,  # 4: avg_leastWinningCost
                np.mean(hist["avg_pValue"]) if hist["avg_pValue"] else 0.0,      # 5: avg_pValue
                np.mean(hist["avg_conversionAction"]) if hist["avg_conversionAction"] else 0.0,  # 6: avg_conversionAction
                np.mean(hist["avg_xi"]) if hist["avg_xi"] else 0.0,              # 7: avg_xi
                np.mean(hist["avg_leastWinningCost"][-3:]) if hist["avg_leastWinningCost"] else 0.0,  # 8: avg_leastWinningCost_last3
                np.mean(hist["avg_pValue"][-3:]) if hist["avg_pValue"] else 0.0,  # 9: avg_pValue_last3
                np.mean(hist["avg_conversionAction"][-3:]) if hist["avg_conversionAction"] else 0.0,  # 10: avg_conversionAction_last3
                np.mean(hist["avg_xi"][-3:]) if hist["avg_xi"] else 0.0,         # 11: avg_xi_last3
                current_pValue,                                                    # 12: current_pValue (from traffic)
                float(current_volume),                                             # 13: current_volume (from traffic)
                float(last_3_volumes),                                             # 14: last_3_volumes
                float(historical_volume),                                          # 15: historical_volume
            ]
            
            self.agents[group_id]["current_state"] = constructed_state
        
        # Apply cooperative scaling if needed
        if self.coop != 0:
            joint_action = [self.auc_action[x] for x in actions_int]
            train_rewards = softmax(np.array(joint_action), axis=0, temp=self.coop) * train_rewards.sum()
        
        # Apply reward scaling (CRITICAL: must scale all rewards!)
        if self.reward_scale:
            train_rewards = train_rewards / self.reward_scale_rate
            eval_rewards = eval_rewards / self.reward_scale_rate
            platform_reward = platform_reward / self.reward_scale_rate
        
        rewards = np.concatenate([train_rewards, eval_rewards, [platform_reward]])
        
        if self.debug:
            logging.debug(
                "REAL AUCTION - tr0: {:.3f}, tr1: {:.3f}, tr2: {:.3f}, r0: {:.3f}, r1: {:.3f}, r2: {:.3f}, r_plat: {:.3f}".format(
                    rewards[0], rewards[1], rewards[2],
                    rewards[3], rewards[4], rewards[5],
                    rewards[6]))
        
        return rewards
    
    def _update_units_from_trajectory(self, actions_int, test_mode=False):
        """
        Training with aggregated pValue (like GAVE approach).
        Uses model's action to compute bid, simulates auction with aggregated pValue.
        """
        # Get current timestep data
        timestep_data = self.current_episode_data[
            self.current_episode_data['timeStepIndex'] == self._episode_steps
        ]
        
        # Initialize rewards
        # Format: [train_reward_0, train_reward_1, train_reward_2, 
        #          eval_reward_0, eval_reward_1, eval_reward_2, platform_reward]
        train_rewards = np.zeros(self.n_agents)
        eval_rewards = np.zeros(self.n_agents)
        platform_reward = 0.0
        
        # Process each group
        for group_id in range(self.n_agents):
            advertisers = self.agents[group_id]["advertisers"]
            
            # Get data for advertisers in this group
            group_data = timestep_data[timestep_data['advertiserNumber'].isin(advertisers)]
            
            if len(group_data) == 0:
                continue
            
            # ========================================================================
            # 🎯 NEW: Use model's action to compute bid with aggregated pValue
            # ========================================================================
            
            # Get model's action (discrete action index -> continuous bid multiplier)
            model_action = self.auc_action[actions_int[group_id]]  # 0.0 to 1.0
            
            # Extract aggregated pValue from current_state
            # state[12] = avg_pValue (like GAVE's approach)
            current_state = self.agents[group_id]["current_state"]
            avg_pvalue = current_state[12] if len(current_state) > 12 else 0.001
            
            # Prevent division by zero
            if avg_pvalue <= 0:
                avg_pvalue = 0.001
                
            # Get traffic volume from state[13]
            traffic_volume = current_state[13] if len(current_state) > 13 else 1.0
            if traffic_volume <= 0:
                traffic_volume = 1.0
            
            # Compute bid using aggregated pValue
            # bid = model_action * avg_pvalue * action_mapping
            # This gives the bid per impression (in the same scale as pValue)
            bid_per_impression = model_action * avg_pvalue * self.action_mapping
            
            # ========================================================================
            # 🎯 Simulate auction with aggregated approach (参考Cankao/maab的GSP拍卖)
            # ========================================================================
            
            # 关键改进1：从trajectory数据获取历史信息进行更精确估算
            # 而不是瞎猜市场价格
            
            # 计算历史平均中标率（用于估算市场竞争情况）
            # state包含历史统计信息，可以用来更好地估算市场
            historical_avg_bid = current_state[2] if len(current_state) > 2 else avg_pvalue
            historical_avg_cost = current_state[4] if len(current_state) > 4 else avg_pvalue * 0.5
            
            # 市场价格估算（基于历史cost，比瞎猜0.5要好）
            # 如果没有历史信息，使用合理的默认值
            if historical_avg_cost > 0:
                avg_market_price = historical_avg_cost
            else:
                avg_market_price = avg_pvalue * 0.7  # 更合理的默认值（GSP拍卖通常70%左右）
            
            # 关键改进2：使用更真实的拍卖模拟（参考Cankao/maab的rankscore机制）
            # 计算竞争强度（其他agent的可能出价）
            # 简化版：假设其他agents也会基于pValue出价
            competition_factor = 1.0  # 可以从历史数据学习
            
            # Win probability基于bid与市场的关系
            # sigmoid函数保证梯度平滑（利于RL学习）
            price_ratio = bid_per_impression / (avg_market_price + 1e-8)
            win_probability = 1.0 / (1.0 + np.exp(-5.0 * (price_ratio - 1.0)))
            
            # Estimate wins based on traffic volume and win probability
            estimated_wins = traffic_volume * win_probability
            
            # 关键改进3：Cost计算（GSP二价拍卖）
            # 赢家支付第二高价（市场价格），而不是自己的bid
            cost_per_win = avg_market_price
            group_cost = estimated_wins * cost_per_win
            
            # 关键改进4：Reward计算（考虑转化率）
            # 不是每次win都转化，需要考虑转化概率
            # 从state提取转化相关信息
            historical_conversion_rate = current_state[6] if len(current_state) > 6 else 0.01
            if historical_conversion_rate <= 0 or historical_conversion_rate > 1:
                historical_conversion_rate = 0.01  # 合理的默认转化率
            
            # Expected conversions = wins * conversion_rate
            expected_conversions = estimated_wins * historical_conversion_rate
            
            # Reward = conversions (符合训练数据中reward的定义)
            group_conversions = expected_conversions
            group_reward_continuous = expected_conversions * avg_pvalue  # 可选：乘以pValue作为价值
            
            # ========================================================================
            # 🎯 Update budget and state
            # ========================================================================
            
            # Update remaining budget
            remaining_budget = self.agents[group_id]["remain_budget"]
            
            # Enforce budget constraint: if cost > remaining_budget, scale down
            if group_cost > remaining_budget:
                # Scale down wins and cost proportionally
                scale_factor = remaining_budget / (group_cost + 1e-10)
                estimated_wins *= scale_factor
                group_cost = remaining_budget
                group_conversions *= scale_factor
                group_reward_continuous *= scale_factor
            
            # Update remaining budget
            self.agents[group_id]["remain_budget"] -= group_cost
            
            # Compute new state for next timestep
            initial_budget = self.agents[group_id]["initial_budget"]
            new_budget_ratio = self.agents[group_id]["remain_budget"] / initial_budget
            
            # Update state: keep most dimensions, update time and budget
            new_state = current_state.copy()
            new_state[0] = 1 - (self._episode_steps + 1) / self.episode_limit  # time_left
            new_state[1] = new_budget_ratio  # budget_ratio
            
            # TODO: Ideally update state[2-11] with historical statistics
            # For now, we keep them as-is for simplicity
            # GAVE does this by maintaining avg_bid_all, avg_pValue_last_3, etc.
            
            self.agents[group_id]["current_state"] = new_state
            
            # ========================================================================
            # 🎯 Fallback: Read next_state from trajectory for missing features
            # ========================================================================
            # While we compute reward from model action, we still need next_state
            # for state features (avg_pValue_last_3, etc.) that we don't compute yet
            group_next_states = []
            
            if 'state' in group_data.columns and 'next_state' in group_data.columns:
                for adv_num in advertisers:
                    adv_data = timestep_data[timestep_data['advertiserNumber'] == adv_num]
                    if len(adv_data) > 0:
                        try:
                            next_state_val = adv_data['next_state'].iloc[0]
                            if not pd.isna(next_state_val):
                                next_state = ast.literal_eval(str(next_state_val))
                                group_next_states.append(list(next_state))
                        except Exception as e:
                            logging.warning(f"Failed to parse next_state for advertiser {adv_num}: {e}")
            
            # If we have next_state from trajectory, use its rich features (state[2-15])
            # but keep our computed time and budget (state[0-1])
            if group_next_states:
                traj_next_state = np.mean(group_next_states, axis=0).tolist()
                # Override with our computed values
                new_state[0] = 1 - (self._episode_steps + 1) / self.episode_limit
                new_state[1] = new_budget_ratio
                # Use trajectory's historical statistics for state[2-11]
                for i in range(2, min(len(traj_next_state), len(new_state))):
                    new_state[i] = traj_next_state[i]
                self.agents[group_id]["current_state"] = new_state
            
            # ========================================================================
            # 🎯 END: Aggregated pValue simulation
            # ========================================================================
            
            # Update group stats
            self.agents[group_id]["total_conversions"] += group_conversions
            self.agents[group_id]["total_cost"] += group_cost
            self.agents[group_id]["n_wins"] += int(estimated_wins)
            
            # Set rewards
            # Eval reward: continuous reward (pValue-weighted)
            eval_rewards[group_id] = group_reward_continuous
            
            # Train reward: normalized by number of advertisers
            train_rewards[group_id] = group_reward_continuous / len(advertisers) if len(advertisers) > 0 else 0
            
            # Platform reward: sum of all
            platform_reward += group_cost
            
            # Update last bid and win rate
            self.agents[group_id]["last_bid"] = self.auc_action[actions_int[group_id]]
            self.agents[group_id]["last_win_rate"] = self.agents[group_id]["n_wins"] / (self._episode_steps + 1)
        
        # Apply cooperative scaling to train rewards if needed
        if self.coop != 0:
            joint_action = [self.auc_action[x] for x in actions_int]
            train_rewards = softmax(np.array(joint_action), axis=0, temp=self.coop) * train_rewards.sum()
        
        # Apply reward scaling (CRITICAL: must match real auction mode!)
        if self.reward_scale:
            train_rewards = train_rewards / self.reward_scale_rate
            eval_rewards = eval_rewards / self.reward_scale_rate
            platform_reward = platform_reward / self.reward_scale_rate
        
        # Concatenate: [train_rewards(3), eval_rewards(3), platform_reward(1)] = 7 values
        rewards = np.concatenate((train_rewards, eval_rewards, [platform_reward]), axis=0)
        
        if self.debug:
            logging.debug(
                "🎯 [REAL RL Training] "
                "tr0: {:.3f}, tr1: {:.3f}, tr2: {:.3f}, r0: {:.3f}, r1: {:.3f}, r2: {:.3f}, r_plat: {:.3f}".format(
                    rewards[0], rewards[1], rewards[2],
                    rewards[3], rewards[4], rewards[5],
                    rewards[6]))
        
        # Log model action usage (every 10 steps)
        if self._episode_steps % 10 == 0:
            logging.info(
                f"✓ Step {self._episode_steps}: Using model actions [" +
                ", ".join([f"{self.auc_action[actions_int[i]]:.3f}" for i in range(self.n_agents)]) +
                f"], computed rewards = {rewards[:3]}"
            )
        
        return rewards
    
    def get_obs(self):
        """Get observations for all agents."""
        agents_obs = [self.get_obs_agent(i) for i in range(self.n_agents)]
        return agents_obs
    
    def get_obs_agent(self, agent_id):
        """Get observation for a specific agent."""
        unit = self.agents[agent_id]
        
        # current_state MUST exist - fail fast if it doesn't
        if "current_state" not in unit or unit["current_state"] is None:
            raise RuntimeError(
                f"❌ Agent {agent_id} has no current_state! This should never happen.\n"
                f"   Possible causes:\n"
                f"   1. init_units() failed to load trajectory data\n"
                f"   2. update_units() failed to construct state after action\n"
                f"   3. Data files missing state/next_state columns\n"
                f"   Check:\n"
                f"   - trajectory files have 'state' column\n"
                f"   - init_units() successfully loaded initial state\n"
                f"   - _update_units_with_real_auction() or _update_units_from_trajectory() updated state\n"
            )
        
        # Use the full 16-dim state
        agent_obs = np.array(unit["current_state"], dtype=np.float32)
        
        if self.debug:
            logging.debug("Obs Agent: {}".format(agent_id).center(60, "-"))
            if len(agent_obs) >= 3:
                logging.debug("obs shape: {}, obs_0: {:.3f}, obs_1: {:.3f}, obs_2: {:.3f}".format(
                    agent_obs.shape, agent_obs[0], agent_obs[1], agent_obs[2]
                ))
        
        return agent_obs.astype(np.float32)
    
    def get_obs_size(self):
        """Get the size of observations."""
        # Use 16-dim state size to match trajectory data
        # This includes: [time, budget, hist_win_rate, hist_cpa, hist_ctr, ..., traffic_features]
        return 16
    
    def get_state(self):
        """Get global state."""
        obs_concat = np.concatenate(self.get_obs(), axis=0).astype(np.float32)
        return obs_concat
    
    def get_state_size(self):
        """Get the size of the state."""
        return self.get_obs_size() * self.n_agents
    
    def get_avail_actions(self):
        """Get available actions for all agents."""
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)
        return avail_actions
    
    def get_avail_agent_actions(self, agent_id):
        """Get available actions for a specific agent."""
        unit = self.agents[agent_id]
        avail_actions = [1] * self.n_actions
        
        # Disable high bid actions if budget is low
        for idx, action in enumerate(self.auc_action):
            if idx == 0:
                continue
            if unit["remain_budget"] <= 0:
                avail_actions[idx] = 0
        
        return avail_actions
    
    def get_total_actions(self):
        """Get total number of actions."""
        return self.n_actions
    
    def get_env_info(self):
        """Get environment information."""
        env_info = {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
            "auc_action": self.auc_action,
        }
        return env_info
    
    def get_stats(self):
        """Get statistics."""
        stats = {}
        return stats
    
    def close(self):
        """Close the environment."""
        logging.info("Environment closed")
