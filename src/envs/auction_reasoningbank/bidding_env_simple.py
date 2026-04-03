"""
Simplified BiddingEnv for MAAB - GSP Auction Implementation
Based on AuctionNet/simul_bidding_env/Environment/BiddingEnv.py
"""

import numpy as np
from scipy.stats import truncnorm


class SimpleBiddingEnv:
    """Simplified bidding environment for GSP auction simulation."""

    def __init__(self, reserve_pv_price=0.01, min_remaining_budget=0.1, n_slots=3):
        self.reserve_pv_price = reserve_pv_price
        self.min_remaining_budget = min_remaining_budget
        self.slot_coefficients = np.array([1, 0.8, 0.6])
        self.NUM_ADVERTISERS = 48
        self.advertiser_trunc_values = [(1, 0.01)] * self.NUM_ADVERTISERS
        self.MAGIC_NUMBER = 1019
        self.NUM_SLOTS = n_slots
        self.DEFAULT_SEED = 1

    def generate_trunc_values(self, advertiser_index: int, time_step_index: int, episode: int):
        """Generates truncation values for a given advertiser and time step.
        
        This method matches AuctionNet's implementation for full compatibility.
        """
        seed = hash((advertiser_index, time_step_index, episode)) + self.MAGIC_NUMBER
        seed = seed & ((1 << 32) - 1)
        rng = np.random.default_rng(seed)
        return seed, rng.random(), rng.random()

    def reset(self, episode: int) -> None:
        """Resets the environment for a new episode.
        
        This method matches AuctionNet's implementation for full compatibility.
        """
        self.advertiser_trunc_values = [
            self.generate_trunc_values(advertiser_index, 0, episode)[1:]
            for advertiser_index in range(self.NUM_ADVERTISERS)
        ]

    def simulate_ad_bidding(self, pv_values, p_value_sigmas, bids):
        """
        Simulates the ad bidding process using GSP auction.
        
        Args:
            pv_values: (n_pv, n_advertisers) array of conversion values
            p_value_sigmas: (n_pv, n_advertisers) array of value uncertainties
            bids: (n_pv, n_advertisers) array of bids
            
        Returns:
            xi: (n_advertisers, n_pv) binary matrix (1 if won)
            slot: (n_advertisers, n_pv) slot numbers (1-3, 0 if not won)
            cost: (n_advertisers, n_pv) cost per PV
            isExposed: (n_advertisers, n_pv) exposure indicator
            conversionAction: (n_advertisers, n_pv) conversion indicator
            leastWinningCost: (n_pv,) least winning cost per PV
            market_prices: (n_pv, NUM_SLOTS) market prices for each slot
        """
        xi, slot, cost = np.zeros_like(pv_values), np.zeros_like(pv_values), np.zeros_like(pv_values)

        sorted_bid_indices, market_prices = self._get_sorted_bids_and_market_prices(bids)
        slot, xi = self._assign_slots_and_xi(sorted_bid_indices, slot, xi)
        cost = self._calculate_cost(slot, market_prices)

        is_exposed = self._calculate_exposure(slot)
        values = self._generate_values_matrix(pv_values, p_value_sigmas)
        conversion_action = self._calculate_conversion_action(values, is_exposed)

        self._handle_unsold_slots(cost, xi, slot, is_exposed, conversion_action, market_prices)

        least_winning_cost = market_prices[:, -1]
        return xi.T, slot.T, cost.T, is_exposed.T, conversion_action.T, least_winning_cost, market_prices

    def _get_sorted_bids_and_market_prices(self, bids):
        """Sorts bids and calculates market prices (GSP)."""
        sorted_bid_indices = np.argsort(-bids, axis=1)[:, :self.NUM_SLOTS]
        sorted_bids = -np.sort(-bids, axis=1)[:, :self.NUM_SLOTS + 1]
        market_prices = sorted_bids[:, 1:self.NUM_SLOTS + 1]
        market_prices[market_prices < self.reserve_pv_price] = self.reserve_pv_price
        return sorted_bid_indices, market_prices

    def _assign_slots_and_xi(self, sorted_bid_indices, slot, xi):
        """Assigns slots and xi values based on sorted bids."""
        values_to_put = np.arange(1, sorted_bid_indices.shape[1] + 1)
        np.put_along_axis(slot, sorted_bid_indices, values_to_put[None, :], axis=1)
        slot = slot.astype(int)
        xi = (slot > 0).astype(int)
        return slot, xi

    def _calculate_cost(self, slot, market_prices):
        """Calculates the cost for each slot (GSP pricing)."""
        rows_indices = np.indices(slot.shape)[0]
        column_indices = slot - 1
        result = market_prices[rows_indices, column_indices]
        result[slot == 0] = 0
        return result

    def _calculate_exposure(self, slot):
        """Calculates exposure values for each slot."""
        is_exposed = self.slot_coefficients[slot - 1]
        is_exposed[slot == 0] = 0
        rng = np.random.default_rng(seed=self.DEFAULT_SEED)
        is_exposed = rng.binomial(n=1, p=np.clip(is_exposed, 0, 1))
        return self._enforce_slot_continuity(is_exposed, slot)

    def _enforce_slot_continuity(self, is_exposed, slot):
        """Ensures continuity rules for slot exposure."""
        is_exposed_0_for_slot_2 = ((slot == 2) & (is_exposed == 0))
        slot_3_positions = slot == 3
        update_positions = (is_exposed_0_for_slot_2.any(axis=1).reshape(-1, 1) & slot_3_positions)
        is_exposed[update_positions] = 0
        return is_exposed

    def _generate_values_matrix(self, pv_values, p_value_sigmas):
        """Generates a matrix of values for each advertiser."""
        num_pv, num_advertisers = pv_values.shape
        value1 = np.array([v[0] for v in self.advertiser_trunc_values]).reshape(1, num_advertisers)
        value2 = np.array([v[1] for v in self.advertiser_trunc_values]).reshape(1, num_advertisers)
        a_standardized = -2 * value1
        b_standardized = 2 * value2
        rng = np.random.default_rng(seed=self.DEFAULT_SEED)
        samples = truncnorm.rvs(a_standardized, b_standardized, loc=pv_values, scale=p_value_sigmas, random_state=rng)
        return samples

    def _calculate_conversion_action(self, values, is_exposed):
        """Calculates conversion actions based on values and exposure."""
        rng = np.random.default_rng(seed=self.DEFAULT_SEED)
        conversion_action = rng.binomial(n=1, p=np.clip(values, 0, 1))
        return conversion_action * is_exposed

    def _handle_unsold_slots(self, cost, xi, slot, is_exposed, conversion_action, market_prices):
        """Handles unsold slots by updating related arrays.
        
        When cost equals reserve_price, it means the second-highest bid is below reserve price,
        indicating insufficient competition. In this case, we treat the slot as unsold.
        
        This matches AuctionNet's unsold logic and aligns with ReasoningBank after modification.
        """
        is_unsold = (cost == self.reserve_pv_price)
        xi[is_unsold] = 0
        slot[is_unsold] = 0
        cost[is_unsold] = 0
        is_exposed[is_unsold] = 0
        conversion_action[is_unsold] = 0
