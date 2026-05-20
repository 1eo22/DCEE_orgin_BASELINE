import numpy as np
from typing import Dict

class ObjectiveFunction:
    """
    DCEE Objective Function
    Implementation of J = Exploitation + Exploration.
    """
    
    def __init__(self, exploration_weight: float, exploitation_weight: float):
        self.w_explor = exploration_weight
        self.w_exploit = exploitation_weight

    def calculate_cost(self, particles: Dict[str, np.ndarray], weights: np.ndarray, uav_pos_next: np.ndarray) -> float:
        # 1. 提取源位置
        s_locations = np.stack([particles['sx'], particles['sy'], particles['sz']], axis=1)
        
        # 2. 计算均值 (Exploitation Target)
        s_bar = np.average(s_locations, axis=0, weights=weights)
        
        # 3. 利用项: ||p_next - s_bar||^2
        dist_sq = np.sum((uav_pos_next - s_bar)**2)
        exploitation_term = self.w_exploit * dist_sq
        
        # 4. 探索项: Trace(P)
        diff = s_locations - s_bar
        sq_diff = np.sum(diff**2, axis=1)
        trace_p = np.sum(weights * sq_diff)
        exploration_term = self.w_explor * trace_p
        
        return exploitation_term + exploration_term

    def calculate_expected_cost(self, costs_for_z_hats: list) -> float:
        """
        计算所有假设测量值 (z_hat) 下的成本的期望 (Expected Cost)
        参数:
        costs_for_z_hats: list of float, 每个假设测量值 (z_hat) 对应的成本
        
        返回:
        float, 所有假设测量值 (z_hat) 下成本的期望
        """
        if not costs_for_z_hats:
            return float('inf')
        return float(np.mean(costs_for_z_hats))
