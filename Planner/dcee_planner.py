import numpy as np
from typing import Tuple, Dict
from Planner.planner_config import PlannerConfig
from Planner.predictor import Predictor
from Planner.objective_function import ObjectiveFunction
from Environment.env_config import UAVConfig

class DCEEPlanner:
    """
    DCEE Planner
    决策主控类，通过最小化期望代价选择最优动作。
    对应论文 Section VI: STEP 4。
    """
    
    def __init__(self, config: PlannerConfig, uav_config: UAVConfig, predictor: Predictor, obj_func: ObjectiveFunction):
        self.config = config
        self.uav_config = uav_config
        self.predictor = predictor
        self.obj_func = obj_func
        
    def plan(self, particles: Dict[str, np.ndarray], weights: np.ndarray, current_pos: np.ndarray) -> int:
        """
        评估所有候选动作，返回代价最小的动作索引。
        """
        # 1. 性能优化：如果粒子数过多，在规划时进行子采样
        N = len(weights)
        if N > self.config.num_particles_for_planning:
            # 按权重采样索引
            indices = np.random.choice(N, size=self.config.num_particles_for_planning, p=weights, replace=False)
            
            # 构造子采样后的粒子字典
            planning_particles = {key: val[indices] for key, val in particles.items()}
            planning_weights = np.ones(self.config.num_particles_for_planning) / self.config.num_particles_for_planning
        else:
            planning_particles = particles
            planning_weights = weights

        best_action_idx = 0
        min_expected_cost = float('inf')
        
        # 2. 遍历候选动作
        actions = self.uav_config.action_directions
        step_size = self.uav_config.step_size
        
        for idx, angle in enumerate(actions):
            dx = step_size * np.cos(angle)
            dy = step_size * np.sin(angle)
            
            pos_next = current_pos.copy()
            pos_next[0] += dx
            pos_next[1] += dy
            
            # 3. 模拟多个假设测量值 (z_hat)
            z_hats = self.predictor.predict_hypothesised_measurements(
                planning_particles, pos_next, self.config.num_virtual_measurements
            )
            
            # 4. 计算每个假设测量值下的代价
            hypo_costs = []
            for z_hat in z_hats:
                hypo_weights = self.predictor.predict_hypothesised_weights(
                    planning_particles, planning_weights, pos_next, z_hat
                )
                
                cost = self.obj_func.calculate_cost(planning_particles, hypo_weights, pos_next)
                hypo_costs.append(cost)
            
            # 5. 计算期望代价
            expected_cost = self.obj_func.calculate_expected_cost(hypo_costs)
            
            # 6. 更新最优动作
            if expected_cost < min_expected_cost:
                min_expected_cost = expected_cost
                best_action_idx = idx
                
        return best_action_idx

    def get_action_value(self, idx: int) -> float:
        """返回选定动作索引对应的弧度值。"""
        return self.uav_config.action_directions[idx]
