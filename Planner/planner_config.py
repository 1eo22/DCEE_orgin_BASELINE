from dataclasses import dataclass
import numpy as np

@dataclass
class PlannerConfig:
    """
    DCEE Planner 配置 (算法特定参数)
    基于 DCEE 论文的 Section VI。
    """
    
    # --- MPC / 规划视界 ---
    # 预测步长 (H-step lookahead)
    # H=1 为贪婪搜索，H>1 为递归视界控制 (Receding Horizon Control)
    horizon: int = 1
    
    # --- DCEE 目标函数权重 ---
    # J = ||p - s_bar||^2 + Trace(P)
    # 理论权重为 1:1，此处提供调节接口
    exploration_weight: float = 1.0
    exploitation_weight: float = 1.0

    # --- 虚拟测量采样 (Expected Cost 计算) ---
    # num_virtual_measurements: 每个候选动作模拟的假设测量值数量
    # 用于对未来测量空间进行蒙特卡洛积分
    num_virtual_measurements: int = 10 
    
    # --- 性能优化 ---
    # 用于“虚拟更新”规划的粒子数。
    # 为了保证实时性，规划时可以使用较少粒子（如 500 个）来预演分布演化。
    num_particles_for_planning: int = 1000
