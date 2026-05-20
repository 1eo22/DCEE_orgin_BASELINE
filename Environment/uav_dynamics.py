import numpy as np
from .env_config import UAVConfig

class UAV:
    """
    模拟无人机 (UAV) 的物理运动模型
    对应论文 Table 2 的操作参数与运动描述
    """
    def __init__(self, config: UAVConfig, bounds: dict = None):
        self.config = config
        self.pos = np.array(config.start_pos, dtype=float)  # 当前位置 [x, y, z]
        self.velocity = config.velocity                      # 飞行速度
        self.step_size = config.step_size                    # 决策位移步长
        self.trajectory = [self.pos.copy()]                  # 用于记录飞行轨迹
        
        # 边界限制 [x_min, x_max, y_min, y_max, z_min, z_max]
        self.bounds = bounds
        
    def move(self, action_idx: int):
        """
        执行运动动作
        
        参数:
        action_idx: int, 动作索引 (0-7)，对应 8 个飞行方向
        
        返回:
        np.ndarray, 移动后的新位置
        """
        # 1. 获取对应的飞行角度 (弧度)
        angle = self.config.action_directions[action_idx]
        
        # 2. 计算位移增量 (线性运动模型)
        # 根据步长 step_size 在 xy 平面上移动
        dx = self.step_size * np.cos(angle)
        dy = self.step_size * np.sin(angle)
        dz = 0.0  # 假设在固定高度平面内移动，或者根据需要调整高度。目前的动作空间只考虑 xy 平面，所以 dz 为 0。
        
        delta_pos = np.array([dx, dy, dz])
        
        # 3. 更新位置
        self.pos += delta_pos
        
        # 4. 边界检查与修正 (防止飞出搜索区域)
        if self.bounds:
            self.pos[0] = np.clip(self.pos[0], self.bounds['x_min'], self.bounds['x_max'])
            self.pos[1] = np.clip(self.pos[1], self.bounds['y_min'], self.bounds['y_max'])
            self.pos[2] = np.clip(self.pos[2], self.bounds['z_min'], self.bounds['z_max'])
        
        # 5. 记录轨迹
        self.trajectory.append(self.pos.copy())
        
        return self.pos

    def get_position(self):
        """获取当前位置"""
        return self.pos.copy()

    def reset(self):
        """重置 UAV 状态"""
        self.pos = np.array(self.config.start_pos, dtype=float)
        self.trajectory = [self.pos.copy()]
        return self.pos

if __name__ == "__main__":
    # 简单测试逻辑
    config = UAVConfig()
    uav = UAV(config)
    print(f"起始位置: {uav.get_position()}")
    
    # 向 0 度方向移动一步
    new_pos = uav.move(0)
    print(f"向0度方向移动后的位置: {new_pos}")
    
    # 向 90 度方向移动一步
    new_pos = uav.move(2) # 0, 45, 90... 所以索引 2 是 90 度
    print(f"向90度方向移动后的位置: {new_pos}")
