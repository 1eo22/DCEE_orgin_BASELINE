import numpy as np
from .env_config import EnvConfig, UAVConfig
from .uav_dynamics import UAV
from .sensor import Sensor
from .isotropic_plume_model import calculate_concentration

class Environment:
    """
    环境主控类 (World)，整合 UAV、传感器和物理模型
    负责执行仿真步进并管理 Ground Truth 状态
    """
    def __init__(self, env_cfg: EnvConfig = None, uav_cfg: UAVConfig = None):
        # 如果未提供配置，则使用默认配置
        self.env_cfg = env_cfg if env_cfg else EnvConfig()
        self.uav_cfg = uav_cfg if uav_cfg else UAVConfig()
        
        # 提取边界信息
        bounds = {
            'x_min': self.env_cfg.x_min, 'x_max': self.env_cfg.x_max,
            'y_min': self.env_cfg.y_min, 'y_max': self.env_cfg.y_max,
            'z_min': self.env_cfg.z_min, 'z_max': self.env_cfg.z_max
        }
        
        # 初始化 UAV 物理实体
        self.uav = UAV(self.uav_cfg, bounds=bounds)
        
        # 初始化传感器
        self.sensor = Sensor(
            threshold=self.uav_cfg.sensor_threshold,
            noise_std_v=self.uav_cfg.sensor_noise_std_v,
            noise_std_v_bar=self.uav_cfg.sensor_noise_std_v_bar,
            prob_intermittency=self.uav_cfg.sensor_prob_intermittency
        )
        
        # 仿真内部状态记录
        self.current_step = 0
        self.current_time = 0.0
        self.done = False

        # 动态真值状态
        self.true_source_pos = np.array(self.env_cfg.source_pos, dtype=float)
        self.true_wind_dir = float(self.env_cfg.phi_s_true)
        self._update_dynamic_truth(sim_time=0.0)

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """将角度归一化到 [-pi, pi]。"""
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def _source_position_at_time(self, sim_time: float) -> np.ndarray:
        """
        根据当前仿真时刻计算源点位置。
        """
        if not self.env_cfg.enable_source_motion:
            return np.array(self.env_cfg.source_pos, dtype=float)

        start_pos = np.array(self.env_cfg.source_start_pos, dtype=float)
        end_pos = np.array(self.env_cfg.source_end_pos, dtype=float)

        if sim_time < self.env_cfg.source_start_time:
            return start_pos

        move_vec = end_pos - start_pos
        path_len = np.linalg.norm(move_vec)
        if path_len < 1e-12:
            return end_pos

        traveled = max(0.0, self.env_cfg.source_speed) * (sim_time - self.env_cfg.source_start_time)
        alpha = min(traveled / path_len, 1.0)
        return start_pos + alpha * move_vec

    def _wind_direction_at_time(self, sim_time: float) -> float:
        """
        根据当前仿真时刻计算风向角。
        """
        if not self.env_cfg.enable_wind_dir_rotation:
            return float(self.env_cfg.phi_s_true)

        start_angle = float(self.env_cfg.wind_dir_start_angle)
        end_angle = float(self.env_cfg.wind_dir_end_angle)

        if sim_time < self.env_cfg.wind_dir_start_time:
            return self._normalize_angle(start_angle)

        rot_dir = str(self.env_cfg.wind_dir_rotation_direction).lower().strip()
        if rot_dir == "ccw":
            delta = (end_angle - start_angle) % (2 * np.pi)
        elif rot_dir == "cw":
            delta = -((start_angle - end_angle) % (2 * np.pi))
        else:
            # auto: 走最短角路径
            delta = float(np.arctan2(np.sin(end_angle - start_angle), np.cos(end_angle - start_angle)))

        if abs(delta) < 1e-12:
            return self._normalize_angle(start_angle)

        elapsed = sim_time - self.env_cfg.wind_dir_start_time
        max_turn = max(0.0, self.env_cfg.wind_dir_angular_speed) * elapsed
        turned = min(abs(delta), max_turn)
        angle = start_angle + np.sign(delta) * turned
        return self._normalize_angle(angle)

    def _update_dynamic_truth(self, sim_time: float):
        """
        刷新动态真值，并同步到 env_cfg 兼容字段。
        """
        self.current_time = float(sim_time)
        self.true_source_pos = self._source_position_at_time(self.current_time)
        self.true_wind_dir = self._wind_direction_at_time(self.current_time)

        # 同步兼容字段，便于外部模块直接读取 env_cfg 的“当前真值”。
        self.env_cfg.source_pos = self.true_source_pos.copy()
        self.env_cfg.phi_s_true = float(self.true_wind_dir)

    def reset(self):
        """
        重置仿真环境
        """
        self.uav.reset()
        self.current_step = 0
        self.current_time = 0.0
        self.done = False
        self._update_dynamic_truth(sim_time=0.0)
        return self.uav.get_position()

    def step(self, action_idx: int):
        """
        执行一个仿真时间步
        
        参数:
        action_idx: int, 决策动作索引 (0-7)
        
        返回:
        tuple: (next_position, measurement, done, info)
        """
        if self.done:
            return self.uav.get_position(), 0.0, True, {
                "msg": "Simulation already finished",
                "step": self.current_step,
                "sim_time": self.current_time,
                "true_source_pos": self.true_source_pos.copy(),
                "true_wind_dir": self.true_wind_dir
            }

        # 1. 执行物理运动 (UAV Dynamics)
        next_pos = self.uav.move(action_idx)

        # 2. 更新时间并刷新动态真值
        sim_time = (self.current_step + 1) * self.env_cfg.dt
        self._update_dynamic_truth(sim_time=sim_time)
        
        # 3. 计算该位置的真实浓度 (Ground Truth 物理模型)
        true_c = calculate_concentration(
            pos=next_pos,
            source_pos=self.true_source_pos,
            qs=self.env_cfg.qs_true,
            us=self.env_cfg.us_true,
            phi_s=self.true_wind_dir,
            zeta1=self.env_cfg.zeta1_true,
            zeta2=self.env_cfg.zeta2_true
        )
        
        # 4. 传感器根据真实浓度生成观测读数 (Sensor Model)
        measurement = self.sensor.read(true_c)
        
        # 5. 更新仿真时钟并判断是否结束
        self.current_step += 1
        
        # 检查是否超出飞行预算 (900s)
        if self.current_step >= self.env_cfg.max_steps:
            self.done = True
            
        # 检查是否成功定位到源头 (判定条件：水平距离源头小于一个步长)
        # 考虑到 UAV 在固定高度飞行，而源在地面或不同高度，这里使用 2D 距离判定成功
        dist_to_source_2d = np.linalg.norm(next_pos[:2] - self.true_source_pos[:2])
        success = False
        if dist_to_source_2d < self.uav_cfg.step_size:
            self.done = True
            success = True

        # 封装详细信息
        info = {
            "step": self.current_step,
            "sim_time": self.current_time,
            "true_concentration": true_c,
            "dist_to_source": dist_to_source_2d,
            "success": success,
            "true_source_pos": self.true_source_pos.copy(),
            "true_wind_dir": self.true_wind_dir
        }
        
        return next_pos, measurement, self.done, info

if __name__ == "__main__":
    # 简单集成测试逻辑
    env = Environment()
    start_pos = env.reset()
    print(f"仿真已重置。UAV 起始位置: {start_pos}")
    
    # 模拟向上方（90度，索引2）连续飞行 5 步
    for i in range(5):
        pos, z, done, info = env.step(2)
        print(f"步数 {info['step']}: 位置={pos}, 观测浓度={z:.4f}, 距源头={info['dist_to_source']:.2f}m")
