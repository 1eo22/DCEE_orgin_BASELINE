from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class EnvConfig:
    """
    仿真环境真值参数配置 (Ground Truth)。
    """

    # --- 地图尺寸变量 ---
    # 通过 map_size_xy/map_height 统一控制地图尺度，不再固定 50x50。
    map_size_xy: float = 80.0
    map_height: float = 10.0

    # 搜索区域边界 (可选手动覆写；若为 None 则由 map_size_* 自动生成)
    x_min: float = 0.0
    x_max: Optional[float] = None
    y_min: float = 0.0
    y_max: Optional[float] = None
    z_min: float = 0.0
    z_max: Optional[float] = None

    # --- 气体源真实参数 ---
    # 保留 source_pos 作为静态场景/兼容字段；动态场景下由 world 内部实时更新。
    source_pos: np.ndarray = field(default_factory=lambda: np.array([72.0, 8.0, 1.0]))
    qs_true: float = 5000.0

    # --- 环境真实参数 ---
    us_true: float = 8.0
    phi_s_true: float = -np.pi / 2
    zeta1_true: float = 3.0
    zeta2_true: float = 300.0

    # --- 动态环境 1: 源点移动 ---
    enable_source_motion: bool = True
    source_start_pos: Optional[np.ndarray] = field(default_factory=lambda: np.array([72.0, 8.0, 1.0]))
    source_end_pos: Optional[np.ndarray] = field(default_factory=lambda: np.array([65.0, 60.0, 1.0]))
    source_speed: float = 0.70
    source_start_time: float = 30.0

    # --- 动态环境 2: 风向变化 ---
    enable_wind_dir_rotation: bool = True
    wind_dir_start_angle: Optional[float] = 0.0
    wind_dir_end_angle: Optional[float] = np.pi / 2
    wind_dir_rotation_direction: str = "ccw"  # {"ccw", "cw", "auto"}
    wind_dir_angular_speed: float = np.deg2rad(1.5)
    wind_dir_start_time: float = 40.0

    # 仿真步长与时间
    dt: float = 1.0
    max_steps: int = 900

    def __post_init__(self):
        # 若未显式指定边界，按地图尺寸自动生成边界。
        if self.x_max is None:
            self.x_max = self.x_min + self.map_size_xy
        if self.y_max is None:
            self.y_max = self.y_min + self.map_size_xy
        if self.z_max is None:
            self.z_max = self.z_min + self.map_height

        # 动态配置未提供时，回退到静态真值。
        if self.source_start_pos is None:
            self.source_start_pos = np.array(self.source_pos, dtype=float)
        if self.source_end_pos is None:
            self.source_end_pos = np.array(self.source_start_pos, dtype=float)
        if self.wind_dir_start_angle is None:
            self.wind_dir_start_angle = float(self.phi_s_true)
        if self.wind_dir_end_angle is None:
            self.wind_dir_end_angle = float(self.wind_dir_start_angle)

@dataclass
class UAVConfig:
    """
    UAV 运行参数配置
    对应论文 Table 2
    """
    start_pos: np.ndarray = field(default_factory=lambda: np.array([2.0, 2.0, 1.0]))    # 恢复：回到起始角落
    velocity: float = 2.0                                # 飞行速度 (单位: m/s)
    step_size: float = 2.0                               # 决策步长 (单位: m)
    
    # 传感器参数 (Sensor Parameters)
    sensor_threshold: float = 0.5                        # 传感器检测阈值 (h_thr)
    sensor_noise_std_v: float = 0.1                      # 成功检测时的噪声标准差 (v_k)
    sensor_noise_std_v_bar: float = 0.05                 # 未检测到时的背景噪声标准差 (v_k_bar)
    sensor_prob_intermittency: float = 0.05              # 间歇性漏检概率
    
    # 动作空间: 8个方向 (0, 45, ..., 315 度)
    action_directions: np.ndarray = field(default_factory=lambda: np.linspace(0, 2 * np.pi, 8, endpoint=False))
