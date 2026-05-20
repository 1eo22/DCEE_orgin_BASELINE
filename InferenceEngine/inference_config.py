from dataclasses import dataclass
import numpy as np

@dataclass
class InferenceConfig:
    """
    Inference Engine (粒子滤波) 的配置参数
    对应论文 Table 1 的 "Prior used in algorithms" 列
    这是我们给uav的先验参数, 用于初始化粒子滤波的粒子分布, 也就是最初的猜测。
    """
    # 粒子滤波基础参数
    num_particles: int = 40000           # 粒子总数 (N)
    neff_threshold_ratio: float = 0.5    # 重采样阈值比例 (N_eff / N < 0.5 时触发)
    
    # --- 先验分布参数 (Priors) ---
    
    # 1. 源位置 (Location) - 均匀分布 U(min, max)
    # 范围应与 env_config 中的搜索区域一致
    area_x_range: tuple = (0.0, 120.0)
    area_y_range: tuple = (0.0, 120.0)
    area_z_range: tuple = (0.0, 10.0)
    
    # 2. 释放速率 (Release Rate qs) - Gamma 分布
    # mean = shape * scale 
    qs_prior_shape: float = 2.0
    qs_prior_scale: float = 2000.0
    
    # 3. 风速 (Wind Speed us) - 正态分布 N(mean, std)
    # 故意设定错误的先验：假设风速较慢 (实际为 4.0)
    us_prior_mean: float = 8.0
    us_prior_std: float = np.sqrt(2.0)
    
    # 4. 风向 (Wind Direction phi_s) - 正态分布 N(mean, std)
    # 故意设定错误的先验：假设风从东北吹向西南 (pi/4)，实际为北向南 (pi/2)
    phis_prior_mean: float = np.pi / 4
    phis_prior_std: float = np.sqrt(2.0)
    
    # 5. 扩散系数 (Diffusivity zeta1) - 正态分布 N(1, 2)
    zeta1_prior_mean: float = 10.0
    zeta1_prior_std: float = np.sqrt(2.0)
    
    # 6. 粒子寿命 (Lifetime zeta2) - 正态分布 N(8, 2)
    zeta2_prior_mean: float = 100.0
    zeta2_prior_std: float = np.sqrt(2.0)

    # --- 算法使用的传感器参数 (Algorithm Sensor Params) ---
    # 算法通常使用比真实值更大的噪声标准差，以增强对模型误差的容忍度
    # 调优提示：较大的 sigma (1.5~2.5) 会使似然函数的“山峰”更宽，防止粒子分布过快塌缩
    sensor_threshold: float = 0.1
    sensor_noise_std_v: float = 1.5
    sensor_noise_std_v_bar: float = 0.8
    sensor_prob_intermittency: float = 0.01

    # 状态转移噪声 (用于 predict 步骤，防止粒子塌缩)
    # 优化取值说明：
    # 1. pos (0.3m): 允许粒子在位置上缓慢扩散，防止聚集在单个坐标点。
    # 2. qs (50.0): 释放率量级较大(5000)，需要较大的扰动才能覆盖参数空间。
    # 3. phis (0.05rad): 约 3 度，允许风向估计在探测过程中不断修正。
    process_noise: dict = None

    def __post_init__(self):
        if self.process_noise is None:
            self.process_noise = {
                "pos": 0.3,      
                "qs": 50.0,     
                "us": 0.1,       
                "phis": 0.05,    
                "zeta1": 0.1,
                "zeta2": 1.0
            }
