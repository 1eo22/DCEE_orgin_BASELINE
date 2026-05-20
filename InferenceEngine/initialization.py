import numpy as np
from scipy.stats import gamma
from .inference_config import InferenceConfig

def initialize_particles(config: InferenceConfig):
    """
    根据先验分布初始化粒子集合---构建最初的"大脑信念"
    对应论文 Section V.6 和 Algorithm 1 的 "Require: prior samples"
    
    参数:
    config: InferenceConfig, 包含先验分布参数的配置对象
    
    返回:
    dict: 包含所有粒子状态的字典，每个 key 对应一个参数数组 (shape: [num_particles])
    """
    N = config.num_particles
    
    # 1. 初始化源位置 (Location) - 均匀分布 U(min, max)
    sx = np.random.uniform(config.area_x_range[0], config.area_x_range[1], N)
    sy = np.random.uniform(config.area_y_range[0], config.area_y_range[1], N)
    sz = np.random.uniform(config.area_z_range[0], config.area_z_range[1], N)
    
    # 2. 初始化释放速率 (qs) - Gamma 分布
    # scipy.stats.gamma.rvs 使用 shape (a) 和 scale 参数
    qs = gamma.rvs(a=config.qs_prior_shape, scale=config.qs_prior_scale, size=N)
    
    # 3. 初始化风速 (us) - 正态分布
    us = np.random.normal(config.us_prior_mean, config.us_prior_std, size=N)
    
    # 4. 初始化风向 (phis) - 正态分布
    phis = np.random.normal(config.phis_prior_mean, config.phis_prior_std, size=N)
    
    # 5. 初始化扩散参数 (zeta1, zeta2) - 正态分布
    zeta1 = np.random.normal(config.zeta1_prior_mean, config.zeta1_prior_std, size=N)
    zeta2 = np.random.normal(config.zeta2_prior_mean, config.zeta2_prior_std, size=N)
    
    # 物理约束修正: 确保 us, zeta1, zeta2 必须大于 0
    us = np.maximum(0.1, us)
    zeta1 = np.maximum(0.01, zeta1)
    zeta2 = np.maximum(0.1, zeta2)

    # 封装为字典
    particles = {
        "sx": sx,
        "sy": sy,
        "sz": sz,
        "qs": qs,
        "us": us,
        "phis": phis,
        "zeta1": zeta1,
        "zeta2": zeta2
    }
    
    # 初始化权重: 所有粒子权重相等且归一化
    weights = np.ones(N) / N
    
    return particles, weights

if __name__ == "__main__":
    # 简单测试
    cfg = InferenceConfig()
    parts, w = initialize_particles(cfg)
    
    print(f"成功初始化 {len(w)} 个粒子。")
    print(f"位置 sx 均值: {np.mean(parts['sx']):.2f}, 范围: [{np.min(parts['sx']):.2f}, {np.max(parts['sx']):.2f}]")
    print(f"释放率 qs 均值: {np.mean(parts['qs']):.2f}")
    print(f"风速 us 均值: {np.mean(parts['us']):.2f}")
