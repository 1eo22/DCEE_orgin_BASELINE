import numpy as np
from .inference_config import InferenceConfig
from .initialization import initialize_particles
from .likelihood import calculate_weights
from .resampling import systematic_resample, calculate_neff

class ParticleFilter:
    """
    粒子滤波器主类 (Inference Engine)
    对应论文 Algorithm 1 的完整逻辑实现
    """
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.num_particles = config.num_particles
        
        # 1. 初始化粒子和权重 (Require: prior samples)
        self.particles, self.weights = initialize_particles(self.config)
        
        # 2. 传感器参数字典 (用于 likelihood 计算)
        # 这些参数由 config 统一管理，通常比 Environment 中的真值更保守（噪声更大）
        self.sensor_params = {
            'threshold': config.sensor_threshold,
            'noise_std_v': config.sensor_noise_std_v,
            'noise_std_v_bar': config.sensor_noise_std_v_bar,
            'prob_intermittency': config.sensor_prob_intermittency
        }

    def predict(self):
        """
        状态转移预测步骤 (Algorithm 1 Step 2)
        给每个粒子添加微小的过程噪声，防止粒子塌缩并模拟系统演化
        """
        noise_cfg = self.config.process_noise
        N = self.num_particles
        
        # 对每个参数向量添加扰动
        self.particles['sx'] += np.random.normal(0, noise_cfg['pos'], N)
        self.particles['sy'] += np.random.normal(0, noise_cfg['pos'], N)
        self.particles['sz'] += np.random.normal(0, noise_cfg['pos'], N)
        
        # 环境参数也随时间微变 (模拟非平稳环境)
        self.particles['qs'] += np.random.normal(0, noise_cfg['qs'], N)
        self.particles['us'] += np.random.normal(0, noise_cfg['us'], N)
        self.particles['phis'] += np.random.normal(0, noise_cfg['phis'], N)
        self.particles['zeta1'] += np.random.normal(0, noise_cfg['zeta1'], N)
        self.particles['zeta2'] += np.random.normal(0, noise_cfg['zeta2'], N)
        
        # 物理约束修正: 确保某些参数保持正数
        self.particles['qs'] = np.maximum(0.1, self.particles['qs'])
        self.particles['us'] = np.maximum(0.1, self.particles['us'])
        self.particles['zeta1'] = np.maximum(0.01, self.particles['zeta1'])
        self.particles['zeta2'] = np.maximum(0.1, self.particles['zeta2'])

    def update(self, z_measurement, uav_pos):
        """
        执行完整的粒子滤波更新流程 (Algorithm 1 Step 1-10)
        
        参数:
        z_measurement: float, 机器人当前真实的传感器读数
        uav_pos: np.ndarray, 机器人当前位置 [px, py, pz]
        """
        # 1. 预测 (Step 2)
        self.predict()
        
        # 2. 计算似然权重 (Step 3)
        # 使用对数空间计算以增强数值稳定性
        likelihoods = calculate_weights(z_measurement, uav_pos, self.particles, self.sensor_params)
        
        # 3. 更新并归一化权重 (Step 5)
        # 采用对数-指数技巧防止溢出/欠载
        # 如果权重已经非常小，先取 log 再处理
        log_likelihoods = np.log(likelihoods + 1e-300)
        log_weights = np.log(self.weights + 1e-300) + log_likelihoods
        
        # 归一化: log(w_i / sum(w_j)) = log(w_i) - log(sum(exp(log(w_j))))
        max_log_w = np.max(log_weights)
        self.weights = np.exp(log_weights - max_log_w)
        self.weights /= np.sum(self.weights)
            
        # 4. 检查是否需要重采样 (Step 6-7)
        neff = calculate_neff(self.weights)
        if neff < (self.config.neff_threshold_ratio * self.num_particles):
            # 执行系统重采样 (Step 8)
            self.particles, self.weights = systematic_resample(self.particles, self.weights)
            
            # (可选) 执行 MCMC 移动以保持多样性 (Step 9)
            # 在简单实现中，predict 步骤的噪声已经起到了一定作用

    def get_belief_stats(self):
        """
        获取当前 Belief 的统计量
        对应论文中的 s_bar (均值) 和 P (协方差)
        """
        # 1. 计算名义估计位置 (Mean of source location)
        s_bar = np.array([
            np.sum(self.particles['sx'] * self.weights),
            np.sum(self.particles['sy'] * self.weights),
            np.sum(self.particles['sz'] * self.weights)
        ])
        
        # 2. 计算估计不确定性 (Trace of Covariance Matrix)
        # 这里计算的是位置估计的方差和
        var_x = np.sum(self.weights * (self.particles['sx'] - s_bar[0])**2)
        var_y = np.sum(self.weights * (self.particles['sy'] - s_bar[1])**2)
        var_z = np.sum(self.weights * (self.particles['sz'] - s_bar[2])**2)
        uncertainty = var_x + var_y + var_z
        
        return s_bar, uncertainty

    def reset(self):
        """重置滤波器"""
        self.particles, self.weights = initialize_particles(self.config)
