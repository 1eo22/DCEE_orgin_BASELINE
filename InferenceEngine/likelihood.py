import numpy as np
from scipy.stats import norm
from Environment.isotropic_plume_model import calculate_concentration

class LikelihoodCalculator:
    """
    似然计算类 (Likelihood Calculator)
    负责计算观测值 z 在给定粒子状态下的概率 p(z|theta)---递归贝叶斯分子第一项
    伪代码的step3
    """
    
    def __init__(self, sensor_params: dict):
        """
        参数:
        sensor_params: dict, 必须包含 threshold, noise_std_v, noise_std_v_bar, prob_intermittency
        """
        self.h_thr = sensor_params['threshold']
        self.sigma_v = sensor_params['noise_std_v']
        self.sigma_v_bar = sensor_params['noise_std_v_bar']
        self.p_miss = sensor_params['prob_intermittency']

    def compute_likelihoods(self, z_measured: float, particles: dict, uav_pos: np.ndarray) -> np.ndarray:
        """
        批量计算所有粒子的似然概率 p(z|theta)
        参数:
        z_measured: float, 测量值 z
        particles: dict, 包含所有粒子状态的字典，必须包含 sx, sy, sz, qs, us, phis, zeta1, zeta2
        uav_pos: np.ndarray, shape (3,), UAV 当前位置
        
        返回:
        np.ndarray, shape (num_particles,), 每个粒子的似然概率
        """
        # 1. 提取粒子状态并进行向量化计算
        source_positions = np.stack([particles['sx'], particles['sy'], particles['sz']], axis=1)
        
        predicted_cs = calculate_concentration(
            pos=uav_pos,
            source_pos=source_positions,
            qs=particles['qs'],
            us=particles['us'],
            phi_s=particles['phis'],
            zeta1=particles['zeta1'],
            zeta2=particles['zeta2']
        )

        # 2. 计算似然概率 p(z|theta)
        # 完全信任来自配置文件的参数
        sigma_v = self.sigma_v
        sigma_v_bar = self.sigma_v_bar

        if z_measured > self.h_thr:
            # 场景 A: 观测到了气味 (D=1)
            # 对于理论浓度低于阈值的粒子，给予较小但不为零的惩罚 (0.01)，允许其通过重采样和扰动回归
            # p_d1 = P(D=1|C=predicted_cs)
            # predicted_cs >= h_thr: 预测浓度高于阈值 → 应该能检测到, 但存在漏检可能：1.0 - self.p_miss = 0.85
            # predicted_cs < h_thr: 预测浓度低于阈值 → 理论上不应该检测到, 但为了防止权重为0, 给予较小概率 0.01
            p_d1 = np.where(predicted_cs >= self.h_thr, 1.0 - self.p_miss, 0.01)
            # 计算连续分布的似然, 使用正态分布（高斯分布）计算观测值z相对于理论值C_pred的概率密度, p(z|C_pred)
            prob_z = norm.pdf(z_measured, loc=predicted_cs, scale=sigma_v)
            # 联合似然 = 浓度分布的概率密度 * 检测到的概率, p(z|theta) = p(z|C_pred) * P(D=1|C=predicted_cs)
            likelihoods = prob_z * p_d1
        else:
            # 场景 B: 未观测到气味 (D=0)
            # predicted_cs < h_thr: 预测浓度低于阈值 → 应该检测不到, 概率为 1.0
            # predicted_cs >= h_thr: 预测浓度高于阈值 → 理论应该检测到, 但可能漏检概率为 p_miss, 反映了羽流间歇性和传感器漏检
            p_d0 = np.where(predicted_cs < self.h_thr, 1.0, self.p_miss)
            # 未检测到时，观测值 z 接近 0
            prob_z = norm.pdf(z_measured, loc=0.0, scale=sigma_v_bar)
            # 联合似然 = 浓度分布的概率密度 * 未检测到的概率, p(z|theta) = p(z|0) * P(D=0|C=predicted_cs)
            likelihoods = prob_z * p_d0
            
        # 增加极小值保护，防止权重全部为零导致归一化失败
        likelihoods = np.maximum(likelihoods, 1e-20)
        return likelihoods

def calculate_weights(z_measured, uav_pos, particles, sensor_params):
    """
    为粒子群计算似然权重 (函数接口，兼容 ParticleFilter)
    """
    calc = LikelihoodCalculator(sensor_params)
    return calc.compute_likelihoods(z_measured, particles, uav_pos)
