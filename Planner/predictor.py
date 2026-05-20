import numpy as np
from typing import List, Tuple, Dict
from Environment.isotropic_plume_model import calculate_concentration
from Environment.sensor import Sensor
from InferenceEngine.likelihood import LikelihoodCalculator

class Predictor:
    """
    DCEE Predictor
    负责模拟未来测量值和假设后验分布。
    
    对应论文 Section VI: STEP 2 & 3。
    (1) 模拟观测 ( predict_hypothesised_measurements ):
    基于当前粒子分布和未来位置 pos_next, 模拟 num_samples 个假设的未来测量值 z_hat。
    z_hat ~ p(z | particles, pos_next)
    (2) 计算假设后验权重 ( predict_hypothesised_weights ):
    基于当前权重和未来测量值 z_hat, 计算假设后验权重 w_{i,t+1}。
    w_{i,t+1} ~ p(z_hat | particles, pos_next)
    """
    
    def __init__(self, sensor: Sensor):
        self.sensor = sensor
        # 初始化似然计算器
        sensor_params = {
            'threshold': sensor.threshold,
            'noise_std_v': sensor.noise_std_v,
            'noise_std_v_bar': sensor.noise_std_v_bar,
            'prob_intermittency': sensor.prob_intermittency
        }
        self.likelihood_calc = LikelihoodCalculator(sensor_params)

    def predict_hypothesised_measurements(self, particles: Dict[str, np.ndarray], pos_next: np.ndarray, num_samples: int) -> np.ndarray:
        """
        基于当前粒子分布采样假设的未来测量值 z_hat。
        z_hat ~ p(z | particles, pos_next)
        """
        N = len(particles['sx'])
        # 随机选择 'num_samples' 个粒子索引
        indices = np.random.choice(N, size=num_samples, replace=True)
        
        z_hats = []
        for idx in indices:
            # 1. 提取该粒子的源参数
            # 注意：calculate_concentration 需要单个源的参数或向量化
            conc = calculate_concentration(
                pos=pos_next,
                source_pos=np.array([particles['sx'][idx], particles['sy'][idx], particles['sz'][idx]]),
                qs=particles['qs'][idx],
                us=particles['us'][idx],
                phi_s=particles['phis'][idx],
                zeta1=particles['zeta1'][idx],
                zeta2=particles['zeta2'][idx]
            )
            
            # 2. 模拟传感器读数 (z_hat)
            z_val = self.sensor.read(conc)
            z_hats.append(z_val)
            
        return np.array(z_hats)

    def predict_hypothesised_weights(self, particles: Dict[str, np.ndarray], current_weights: np.ndarray, 
                                   pos_next: np.ndarray, z_hat: float) -> np.ndarray:
        """
        计算给定虚拟测量值 z_hat 后的假设后验权重。
        对应论文 Section VI STEP 3。
        """
        # 计算似然 p(z_hat | particles, pos_next)
        likelihoods = self.likelihood_calc.compute_likelihoods(z_hat, particles, pos_next)
        
        # 更新权重: w_hat = w_k * p(z_hat | theta)
        hypo_weights = current_weights * likelihoods
        
        # 归一化
        sum_weights = np.sum(hypo_weights)
        if sum_weights > 1e-18:
            hypo_weights /= sum_weights
        else:
            hypo_weights = np.ones_like(current_weights) / len(current_weights)
            
        return hypo_weights
