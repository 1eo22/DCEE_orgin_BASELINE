import numpy as np

class Sensor:
    """
    模拟气体传感器特性
    对应论文 Section 2.3 以及图片中的公式逻辑
    """
    def __init__(self, threshold, noise_std_v, noise_std_v_bar, prob_intermittency):
        """
        初始化传感器参数
        
        参数:
        threshold: float, 检测阈值 (h_thr)，低于此值则视为未检测到
        noise_std_v: float, 成功检测时的噪声标准差 (v_k)
        noise_std_v_bar: float, 未检测到时的背景噪声标准差 (v_k_bar)
        prob_intermittency: float, 模拟湍流或漏检导致的间歇性不检出概率
        """
        self.threshold = threshold
        self.noise_std_v = noise_std_v
        self.noise_std_v_bar = noise_std_v_bar
        self.prob_intermittency = prob_intermittency

    def read(self, true_concentration):
        """
        执行读取操作
        公式: zk = M(pk, theta) + vk (D=1) 或 zk = vk_bar (D=0)
        
        参数:
        true_concentration: float, 物理模型计算出的真实浓度
        
        返回:
        float, 传感器最终读取的带噪声浓度值 zk
        """
        # 判定检测状态 D (1: 成功检测, 0: 未检测成功)
        # 未检测成功的场景包括: 
        # 1. 真实浓度低于阈值
        # 2. 真实浓度高于阈值，但由于间歇性 (prob_intermittency) 漏检
        
        if true_concentration >= self.threshold:
            # 浓度达标，但仍有概率发生间歇性漏检 (D=0)
            if np.random.rand() < self.prob_intermittency:
                detection_event = 0
            else:
                detection_event = 1
        else:
            # 浓度低于阈值 (D=0)
            detection_event = 0

        # 根据检测事件计算最终读数 zk
        if detection_event == 1:
            # D = 1: 真实浓度 + 测量噪声 v_k
            noise = np.random.normal(0, self.noise_std_v)
            zk = true_concentration + noise
        else:
            # D = 0: 仅背景噪声 v_k_bar
            noise = np.random.normal(0, self.noise_std_v_bar)
            zk = noise

        # 保证读数不为负 (物理现实)
        return max(0.0, zk)

if __name__ == "__main__":
    # 简单测试逻辑
    sensor = Sensor(threshold=0.5, noise_std_v=0.1, noise_std_v_bar=0.05, prob_intermittency=0.05)
    
    print("场景 1: 高浓度读取 (5.0)")
    for _ in range(5):
        print(f"读数: {sensor.read(5.0):.4f}")
        
    print("\n场景 2: 低浓度读取 (0.2, 低于阈值)")
    for _ in range(5):
        print(f"读数: {sensor.read(0.2):.4f}")
