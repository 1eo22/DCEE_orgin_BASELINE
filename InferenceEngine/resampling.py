import numpy as np

def systematic_resample(particles, weights):
    """
    实现系统重采样 (Systematic Resampling) 算法
    对应论文 Algorithm 1 Step 8
    
    参数:
    particles: dict, 包含 N 个粒子状态的字典
    weights: np.ndarray, 归一化后的粒子权重数组
    
    返回:
    tuple: (new_particles, new_weights)
    """
    N = len(weights)
    
    # 1. 生成累积权重曲线 (CDF)
    cumulative_sum = np.cumsum(weights)
    
    # 2. 生成均匀间隔的采样点
    # 系统重采样的核心：只随机生成一个起始点，然后等间距选择
    step = 1.0 / N
    start_point = np.random.uniform(0, step)
    pointers = start_point + np.arange(N) * step
    
    # 3. 根据采样点在 CDF 上寻找对应的粒子索引
    # 这一步高效地实现了“优胜劣汰”：权重大的粒子会被多次选中，权重小的会被丢弃
    indexes = np.zeros(N, dtype=int)
    i, j = 0, 0
    while i < N:
        if pointers[i] < cumulative_sum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
            
    # 4. 根据选中的索引构造新的粒子集合
    new_particles = {}
    for key in particles.keys():
        new_particles[key] = particles[key][indexes]
        
    # 5. 重置权重: 所有新粒子权重恢复为 1/N
    new_weights = np.ones(N) / N
    
    return new_particles, new_weights

def calculate_neff(weights):
    """
    计算有效粒子数 (Effective Sample Size)
    公式: Neff = 1 / sum(w^2)
    """
    return 1.0 / np.sum(np.square(weights))

if __name__ == "__main__":
    # 简单测试逻辑
    test_particles = {
        "sx": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        "qs": np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    }
    # 极不均匀的权重
    test_weights = np.array([0.1, 0.8, 0.05, 0.025, 0.025])
    
    neff = calculate_neff(test_weights)
    print(f"有效粒子数 Neff: {neff:.2f}")
    
    new_p, new_w = systematic_resample(test_particles, test_weights)
    print(f"重采样后的 sx 序列: {new_p['sx']}")
    print(f"可以看到权重最大的粒子 (sx=2.0) 被选中了多次。")
