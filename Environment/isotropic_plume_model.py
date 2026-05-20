import numpy as np

def calculate_lambda(zeta1, zeta2, us):
    """
    计算特征长度参数 lambda
    公式: lambda = sqrt( (zeta1 * zeta2) / (1 + (us^2 * zeta2) / (4 * zeta1)) )
    """
    numerator = zeta1 * zeta2
    denominator = 1 + (us**2 * zeta2) / (4 * zeta1)
    return np.sqrt(numerator / denominator)

def calculate_concentration(pos, source_pos, qs, us, phi_s, zeta1, zeta2):
    """
    实现 Isotropic Plume Model (各向同性羽流模型)
    支持向量化计算(一个 pos, 多个 source_pos).

    参数:
    pos: np.ndarray, 机器人当前位置 [px, py, pz] (shape: [3])
    source_pos: np.ndarray, 源头位置 [sx, sy, sz] (shape: [3] 或 [N, 3])
    qs, us, phi_s, zeta1, zeta2: 物理参数 (可以是 float 或 shape [N] 的数组)
    """
    # 确保 pos 是 numpy 数组且维度正确
    pos = np.asanyarray(pos)
    source_pos = np.asanyarray(source_pos)
    
    # 计算相对距离向量 r
    # 如果 source_pos 是 [N, 3]，r 也是 [N, 3]
    r = pos - source_pos
    
    # 计算欧氏距离 dist
    if source_pos.ndim == 2:
        # 情况 1: 一个 pos, 多个 source_pos
        dist = np.linalg.norm(r, axis=1)
        sx, sy = source_pos[:, 0], source_pos[:, 1]
    elif pos.ndim == 2:
        # 情况 2: 多个 pos, 一个 source_pos 
        dist = np.linalg.norm(r, axis=1)
        sx, sy = source_pos[0], source_pos[1]
    else:
        # 情况 3: 一个 pos, 一个 source_pos
        dist = np.linalg.norm(r)
        sx, sy = source_pos[0], source_pos[1]
        
    # 防止除以零
    dist = np.maximum(dist, 1e-6)
        
    # 2. 计算特征长度 lambda
    lam = calculate_lambda(zeta1, zeta2, us)
    
    # 3. 计算公式的第一部分: 扩散项
    term1 = qs / (4 * np.pi * zeta1 * dist)
    
    # 4. 计算公式的第二部分: 衰减项
    term2 = np.exp(-dist / lam)
    
    # 5. 计算公式的第三部分: 风输运项
    if pos.ndim == 2:
        px, py = pos[:, 0], pos[:, 1]
    else:
        px, py = pos[0], pos[1]
        
    exponent_x = -(px - sx) * us * np.cos(phi_s) / (2 * zeta1)
    exponent_y = -(py - sy) * us * np.sin(phi_s) / (2 * zeta1)
    
    # 限制指数大小防止溢出
    exponent_x = np.clip(exponent_x, -100, 100)
    exponent_y = np.clip(exponent_y, -100, 100)
    
    term3 = np.exp(exponent_x) * np.exp(exponent_y)
    
    # 6. 最终浓度
    concentration = term1 * term2 * term3
    
    return concentration
