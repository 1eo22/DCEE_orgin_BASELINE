# DCEE Autonomous Search Simulation

这是一个基于 DCEE 思路的动态气体源搜索仿真项目。项目模拟 UAV 在动态环境中进行气体源定位，包含环境建模、传感器读数、粒子滤波推理、DCEE 规划决策和结果可视化。

## 项目结构

```text
.
├── main.py                         # 仿真入口
├── Environment/                    # 环境、UAV、传感器和羽流模型
├── InferenceEngine/                # 粒子滤波、似然计算和重采样
├── Planner/                        # DCEE 规划器、预测器和目标函数
├── utils.py                        # 动态环境和搜索过程可视化
├── utils2.py                       # RMSE 性能曲线绘制
├── dcee_summary_stages.png         # 搜索过程阶段总结图
├── dynamic_environment_timeline.png # 动态源点/风向变化曲线
└── rmse_convergence.png            # RMSE 收敛曲线
```

## 环境要求

建议使用 Python 3.10 或更新版本。本项目当前在 Python 3.12 环境下可进行语法解析检查。

安装依赖：

```powershell
pip install -r requirements.txt
```

## 运行方式

在项目根目录运行：

```powershell
python main.py
```

程序会启动 DCEE 自主搜索仿真，并在运行结束后生成或更新以下结果图：

- `dcee_summary_stages.png`
- `dynamic_environment_timeline.png`
- `rmse_convergence.png`

## 上传 GitHub 前建议

建议提交源代码、配置文件、README 和当前三张结果图；不要提交 Python 缓存、IDE 配置和本地虚拟环境。根目录 `.gitignore` 已经配置了这些忽略规则。

如果本机已安装 Git，可以执行：

```powershell
git init
git branch -M main
git add .
git status
git commit -m "Initial commit"
git remote add origin https://github.com/你的用户名/你的仓库名.git
git push -u origin main
```
