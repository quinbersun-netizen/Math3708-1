# 跨院数据偏斜对 FedAvg 的影响

MATH 3708 大数据分析第 1 组项目。我们使用 FLamby 的 Fed-Heart-Disease 基准，研究样本量、阳性比例和特征分布的差异如何影响 FedAvg，并在四家真实医院的划分上比较联邦训练、集中式训练与单院训练。

[上次发布的在线快照](https://math3708-fedavg-progress-report.amiablefeast32.chatgpt.site) · [本地报告 HTML](progress.html)

## 实验流程

| 步骤 | 内容 | 主要结果 |
| --- | --- | --- |
| Step 1 | 审计四院数据，固化五次划分与训练集标准化参数 | 920 条原始记录中保留 740 条，编码后为 13 个特征。 [医院统计](data/step1/hospitals.csv) |
| Step 2 | 实现 L2 逻辑回归、Local-only、Centralized 和 FedAvg，对齐训练预算 | 均衡全批量条件下，FedAvg 与集中式的最大参数差为 2.22×10⁻¹⁶，低于 10⁻⁶ 的验收阈值。 [核验详情](data/step2/full_batch_equivalence.csv) |
| Step 3 | 四级偏斜与方案 A，运行 150 组主实验。 | 特征偏斜下 FedAvg 的 Brier 为 0.1398 → 0.1404 → 0.1426 → 0.1465，测试 BCE 为 0.4394 → 0.4408 → 0.4465 → 0.4562。 [完整结果](data/step3/runs.csv) · [早期收敛](data/step3/early_convergence.csv) |
| Step 4 | 恢复四院真实归属，评估 FedAvg 相对单院训练的收益 | 三个可估计医院的配对 95% 区间均包含 0，校正后的院间比较也均包含 0。 [逐院收益](data/step4/gain_summary.csv) |
| Step 5 | 回放客户端更新并对本地 epoch 与聚合权重消融。 | 极度标签偏斜的负余弦更新对占 65.00%。等预算下，E=2 到 E=10 的最终验证 BCE 差为 0.0105 → 0.0170。 [漂移汇总](data/step5/mechanism_summary.csv) · [极度标签对照](data/step5/extreme_label_epochs.csv) |

BAcc 指平衡准确率。H1 的结果来自五次配对描述性比较。瑞士院清洗后 46 条记录中只有 1 条阴性，固定放入训练集，所以该院 BAcc、AUROC 和协作收益不可估计。该院的 Brier Score 仅反映阳性测试记录的概率误差。实验结果用于课程研究。

## 四级梯度与方案 A

四级梯度为均衡、轻度、重度、极度。极度数量份额目标为 70%、18%、9%、3%，取整为 308、79、40、13 条。极度标签使用 α=0.47，四端各 110 条，阳性数为 5、40、74、109。三档特征偏移的幅度为 0.5σ、1σ、2σ，并使用同一张固定矩阵在训练集的年龄、静息血压、胆固醇、最大心率和 ST 段压低上施加偏移。该矩阵列均值为零、秩为 3，任意两列均不成比例。

报告既展示原始概率指标、固定 0.5 阈值 BAcc 和可靠性图，也展示相对均衡的差距增量与第 5、10、30 轮的验证 BCE 差。特征偏斜加重时，两种方法的绝对概率误差均逐档上升。FedAvg 相对集中式的差距增量随档位非单调。

## 复现

已验证环境为 Python 3.14.0、NumPy 2.3.5 和 scikit-learn 1.7.2。在仓库根目录运行以下命令。

```powershell
python -m pip install numpy==2.3.5 scikit-learn==1.7.2
python -B -m unittest -v
python -B step1.py
python -B step2.py
python -B step3.py
python -B step4.py
python -B step5.py
```

仓库已包含四份 UCI 源数据。每个脚本将结果写入对应的 `data/stepN/` 目录，并更新仓库根目录的 `progress.html`。用浏览器直接打开本地 HTML，即可查看图表、切换种子和访问结果文件。Step 5 读取 Step 3 与 Step 4 的已选超参数和对照结果。

## 文件导航

| 路径 | 用途 |
| --- | --- |
| [step1.py](step1.py) 至 [step5.py](step5.py) | 按阶段生成数据缓存、训练实验结果和报告 |
| [training.py](training.py) | 共享逻辑回归、三种训练方法、阈值选择与预算计数 |
| [skew_design.py](skew_design.py) | 构建并审计十种单一偏斜条件 |
| [bootstrap_eval.py](bootstrap_eval.py) | 按医院和标签分层的记录级配对 Bootstrap |
| [test_training.py](test_training.py) | 梯度、预算、阈值、聚合和全批量等价性的单元测试 |
| [data/uci/](data/uci/) | UCI Heart Disease 原始文件 |
| [data/step1/](data/step1/) 至 [data/step5/](data/step5/) | 审计表、数据缓存、训练日志、预测、指标与配对区间 |
| [progress.html](progress.html) | 交互式项目进度与结果 |

## 数据来源

Heart Disease 数据集由 Andras Janosi、William Steinbrunn、Matthias Pfisterer 和 Robert Detrano 提供。源数据来自 UCI Machine Learning Repository，采用 CC BY 4.0 许可。本项目按照 FLamby 的 Fed-Heart-Disease 清洗口径保留四院数据，保留原始文件并在 Step 1 用 FLamby 公布的校验值核验。 [UCI 数据集与引用](https://doi.org/10.24432/C52P4X) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [FLamby 基准说明](https://github.com/owkin/FLamby/tree/main/flamby/datasets/fed_heart_disease)
