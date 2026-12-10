# 跨院数据偏斜对 FedAvg 的影响

MATH 3708 大数据分析第 1 组项目。我们使用 FLamby 的 Fed-Heart-Disease 基准，研究样本量、阳性比例和特征分布的差异如何影响 FedAvg，并在四家真实医院的划分上比较联邦训练、集中式训练与单院训练。

[固定 0.5 本地报告](progress.html) · [旧阈值本地快照](progress-validation-threshold.html) · [旧版在线快照](https://math3708-fedavg-progress-report.amiablefeast32.chatgpt.site)

## 实验流程

| 步骤 | 内容 | 主要结果 |
| --- | --- | --- |
| Step 1 | 审计四院数据，固化五次划分与训练集标准化参数 | 920 条原始记录中保留 740 条，编码后为 13 个特征。 [医院统计](data/step1/hospitals.csv) |
| Step 2 | 实现 L2 逻辑回归、Local-only、Centralized 和 FedAvg，对齐训练预算 | 均衡全批量条件下，FedAvg 与集中式的最大参数差为 2.22×10⁻¹⁶，低于 10⁻⁶ 的验收阈值。 [核验详情](data/fixed_05/step2/full_batch_equivalence.csv) |
| Step 3 | 四级偏斜与方案 A，运行 150 组主实验 | 特征偏斜下 FedAvg 的 Brier 为 0.1398 → 0.1404 → 0.1426 → 0.1465，测试 BCE 为 0.4394 → 0.4408 → 0.4465 → 0.4562。 [完整结果](data/fixed_05/step3/runs.csv) · [早期收敛](data/fixed_05/step3/early_convergence.csv) |
| Step 4 | 恢复四院真实归属，评估 FedAvg 相对单院训练的收益 | 三个可估计医院及四院合并的配对 95% 区间均包含 0，校正后的院间比较也均包含 0。 [逐院收益](data/fixed_05/step4/gain_summary.csv) |
| Step 5 | 回放客户端更新并对本地 epoch 与聚合权重消融 | 极度标签偏斜的负余弦更新对占 65.00%。等预算下，E=2 到 E=10 的最终验证 BCE 差为 0.0105 → 0.0170。 [漂移汇总](data/fixed_05/step5/mechanism_summary.csv) · [极度标签对照](data/fixed_05/step5/extreme_label_epochs.csv) |

BAcc 是阳性召回率与阴性召回率的均值。所有分类均以阳性概率 ≥ 0.5 判为阳性。验证集继续用于按 BCE 选学习率、为长程集中式参照选检查点，以及记录验证指标。瑞士院清洗后 46 条记录中只有 1 条阴性，固定放入训练集，所以该院 BAcc、AUROC 和协作收益不可估计。该院的 Brier Score 仅反映阳性测试记录的概率误差。实验结果用于课程研究。

## 四级梯度与方案 A

四级梯度为均衡、轻度、重度、极度。极度数量份额目标为 70%、18%、9%、3%，取整为 308、79、40、13 条。极度标签使用 α=0.47，四端各 110 条，阳性数为 5、40、74、109。三档特征偏移的幅度为 0.5σ、1σ、2σ，并使用同一张固定矩阵在训练集的年龄、静息血压、胆固醇、最大心率和 ST 段压低上施加偏移。该矩阵列均值为零、秩为 3，任意两列均不成比例。

报告既展示原始概率指标、固定 0.5 阈值 BAcc 和可靠性图，也展示相对均衡的差距增量与第 5、10、30 轮的验证 BCE 差。特征偏斜加重时，两种方法的绝对概率误差均逐档上升。FedAvg 相对集中式的差距增量随档位非单调。

## 固定阈值前后对比

表 5 的数值为五次划分中 FedAvg 相对于同种子均衡基准的 BAcc 差的平均值，单位为百分点。两列各自对偏斜条件和均衡基准应用同一阈值策略。[逐划分配对差](data/fixed_05/step3/paired_bacc.csv) · [三种方法的配对均值与标准差](data/fixed_05/step3/paired_bacc_summary.csv)

| 偏斜 | 原验证集阈值（轻度、重度、极度） | 固定 0.5（轻度、重度、极度） |
| --- | --- | --- |
| 数量 | +1.19、+2.66、+2.99 | −0.30、−0.75、−0.99 |
| 标签 | −0.05、+0.12、−0.15 | 0.00、+0.01、+0.29 |
| 特征 | +1.68、+1.70、+0.56 | −1.02、−0.90、−0.97 |

表 6 中，合并测试集 BAcc 分别为 FedAvg 78.80% → 79.74%、集中式 79.85% → 80.01%、Local-only 75.45% → 80.15%。FedAvg 相对集中式的合并 BAcc 差由 −1.05 变为 −0.27 个百分点，固定阈值下的配对 95% 区间为 [−2.20, 1.75] 个百分点。[逐院性能和区间](data/fixed_05/step4/site_summary.csv) · [FedAvg 与集中式的配对比较](data/fixed_05/step4/central_comparison.csv)

| FedAvg − Local-only | 原收益均值［配对 95% 区间］ | 固定 0.5 收益均值［配对 95% 区间］ |
| --- | --- | --- |
| Cleveland | +1.07［−3.06, 5.06］ | +1.21［−2.28, 4.92］ |
| Hungarian | −1.90［−6.63, 2.88］ | −1.01［−4.70, 2.91］ |
| Switzerland | 不可估计 | 不可估计 |
| Long Beach VA | +6.67［−8.06, 20.17］ | +12.00［−0.14, 23.01］ |
| 四院合并 | +3.34［0.26, 6.44］ | −0.41［−2.89, 2.09］ |

收益与区间均以百分点计。固定阈值下，可估计的逐院和合并收益区间均包含 0，三组可估计院间对比的 Bonferroni 校正区间也均包含 0。[收益标准差及区间](data/fixed_05/step4/gain_summary.csv) · [院间比较](data/fixed_05/step4/h2.csv)

机制分析中，十个条件的负余弦更新对占比与 BAcc 差距增量的描述性 Pearson 相关由 0.66 变为 −0.41。Long Beach VA 在 E=10 时均匀加权相对样本量加权的 BAcc 差由 −9.50［−18.52, −0.76］变为 −6.83［−16.42, 1.56］个百分点，固定阈值下的区间包含 0。[全部消融结果](data/fixed_05/step5/ablation_summary.csv) · [聚合权重对比](data/fixed_05/step5/weight_contrasts.csv)

阶段一优先复用了 FedAvg 与同预算集中式的 100 份系数，只对缺少保存系数的 50 组长程参照按原配置回放。Step 2 的验证 BAcc 从原配置重跑所得模型计算。阶段二及真实医院敏感性分析直接复用测试概率、标签和原 Bootstrap 设置。逐次 BCE、Brier、AUROC 与训练记录均与原结果一致，数量偏斜的三个档位分别复现 −0.30、−0.75、−0.99 个百分点。原结果保存在 `data/step2/` 至 `data/step5/`。[完整前后对照 CSV](data/fixed_05/comparison.csv) · [30 份结果表的核验记录](data/fixed_05/verification.json)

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

仓库已包含四份 UCI 源数据。Step 1 写入 `data/step1/`，Step 2 至 Step 5 写入 `data/fixed_05/stepN/`，并更新根目录的 `progress.html`。用浏览器打开本地 HTML 即可查看图表、切换种子及访问结果。Step 5 读取固定阈值版 Step 3、Step 4 的已选超参数和对照结果。也可直接运行 `python -B recompute_fixed_threshold.py`，复用原实验产物生成固定阈值结果、前后对照和核验记录。

## 文件导航

| 路径 | 用途 |
| --- | --- |
| [step1.py](step1.py) | 生成数据缓存和固定划分 |
| [step2.py](step2.py) | 按固定 0.5 报告验证 BAcc，核验训练预算 |
| [step3.py](step3.py) | 重算受控偏斜指标、H1、同种子基准差及方法间差，保存测试概率 |
| [step4.py](step4.py) | 重算真实医院及合并测试集指标、协作收益及 H2 |
| [step5.py](step5.py) | 重算机制分析中的 BAcc 差距增量、敏感性分析及聚合权重对照 |
| [training.py](training.py) | 共享逻辑回归、三种训练方法、验证 BCE 和预算计数 |
| [classification.py](classification.py) | 固定 0.5 分类规则和 BAcc 计算 |
| [skew_design.py](skew_design.py) | 构建并审计十种单一偏斜条件 |
| [bootstrap_eval.py](bootstrap_eval.py) | 按医院和标签分层的记录级配对 Bootstrap |
| [test_training.py](test_training.py) | 梯度、预算、阈值、聚合和全批量等价性的单元测试 |
| [test_skew_design.py](test_skew_design.py) | 偏斜构造与配对差距汇总的单元测试 |
| [recompute_fixed_threshold.py](recompute_fixed_threshold.py) | 复用存档产物并核验固定阈值结果 |
| [data/uci/](data/uci/) | UCI Heart Disease 原始文件 |
| [data/step1/](data/step1/) · [data/fixed_05/](data/fixed_05/) | 固定划分，以及固定 0.5 的训练日志、预测、指标与配对区间 |
| [progress.html](progress.html) | 交互式项目进度与结果 |
| [main-3-fixed-05.tex](output/pdf/main-3-fixed-05.tex) | 基于提供的 LaTeX 主稿更新的方法、表格与结论 |

## 数据来源

Heart Disease 数据集由 Andras Janosi、William Steinbrunn、Matthias Pfisterer 和 Robert Detrano 提供。源数据来自 UCI Machine Learning Repository，采用 CC BY 4.0 许可。本项目按照 FLamby 的 Fed-Heart-Disease 清洗口径保留四院数据，保留原始文件并在 Step 1 用 FLamby 公布的校验值核验。 [UCI 数据集与引用](https://doi.org/10.24432/C52P4X) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [FLamby 基准说明](https://github.com/owkin/FLamby/tree/main/flamby/datasets/fed_heart_disease)
