# FACT-SR 实验结果

SemEval-2014 Restaurant 和 Laptop 测试集分别包含 1,120 和 638 个带有金标准极性的方面实例。Accuracy 按实例计数，Macro-F1 对负面、中性、正面三类 F1 取算术平均。下表数值均为百分制，增幅为百分点。FACT-SR (D) 使用 DeepSeek-V3.2 构建训练解释。[分类结果](classification.csv)

| 学生模型 | 数据集 | 对照方法 | 对照 Macro-F1 | FACT-SR Macro-F1 | 增幅 |
| --- | --- | --- | ---: | ---: | ---: |
| Flan-T5 250M | Restaurant | Vanilla SFT | 78.54 | 85.12 | +6.58 |
| Flan-T5 250M | Laptop | Vanilla SFT | 77.84 | 80.17 | +2.33 |
| Qwen2.5-7B-Instruct | Restaurant | 移除全部三项约束 | 83.35 | 87.11 | +3.76 |
| Qwen2.5-7B-Instruct | Laptop | 移除全部三项约束 | 80.63 | 83.99 | +3.36 |

Flan-T5 的 Vanilla SFT 只用极性标签做 LoRA 微调。Qwen 的两组均保留相同的经核验解释监督、LoRA 配置和评测流程，比较加入蕴含、证据对齐和方面排他三项约束之后的变化。Qwen 的分类准确率也分别从 89.64% 升至 91.52%、从 84.17% 升至 86.21%。[分类结果](classification.csv)

## 结果来源与复核

- 表中 4 个 Qwen 分数及 2 个 Flan-T5 250M 完整模型分数均已按保存的逐例金标准与最终预测重新计数。文件还收录了 Flan-T5 11B 的完整模型与 Vanilla SFT，亦已复算。矩阵的行是真实极性，列是预测极性。对角线之和除以样本数得到 Accuracy，各类 F1 等于两倍该类对角线计数除以对应行和与列和之和。[10 份聚合混淆矩阵](confusion_matrices.json)
- 两个 **Flan-T5 250M Vanilla SFT** 基线取自稿件主表。Restaurant 原基线的逐例预测尚未核实。Laptop 的一份同名历史输出复算为 81.97% Accuracy、77.59% Macro-F1，与稿件的 81.98% 和 77.84% 有差异。因此 +6.58 和 +2.33 是稿件两行分数之差。分类表用 `prediction_counts` 标记已按预测复算的条目，用 `manuscript` 标记采用稿件数值的条目。[分类结果](classification.csv)

## 与既有方法的比较范围

在稿件列出的同规模既有微调基线中，250M 的最强 Macro-F1 来自 MT-ISA 的输入加权版本，在 Restaurant 和 Laptop 分别为 82.45 和 79.86。FACT-SR (D) 分别高 2.67 和 0.31 个百分点。11B 时，Restaurant 的最强对照为 MT-ISA 的输出加权版本（88.96），Laptop 的最强对照为 RVISA（84.05），FACT-SR (D) 分别为 89.24 和 85.22。这个比较限于稿件所列方法、规模、数据集与指标，无法据此认定整个 ABSA 领域的最新 SOTA。

## 解释忠实性

忠实性表记录 Flan-T5 250M、11B 在两个数据集上的**自动诊断**，比较完整模型与移除三项约束的模型。论文中该组实验的数字按稿件整理，本次未重跑解释评分器。Qwen 的实验仅包含分类比较。[忠实性诊断](faithfulness.csv)

- **NLI-Align** 从遮蔽极性词的中间解释中恢复极性，统计恢复结果与模型最终预测一致的比例。分类错误时，解释仍可能与预测一致。
- **MiniCheck 和 AlignScore** 使用原句和目标方面评估生成解释的来源支持度。它们评估可观察的输出，对模型内部推理过程的因果忠实性仍需其他验证。
- **SHR** 是金标准中性实例被错判为正面或负面的比例，越低越好。**MAPA** 是针对同句中存在不同金标准极性的方面实例计算的准确率。Restaurant 与 Laptop 对应子集分别为 228 和 103 个方面实例。
