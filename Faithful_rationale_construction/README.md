# 教师理据构建

给定评论和带字符位置的方面词，第一阶段通过 TH-RE 提示生成三段理据，依次说明方面、相关观点和情感极性。第二阶段遮住第三段的极性词，让教师读取原句、目标方面和遮蔽后的理据，再预测一次极性。两次与金标的比较决定每条样本的处理方式。

| 初次预测 | 遮蔽后预测 | 程序处理 |
| --- | --- | --- |
| 正确 | 正确 | A 类，保留原理据 |
| 正确 | 错误或解析失败 | B 类，给定金标重写一次，并重新检查 |
| 错误或无法解析 | 正确 | C 类，导出给人工复核 |
| 错误或无法解析 | 错误或解析失败 | D 类，给定金标重建一次，并重新检查 |

B、D 类按重新检查时预测是否匹配金标决定收录。未通过的记录进入人工复核队列。提示会展示原句，因此这项检查度量的是当前教师在该提示下能否恢复极性。

## 离线查看示例

以下命令从仓库根目录开始。两条原创样本共用一个句子，分别标注正面和负面的方面。示例 JSONL 中的预测和理据来自本地模拟教师。

```sh
cd Faithful_rationale_construction
python -m pip install -r requirements.txt
python main.py --data_dir examples --domain restaurant --split train --n_shots 0 --dry_run
python analyze_results.py --file examples/initial_fixture.jsonl
python run_faithfulness.py --input examples/initial_fixture.jsonl --dry_run
```

第一条预览命令显示两个方面各自的 `[TARGET]` 标记。最后一条命令显示初次预测、三段解析和遮蔽内容。这些预览均可在无 API 密钥的环境中运行。

## 在本地标注数据上生成

将已取得的 SemEval-2014 Task 4 XML 放入本目录的 `Raw_data/`。原文件名为 `Restaurants_Train_v2.xml`、`Restaurants_Test_Gold.xml`、`Laptops_Train_v2.xml` 和 `Laptops_Test_Gold.xml`。两个阶段默认使用原代码的五条示例。两条取自训练集的示例通过句子 ID 在本地 XML 中读取，因此五样本提示需要两个领域的训练 XML。选择零样本时，两个阶段分别设置 `--n_shots 0` 和 `--correction_n_shots 0`。

下面以代码默认教师别名 `deepseek-chat` 演示单个划分的两阶段命令。运行前在当前环境设置 `DEEPSEEK_API_KEY`。自有兼容端点可以通过 `--base_url`、`--model` 和环境变量 `FACTSR_TEACHER_API_KEY` 指定。线上命令会把相应的提示发送到所选端点。提供方当前的模型版本和人工复核决定会影响再生成结果。

```sh
python main.py --domain restaurant --split train --mode th_re --data_dir Raw_data --output_dir output/initial
python run_faithfulness.py --input output/initial/restaurant_train_th_re_final.jsonl --data_dir Raw_data --prefix restaurant_train --output_dir output/verified
```

第一阶段使用 `--all` 可遍历四个划分。第二阶段的 `--input` 支持以空格分隔的多个 JSONL。每个输入可通过 `--prefix` 指定不同前缀。恢复中断任务时复用同一组输入、参数和输出目录。更换教师、示例、提示或数据后使用新的输出目录，因为检查点通过样本身份和位置匹配。

## 输出与训练衔接

- `*_ground_truth_final.jsonl` 收录 A 类和通过重检的 B、D 类。每行含原句、方面词及其位置、金标、理据和 `hops`。训练代码从中读取标签与理据。
- `*_type_c_for_review.jsonl` 和 `*_hard_cases_for_review.jsonl` 保存待复核记录。人工确认和编辑的决定需要另行记录。
- `*_pipeline_stats.json` 和 CSV 汇总每类数量与修复比例。初次预测的分析命令使用第一阶段 JSONL 的 `is_correct` 字段。
