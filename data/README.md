# 数据准备与历史划分

下载 SemEval-2014 Task 4 的 Restaurant 和 Laptop 训练与测试 XML，放在本地 `Faithful_rationale_construction/Raw_data/` 下。任务论文在第 3.3 节说明原始语料以限非商业使用、禁止再分发的条款提供。公开仓库采用原创示例演示读写格式。[官方数据与工具](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools) · [任务论文](https://aclanthology.org/S14-2004/)

| 领域 | 训练 XML | 测试 XML | 历史训练方面实例 | 历史测试方面实例 |
| --- | --- | --- | ---: | ---: |
| Restaurant | `Restaurants_Train_v2.xml` | `Restaurants_Test_Gold.xml` | 3,602 | 1,120 |
| Laptop | `Laptops_Train_v2.xml` | `Laptops_Test_Gold.xml` | 2,313 | 638 |

按教师模块说明生成三跳理据，再执行遮蔽检查、修正和复核。学生训练默认读取仓库根目录下本地创建的 `Groundtruth_data/`，也支持通过参数指定路径。每条记录对应一个方面出现位置，同一句话可以产生多条记录。历史 JSONL 还包含生成的理据与人工复核结果，再次调用教师可能产生不同的文本。[教师运行步骤](../Faithful_rationale_construction/README.md) · [训练字段与参数](../Train_model/README.md)

对于已有四份历史 JSONL 的读者，从仓库根目录运行以下命令，可以在本地核对记录数、各类别数量与数据指纹。新构建的数据可省略 `--check` 查看统计。

```bash
python tools/audit_data.py Groundtruth_data --check
```

指纹按文件内顺序，对排序键并紧凑序列化的每条 JSON 记录追加换行后计算 SHA-256。历史划分中，每个领域各有 1 条测试实例在训练集也出现了完全相同的句子、方面词、字符边界和极性；报告中的历史得分保留了这一划分。学生侧交叉验证只在训练集内进行，以整句为组分折。[历史数据指纹和统计](manifest.json)
