# 微调源码结构与测试

训练、评测和评分命令见[微调手册](../README.md)。本地和 AutoDL 共用以下代码，运行微调无需启动工作台。

| 相对 `finetune/` 的路径 | 职责 |
|---|---|
| `prepare_data.py` | 准备训练数据，排除评测论文 |
| `train_local.py`、`train_autodl.py`、`launcher.py` | 选择工作目录和计算后端，启动训练和断点续训 |
| `core/` | 加载模型和 LoRA，处理提示词、证据、输出格式和断点 |
| `training/common/` | 读取样本，安排批次，配置优化器和学习率 |
| `training/standard/` | 普通微调（`standard`）的显存测试和训练循环 |
| `training/consistency/` | 一致性微调（`consistency`）的显存测试、双视图构造、引用对齐和损失计算 |
| `evaluate.py`、`evaluation/` | 校验评测数据，生成乱序输入，运行推理并计算指标 |
| `compare.py` | 汇总逐题评分并对比各组结果 |
| `tests/` | 检查续训、引用映射和评分逻辑 |

工作目录下的 `training_standard/` 和 `training_consistency/` 用于保存实验输出。同一版本续训时沿用原工作目录和断点路径。

安装微调依赖后，在项目根目录运行以下命令。单元测试使用小模型或构造样本，无需下载底座和数据集。

```shell
python -B -m unittest discover -s finetune/tests -p "test_*.py"
```
