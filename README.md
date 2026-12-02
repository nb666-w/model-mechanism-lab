# Model Mechanism Lab

三个从独立研究中整理的离线实验模块。示例使用合成输入，无需账号、API 密钥、模型权重或原始论文数据。

| 模块 | 研究问题 | 快速运行 |
| --- | --- | --- |
| [Diffusion readout](diffusion/) | 加入注意力特征后，对另一个位置预测翻转的判断是否更准确？比较三个冻结预测器的 AUROC、Brier 分数和对数损失。 | `python -m diffusion.response_eval` |
| [Token scoring](token_scoring/) | 同一候选词紧跟提示文本时，分词是否改变？固定输出，核查取分位置导致的判定差异。 | `python -m token_scoring.audit` |
| [CubeNet coupling](cubenet/) | 多层耦合变换能否通过逆运算恢复输入？用非零权重的合成张量测试往返误差和梯度。 | `python -m cubenet.coupling` |

## Run the tests

Use Python 3.10+ with PyTorch 2.x for all modules. The diffusion and token-scoring tools need only the standard library. CPU is sufficient. From the repository root run:

    python -B -m unittest discover -v

Each module documents the inputs, checks and limitations. The demo results describe toy examples, not performance on the original research benchmarks.

License: [MIT](LICENSE).
