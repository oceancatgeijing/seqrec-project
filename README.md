# 基于 Transformer 的序列推荐模型对比与优化

本项目是一个面向 Amazon Reviews 数据集的序列推荐工程，用于完成 next-item prediction 任务，并在统一实验框架下对比传统推荐、RNN 序列模型和 Transformer 序列模型。

项目不是简单调用开源模型，而是从数据预处理、统一评估协议、负采样训练、模型训练、实验脚本、重排优化到 attention 可解释性分析，搭建了一套可复现、可扩展的 PyTorch 推荐系统实验框架。

## 项目亮点

- 统一实验框架：Popularity、ItemCF、GRU4Rec、SASRec、BERT4Rec 共用数据切分、Top-K 评估、结果保存和实验脚本。
- 工程化结构：使用模块化 Python 代码组织数据、模型、loss、trainer、evaluation、analysis，避免 notebook 式堆叠。
- 标准序列推荐协议：支持 Amazon Reviews CSV / JSON Lines 输入、k-core 过滤、ID 映射、leave-one-out 时间切分。
- 多模型对比：同时覆盖非神经 baseline、GRU 序列模型、单向 Transformer、双向 masked item prediction Transformer。
- 多维消融实验：支持序列长度、负采样策略、loss function、位置编码、mask ratio 等实验。
- 推荐优化模块：实现热门度惩罚和类别多样性重排，支持观察准确率、覆盖率、平均热门度和类别覆盖变化。
- 可解释性分析：支持 SASRec causal attention 和 BERT4Rec bidirectional attention heatmap。

## 目录结构

```text
seqrec-project/
├── README.md
├── requirements.txt
├── configs/
│   ├── popularity.yaml
│   ├── itemcf.yaml
│   ├── gru4rec.yaml
│   ├── sasrec.yaml
│   └── bert4rec.yaml
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── analysis/
│   │   └── attention_visualization.py
│   ├── datasets/
│   │   ├── preprocess.py
│   │   ├── sequence_dataset.py
│   │   └── negative_sampler.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── rerank.py
│   ├── losses/
│   │   ├── bce.py
│   │   ├── bpr.py
│   │   └── ce.py
│   ├── models/
│   │   ├── popularity.py
│   │   ├── itemcf.py
│   │   ├── gru4rec.py
│   │   ├── sasrec.py
│   │   └── bert4rec.py
│   ├── trainers/
│   │   ├── run_baseline.py
│   │   └── train.py
│   └── utils/
│       ├── logger.py
│       └── seed.py
├── scripts/
│   ├── _run_experiment.py
│   ├── run_preprocess.sh
│   ├── train_popularity.sh
│   ├── train_itemcf.sh
│   ├── train_gru4rec.sh
│   ├── train_sasrec.sh
│   ├── train_bert4rec.sh
│   ├── run_all_baselines.sh
│   ├── run_model_comparison.sh
│   ├── run_ablation_seq_len.sh
│   ├── run_ablation_negative_sampling.sh
│   ├── run_ablation_loss.sh
│   ├── run_ablation_position_embedding.sh
│   ├── run_ablation_mask_ratio.sh
│   ├── run_rerank_popularity_penalty.sh
│   ├── run_rerank_category_diversity.sh
│   └── remote/
│       ├── sync_to_remote.sh
│       ├── sync_results_from_remote.sh
│       ├── remote_env_check.sh
│       ├── run_remote_toys_smoke.sh
│       ├── run_remote_toys_tiny.sh
│       ├── run_remote_toys_main_gru4rec.sh
│       ├── run_remote_toys_main_sasrec.sh
│       ├── run_remote_toys_main_bert4rec.sh
│       └── run_remote_toys_main_all.sh
└── results/
    └── aggregate_results.py
```

## 环境安装

```bash
cd seqrec-project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Remote GPU Workflow

本项目推荐采用“本地修改代码、同步到远程 GPU 服务器运行、再拉回结果”的工作流。远程脚本默认使用：

```text
REMOTE_HOST=connect.westc.seetacloud.com
REMOTE_PORT=42232
REMOTE_USER=root
REMOTE_DIR=/root/seqrec-project
```

这些变量可以在脚本顶部修改，也可以用环境变量临时覆盖：

```bash
REMOTE_HOST=your.host REMOTE_PORT=22 bash scripts/remote/sync_to_remote.sh
```

脚本不会保存密码；请使用 SSH key，或在 `ssh` / `rsync` 提示时手动输入密码。

同步项目到远程：

```bash
bash scripts/remote/sync_to_remote.sh
```

登录远程：

```bash
ssh -p 42232 root@connect.westc.seetacloud.com
```

在远程创建环境：

```bash
cd /root/seqrec-project
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

如果 `torch.cuda.is_available()` 为 `False`，说明当前 PyTorch 可能不是 CUDA 版本，需要根据服务器 CUDA 版本安装对应的 PyTorch GPU 包。

检查远程环境和 GPU：

```bash
bash scripts/remote/remote_env_check.sh
```

远程 smoke test，只检查代码、数据下载、预处理和脚本可用性，不跑长训练：

```bash
bash scripts/remote/run_remote_toys_smoke.sh
```

远程 Toys tiny 实验：

```bash
bash scripts/remote/run_remote_toys_tiny.sh
ssh -p 42232 root@connect.westc.seetacloud.com
tail -f /root/seqrec-project/logs/remote_toys_tiny.log
```

远程 RTX 4090 tiny GPU 链路已验证通过，可正常运行 GRU4Rec、SASRec 和 BERT4Rec。Tiny 结果只说明端到端链路可跑，不作为正式性能结论。SASRec 在 GPU 上曾因 left padding、causal mask 和 key padding mask 组合导致全 masked query 并产生 NaN，当前已改为 per-sample attention mask 修复；BERT4Rec tiny 因 full-vocab Cross Entropy 显存开销较大，`configs/toys_bert4rec_tiny.yaml` 中设置 `batch_size: 64`。

远程 Toys main 单模型实验，推荐按 GRU4Rec、SASRec、BERT4Rec 的顺序逐个运行：

```bash
bash scripts/remote/run_remote_toys_main_gru4rec.sh
bash scripts/remote/run_remote_toys_main_sasrec.sh
bash scripts/remote/run_remote_toys_main_bert4rec.sh
```

BERT4Rec main 不建议一开始使用大 batch。RTX 4090 上建议先将 `configs/toys_bert4rec_main.yaml` 的 `training.batch_size` 调为 `64`，如仍 OOM 再降到 `32`，确认显存稳定后再考虑增大 batch。

远程 Toys main 全量实验会依次运行 baseline、GRU4Rec、SASRec、BERT4Rec 并汇总结果；不建议一开始直接 all，建议单模型确认显存和耗时后再使用：

```bash
bash scripts/remote/run_remote_toys_main_all.sh
```

远程查看 GPU：

```bash
watch -n 1 nvidia-smi
```

拉回结果：

```bash
bash scripts/remote/sync_results_from_remote.sh
```

默认只拉回 `results/`。如需拉回 `checkpoints/` 中的 `best_model.pt`：

```bash
bash scripts/remote/sync_results_from_remote.sh --with-checkpoints
```

## 数据处理流程

将 Amazon Reviews 原始交互文件放到 `data/raw/` 下，例如：

```text
data/raw/reviews.jsonl
```

支持 CSV 和 JSON Lines 输入，要求字段包括：

- 必需字段：`user_id`、`item_id`、`timestamp`
- 可选字段：`rating`、`category`、`brand`、`title`
- 兼容 Amazon 常见字段别名：`reviewerID`、`asin`、`unixReviewTime`、`overall`

预处理步骤：

1. 读取原始 CSV / JSON Lines 文件。
2. 删除 `user_id`、`item_id`、`timestamp` 缺失或时间戳非法的记录。
3. 按 `user_id` 分组，并按 `timestamp` 升序排序。
4. 迭代执行 user/item k-core 过滤，默认 5-core。
5. 将 `user_id` 映射为从 0 开始的连续整数。
6. 将 `item_id` 映射为从 1 开始的连续整数，保留 0 作为 padding id。
7. 构建用户行为序列。
8. 使用 leave-one-out 时间切分：最后一个行为为 test，倒数第二个行为为 valid，其余为 train。
9. 保存训练数据、映射表、热门度、统计信息和可选 item 元数据。

`AvgPop@K` 和热门度惩罚默认使用训练集切分后的 `item_popularity_train.json`，避免把 valid/test 目标 item 的出现次数泄漏到评估阶段。若需要分析全量数据分布，可查看 `item_popularity_all.json`。

当前 item vocabulary 基于 k-core 过滤后的全量交互构建，这是 transductive recommendation evaluation 中常见的实验设置：评估阶段已知候选物品集合，但不会使用 valid/test 目标 item 的 popularity 统计来计算 `AvgPop@K` 或热门度惩罚。

运行命令：

```bash
bash scripts/run_preprocess.sh configs/sasrec.yaml
python -m src.datasets.preprocess --config configs/sasrec.yaml
```

预处理输出：

```text
data/processed/
├── train.pkl
├── valid.pkl
├── test.pkl
├── user2id.json
├── item2id.json
├── id2item.json
├── item_popularity_train.json  # 默认用于 AvgPop@K 和热门度惩罚
├── item_popularity_all.json    # 仅用于离线数据分布分析
├── item_popularity.json        # 兼容旧入口，内容同 train-only popularity
├── dataset_stats.json
├── item_category.json      # 如果原始数据包含 category
└── item_metadata.json      # 如果原始数据包含 title/category/brand
```

## 数据集统计

当前仓库未包含真实 Amazon Reviews 处理后的 `dataset_stats.json`，因此不在 README 中编造统计结果。运行预处理后可查看：

```bash
cat data/processed/dataset_stats.json
```

统计模板：

| 指标 | 数值 |
| --- | --- |
| 用户数 | 待运行预处理 |
| 物品数 | 待运行预处理 |
| 交互数 | 待运行预处理 |
| 平均序列长度 | 待运行预处理 |
| 最大序列长度 | 待运行预处理 |
| 最小序列长度 | 待运行预处理 |
| 稀疏度 | 待运行预处理 |

## 模型介绍

### Popularity

全局热门度 baseline。根据训练集中 item 出现频次排序，对所有用户返回相同热门列表，评估时过滤用户历史已交互物品。该模型用于衡量数据集中 popularity bias 的强弱。

### ItemCF

基于 item-item 共现矩阵的协同过滤 baseline。项目支持 `cosine` 和 `iuf` 两种相似度，并支持根据用户最近 `top_n_recent` 个行为聚合相似 item 分数。

### GRU4Rec

使用 item embedding 和 GRU 建模用户行为序列，取最后一个有效 hidden state 表示用户兴趣。支持 dot product 或 linear projection 对候选 item 打分，训练时支持 BCE / BPR / CE 目标和负采样。

### SASRec

单向 Transformer 序列推荐模型。使用 learnable / sinusoidal / none 位置编码和 causal attention mask，保证当前位置只能关注历史 item，避免未来信息泄漏。支持对每个位置预测下一个 item，并支持 BCE / BPR / CE 训练目标。

### BERT4Rec

双向 Transformer 序列推荐模型。使用特殊 `[MASK]` item id 和 masked item prediction 训练任务，不使用 causal mask。训练时随机 mask 序列中的 item，并预测原始 item；评估时采用 append final `[MASK]` 协议，即在用户历史序列末尾添加 `[MASK]` 来预测下一个 item。

### Mamba4Rec

基于 Selective State Space Model 的序列推荐模型，参考官方 [Mamba4Rec](https://github.com/chengkai-liu/Mamba4Rec) 实现，将 item embedding、Mamba block、残差 LayerNorm 和 FFN 结构适配到本项目统一训练与评估框架。Mamba4Rec 需要额外 CUDA 扩展依赖，建议在 GPU 服务器上安装 `requirements-mamba.txt` 后运行。

## 训练与评估命令

传统 baseline：

```bash
bash scripts/train_popularity.sh configs/popularity.yaml
bash scripts/train_itemcf.sh configs/itemcf.yaml
python -m src.trainers.run_baseline --config configs/popularity.yaml
python -m src.trainers.run_baseline --config configs/itemcf.yaml
```

神经序列模型：

```bash
bash scripts/train_gru4rec.sh configs/gru4rec.yaml
bash scripts/train_sasrec.sh configs/sasrec.yaml
bash scripts/train_bert4rec.sh configs/bert4rec.yaml

python -m src.trainers.train --config configs/gru4rec.yaml
python -m src.trainers.train --config configs/sasrec.yaml
python -m src.trainers.train --config configs/bert4rec.yaml
```

## Amazon All Beauty Debug Experiment

本项目提供一套可复现的真实数据 debug 流程，用于先跑通 Amazon Reviews 2018 的 All Beauty 5-core 数据集。该数据集文件为 `All_Beauty_5.json.gz`，推荐保存到 `data/raw/All_Beauty_5.json.gz`。它适合验证真实数据端到端流程；后续可再扩展到 `Toys_and_Games_5.json.gz` 和 `Sports_and_Outdoors_5.json.gz`。

下载数据：

```bash
bash scripts/download_beauty.sh
```

一键 debug：

```bash
bash scripts/run_beauty_all_debug.sh
```

单独运行：

```bash
bash scripts/run_beauty_preprocess.sh
bash scripts/run_beauty_baselines.sh
bash scripts/run_beauty_debug_models.sh
bash scripts/run_beauty_sasrec_debug_ce.sh
python scripts/collect_beauty_debug_results.py
```

对应配置文件：

```text
configs/beauty_popularity.yaml
configs/beauty_itemcf.yaml
configs/beauty_gru4rec_debug.yaml
configs/beauty_sasrec_debug.yaml
configs/beauty_sasrec_debug_ce.yaml
configs/beauty_bert4rec_debug.yaml
```

输出位置：

```text
data/processed_beauty/dataset_stats.json
results/beauty_debug_popularity/metrics.json
results/beauty_debug_itemcf/metrics.json
results/beauty_debug_gru4rec/metrics.json
results/beauty_debug_sasrec/metrics.json
results/beauty_debug_sasrec_ce/metrics.json
results/beauty_debug_bert4rec/metrics.json
results/beauty_debug_summary.csv
results/beauty_debug_summary.md
checkpoints/beauty_debug/
```

Debug 配置只用于验证数据处理、训练、评估、保存结果的链路是否跑通，不代表正式实验结论。All Beauty 经过本项目二次 5-core 后 item 数可能很少；当前 debug 处理中只有 49 个 item，因此 `num_negative_samples=99` 实际无法满足，评估会接近小 catalog 的 full ranking over unseen items。正式模型对比应优先使用 `Toys_and_Games_5.json.gz`、`Sports_and_Outdoors_5.json.gz` 等 item 数更大的子集。

每个 `metrics.json` 都会记录 evaluation protocol 统计字段，例如 `avg_num_negatives`、`insufficient_negative_ratio`、`avg_candidate_size` 和 `full_ranking`。如果 `insufficient_negative_ratio` 很高，说明 sampled evaluation 不再是标准 `1 positive + N negatives` 协议，解释 HR/NDCG/MRR 时应保持谨慎。

All Beauty 的 review 文件通常没有 `category`、`brand`、`title` 字段；预处理不会报错，类别多样性重排会自动跳过，attention 可视化也会退化为展示 item id。

## Amazon Toys Main Experiment

All Beauty 用于 debug 的主要原因是数据小、链路验证快；但它经过二次 5-core 后 item 数可能只有几十个，无法支撑标准 `1 positive + 99 negatives` sampled evaluation。正式模型对比建议使用 item 数更大的 Amazon Reviews 2018 子集，例如 `Toys_and_Games_5.json.gz` 或 `Sports_and_Outdoors_5.json.gz`。Toys and Games 通常更适合作为第一组正式 sampled evaluation 实验，因为 item catalog 更大，`insufficient_negative_ratio` 应显著低于 All Beauty。

下载数据：

```bash
bash scripts/download_toys.sh
```

预处理：

```bash
bash scripts/run_toys_preprocess.sh
cat data/processed_toys/dataset_stats.json
```

运行 baseline：

```bash
bash scripts/run_toys_baselines.sh
```

运行深度模型主实验：

```bash
bash scripts/run_toys_main_models.sh
```

运行 Mamba4Rec：

```bash
pip install -r requirements-mamba.txt
bash scripts/run_toys_tiny_mamba4rec.sh
bash scripts/run_toys_main_mamba4rec.sh
```

一键运行完整主实验：

```bash
bash scripts/run_toys_main_all.sh
```

对应配置文件：

```text
configs/toys_popularity_main.yaml
configs/toys_itemcf_main.yaml
configs/toys_gru4rec_main.yaml
configs/toys_sasrec_main.yaml
configs/toys_bert4rec_main.yaml
configs/toys_mamba4rec_main.yaml
```

结果汇总：

```bash
python scripts/collect_toys_main_results.py
python scripts/collect_toys_final_results.py
```

输出位置：

```text
data/processed_toys/dataset_stats.json
results/toys_main_popularity/metrics.json
results/toys_main_itemcf/metrics.json
results/toys_main_gru4rec/metrics.json
results/toys_main_sasrec/metrics.json
results/toys_main_bert4rec/metrics.json
results/toys_main_mamba4rec/metrics.json
results/toys_main_summary.csv
results/toys_main_summary.md
results/toys_final_summary.csv
results/toys_final_summary.md
checkpoints/toys_main/
```

每个 `metrics.json` 的 `valid` 和 `test` 都包含 evaluation protocol 统计字段：`num_evaluated_users`、`requested_num_negatives`、`avg_num_negatives`、`insufficient_negative_ratio`、`avg_candidate_size` 等。正式 sampled evaluation 中，应重点检查 `insufficient_negative_ratio` 是否接近 0；如果该值很高，说明实际候选负样本不足，结果不再是标准 `1 positive + 99 negatives`，应按小 catalog sampled/full-ranking 近似谨慎解释。

`toys_*_main.yaml` 是默认 strict main 配置。项目也提供 `configs/toys_gru4rec_main_fast.yaml` 和 `configs/toys_sasrec_main_fast.yaml` 作为工程加速对照，它们仍使用全量训练数据和全量 evaluation，但开启 `training.fast_negative_sampling: true`。因此 main_fast 的训练负采样协议与 strict main 略有不同，README、简历或报告中应明确区分，正式结论优先以 strict main 为准。

远程启动 main_fast 脚本只作为备用，不会自动运行：

```bash
bash scripts/remote/run_remote_toys_main_fast_gru4rec.sh
bash scripts/remote/run_remote_toys_main_fast_sasrec.sh
```

## Amazon Toys Debug Experiment

Toys debug 实验只用于深度模型链路验证，不作为正式性能结论。Debug 配置使用更小模型、`epochs: 3`，并设置 `evaluation.max_eval_users: 5000`，在 valid/test 上固定随机种子抽样最多 5000 个用户评估，以降低调试成本。正式结果仍以 `toys_*_main.yaml` 配置为准，main 配置不设置 `max_eval_users`，会评估全量用户。

推荐顺序：

```bash
bash scripts/run_toys_baselines.sh
python scripts/collect_toys_main_results.py

bash scripts/run_toys_debug_models.sh
python scripts/collect_toys_debug_results.py
```

也可以单独运行某个 debug 模型：

```bash
bash scripts/run_toys_debug_gru4rec.sh
bash scripts/run_toys_debug_sasrec.sh
bash scripts/run_toys_debug_bert4rec.sh
```

输出位置：

```text
results/toys_debug_gru4rec/metrics.json
results/toys_debug_sasrec/metrics.json
results/toys_debug_bert4rec/metrics.json
results/toys_debug_summary.csv
results/toys_debug_summary.md
checkpoints/toys_debug/
```

Debug metrics 中可查看 `max_eval_users`、`actual_eval_users_before_sampling` 和 `num_evaluated_users`，确认评估抽样是否按预期执行。

## Toys Tiny CPU/GPU Debug Experiment

Toys tiny 配置用于快速验证 baseline、GRU4Rec、SASRec、BERT4Rec 的端到端链路，不代表正式性能。它在训练阶段启用 `training.max_train_users=20000`、`training.max_train_examples=100000`，在评估阶段启用 `evaluation.max_eval_users=5000`，并使用 `training.fast_negative_sampling: true` 加速负采样。Main 配置不使用这些采样限制，正式实验建议在 GPU 或服务器上运行 `toys_*_main.yaml`。

运行 tiny baseline：

```bash
bash scripts/run_toys_tiny_baselines.sh
```

单独验证 GRU4Rec tiny：

```bash
bash scripts/run_toys_tiny_gru4rec.sh
```

运行全部 tiny 深度模型：

```bash
bash scripts/run_toys_tiny_models.sh
```

汇总 tiny 结果：

```bash
python scripts/collect_toys_tiny_results.py
```

输出位置：

```text
results/toys_tiny_popularity/metrics.json
results/toys_tiny_itemcf/metrics.json
results/toys_tiny_gru4rec/metrics.json
results/toys_tiny_sasrec/metrics.json
results/toys_tiny_bert4rec/metrics.json
results/toys_tiny_summary.csv
results/toys_tiny_summary.md
checkpoints/toys_tiny/
```

检查 `metrics.json` 时，关注 evaluation protocol 字段：`num_evaluated_users`、`requested_num_negatives`、`avg_num_negatives`、`insufficient_negative_ratio`、`avg_candidate_size`；同时关注 train sampling 字段：`original_num_train_users`、`used_num_train_users`、`original_num_train_examples`、`used_num_train_examples`、`fast_negative_sampling`。如果 tiny 结果正常，再切换到 main 配置做正式实验。

当前 tiny 结果来自远程 RTX 4090 GPU 验证。BERT4Rec tiny 的 CE masked item prediction 需要对 78k 级 item vocabulary 做全词表分类，因此 tiny 配置中使用 `batch_size: 64` 控制显存。

| model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | MRR@10 | Coverage@10 | AvgPop@10 | num_evaluated_users | requested_num_negatives | avg_num_negatives | insufficient_negative_ratio | avg_candidate_size | used_num_train_examples | used_num_train_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.234200 | 0.160951 | 0.344600 | 0.196644 | 0.491800 | 0.233729 | 0.151535 | 0.135932 | 92.640380 | 5000 | 99 | 99.000000 | 0.000000 | 100.000000 |  |  |
| ItemCF | 0.211600 | 0.192254 | 0.236400 | 0.200038 | 0.283600 | 0.211778 | 0.188805 | 0.180952 | 28.695920 | 5000 | 99 | 99.000000 | 0.000000 | 100.000000 |  |  |
| GRU4Rec | 0.060200 | 0.035709 | 0.113200 | 0.052563 | 0.219000 | 0.078890 | 0.034536 | 0.154229 | 22.680860 | 5000 | 99 | 99.000000 | 0.000000 | 100.000000 | 100000 | 20000 |
| SASRec | 0.029600 | 0.018879 | 0.059200 | 0.028282 | 0.119400 | 0.043304 | 0.019155 | 0.154152 | 28.190440 | 5000 | 99 | 99.000000 | 0.000000 | 100.000000 | 20000 | 20000 |
| BERT4Rec | 0.179400 | 0.125366 | 0.265400 | 0.153088 | 0.390400 | 0.184457 | 0.118994 | 0.137916 | 70.682800 | 5000 | 99 | 99.000000 | 0.000000 | 100.000000 | 20000 | 20000 |

## Performance and Observability

长时间运行 Toys main 时，validation/test 可能比预期更安静，因为 evaluation 是在全量用户上逐用户打分。可以通过 `evaluation.log_interval` 开启进度日志；例如 Toys main 配置使用 `log_interval: 10000`，每评估 10000 个用户输出一次 split 名称、已评估用户数、耗时和 users/s。该配置只影响可观测性，不改变候选构造、采样逻辑或指标计算。

CPU 侧主要瓶颈通常来自：

- strict negative sampling：逐样本排除用户已交互 item；
- per-user evaluation：每个用户构造候选集并单独调用打分函数；
- Python loops：候选构造、负采样和指标前处理仍有较多 Python 循环。

当前代码对 strict random 负采样做了低风险优化：在 `fast_negative_sampling: false` 且 `negative_sampling_strategy: random` 时，使用严格 rejection sampling，仍排除用户历史 item 和 target item，且多负样本时避免重复，但不再为每个样本扫描完整 item vocabulary。`fast_negative_sampling: true` 仍保留为显式加速开关，用于 tiny/debug 或 main_fast 对照。

GPU 远程 main 配置可使用 DataLoader 性能参数：

```yaml
training:
  num_workers: 4
  pin_memory: true
  persistent_workers: true
```

当 `num_workers: 0` 时，代码会自动关闭 `persistent_workers`，避免 PyTorch 报错。CPU tiny 配置保持 `num_workers: 0`，便于本地快速验证。

后续更进一步的性能优化方向是 batched GPU evaluator：一次性为多个用户构造候选矩阵并批量打分。当前版本优先保持指标逻辑稳定，没有强行重写 evaluator 的批量路径。

统一评估指标：

- `HR@K`
- `NDCG@K`
- `MRR@K`
- `Coverage@K`
- `AvgPop@K`
- `CategoryCoverage@K`，仅在存在 item category 信息时输出

## 实验结果表格

当前 `results/` 目录下没有模型对比和消融实验 CSV，因此以下为结果模板。运行对应脚本后会生成 CSV，可用 `results/aggregate_results.py` 聚合为 Markdown。

### 模型对比

运行：

```bash
bash scripts/run_model_comparison.sh
```

结果文件：`results/model_comparison.csv`

| Model | HR@10 | NDCG@10 | MRR@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| Popularity | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| ItemCF | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| GRU4Rec | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| SASRec | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| BERT4Rec | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

### 序列长度消融

运行：

```bash
bash scripts/run_ablation_seq_len.sh
```

结果文件：`results/ablation_seq_len.csv`

| Model | max_seq_len | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| GRU4Rec | 10 / 20 / 50 / 100 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| SASRec | 10 / 20 / 50 / 100 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| BERT4Rec | 10 / 20 / 50 / 100 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

### 负采样策略消融

运行：

```bash
bash scripts/run_ablation_negative_sampling.sh
```

结果文件：`results/ablation_negative_sampling.csv`

| Model | Strategy | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| GRU4Rec / SASRec | random | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| GRU4Rec / SASRec | popular | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| GRU4Rec / SASRec | mixed | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

### Loss Function 消融

运行：

```bash
bash scripts/run_ablation_loss.sh
```

结果文件：`results/ablation_loss.csv`

| Model | Loss | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| GRU4Rec / SASRec | BCE | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| GRU4Rec / SASRec | BPR | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| GRU4Rec / SASRec / BERT4Rec | CE | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

### 位置编码消融

运行：

```bash
bash scripts/run_ablation_position_embedding.sh
```

结果文件：`results/ablation_position_embedding.csv`

| Model | Position Encoding | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| SASRec / BERT4Rec | none | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| SASRec / BERT4Rec | learnable | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| SASRec / BERT4Rec | sinusoidal | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

### Mask Ratio 消融

运行：

```bash
bash scripts/run_ablation_mask_ratio.sh
```

结果文件：`results/ablation_mask_ratio.csv`

| Model | mask_ratio | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| BERT4Rec | 0.1 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| BERT4Rec | 0.2 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| BERT4Rec | 0.4 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| BERT4Rec | 0.6 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

聚合 CSV 为 Markdown：

```bash
python results/aggregate_results.py \
  results/model_comparison.csv \
  results/ablation_seq_len.csv \
  results/ablation_negative_sampling.csv \
  results/ablation_loss.csv \
  results/ablation_position_embedding.csv \
  results/ablation_mask_ratio.csv \
  --output results/summary.md
```

## 优化实验

### 热门度惩罚

为缓解热门物品过度推荐，在模型打分后加入热门度惩罚：

```text
final_score = model_score - alpha * log(1 + item_popularity)
```

其中 `item_popularity` 默认来自训练集统计 `item_popularity_train.json`，避免测试期信息泄漏；`alpha = 0` 表示不启用惩罚。实验脚本默认对 `0, 0.01, 0.05, 0.1` 进行对比。

```bash
bash scripts/run_rerank_popularity_penalty.sh
```

结果文件：`results/rerank_popularity_penalty.csv`

| alpha | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- |
| 0 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| 0.01 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| 0.05 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| 0.1 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

### 类别多样性重排

如果预处理阶段保存了 `item_category.json`，评估阶段可以启用类别多样性重排，减少连续推荐同类别 item，并输出 `CategoryCoverage@K`。如果没有 category 字段，该功能会自动跳过。

```bash
bash scripts/run_rerank_category_diversity.sh
```

结果文件：`results/rerank_category_diversity.csv`

| Model | CategoryCoverage@10 | HR@10 | NDCG@10 | Coverage@10 | AvgPop@10 |
| --- | --- | --- | --- | --- | --- |
| SASRec | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |
| BERT4Rec | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 | 待运行实验 |

## Attention 可解释性分析

SASRec 使用 causal attention，可观察模型预测下一个 item 时主要关注哪些历史行为。BERT4Rec 使用 bidirectional attention，评估时采用 append final `[MASK]` 协议，并观察末尾 `[MASK]` 位置关注的历史行为。

```bash
python -m src.analysis.attention_visualization \
  --checkpoint results/sasrec/best_model.pt \
  --metadata-dir data/processed \
  --user-id 0 \
  --top-k 10
```

输出：

- attention heatmap：`results/figures/attention_user_{user_id}.png`
- JSON 摘要：`results/figures/attention_user_{user_id}.json`
- 模型预测 Top-K item
- attention 最大的历史 item

如果没有 `title` 或 `category` 字段，脚本会自动使用 item id 展示。

## 结论分析

由于当前仓库没有完整实验 CSV，本节不写具体数值结论。运行完整实验后，可重点分析以下问题：

- 传统 Popularity / ItemCF 与神经序列模型在 HR、NDCG、MRR 上的差距。
- GRU4Rec 与 SASRec 的差异，尤其是长序列场景下自注意力是否更有优势。
- BERT4Rec 的 masked item prediction 是否优于单向 next-item prediction，及其对 `mask_ratio` 的敏感性。
- 热门度惩罚是否降低 `AvgPop@K`，同时是否提升 `Coverage@K`。
- 类别多样性重排是否提升 `CategoryCoverage@K`，以及对 HR/NDCG 的影响是否可接受。
- Attention heatmap 中模型是否真正关注了用户近期或语义相关的历史行为。

## 后续优化方向

- 支持更多 Amazon Reviews 类目，并加入跨类目实验。
- 增加 full-ranking 大规模评估加速，例如分块 scoring、Faiss 或 ANN 检索。
- 引入更细粒度负采样策略，例如 in-batch negatives、hard negative mining。
- 支持更多序列推荐模型，例如 Caser、NextItNet、FDSA、DuoRec。
- 增加超参数搜索和多随机种子实验，输出均值和方差。
- 增加训练过程可视化，包括 loss 曲线、指标曲线和 attention 动态分析。
- 将 rerank 模块扩展为多目标优化，联合准确率、多样性、新颖性和公平性。

## 中文简历项目经历

- 基于 PyTorch 搭建序列推荐统一实验框架，完成 Amazon Reviews 数据预处理、5-core 过滤、ID 映射、leave-one-out 切分和 Top-K 评估流程。
- 实现并对比 Popularity、ItemCF、GRU4Rec、SASRec、BERT4Rec 五类模型，统一支持 HR@K、NDCG@K、MRR@K、Coverage@K、AvgPop@K 等指标。
- 设计可配置训练框架，支持 BCE、BPR、Cross Entropy 多种 loss，支持负采样策略、early stopping、best checkpoint 保存和测试集自动评估。
- 实现热门度惩罚与类别多样性重排模块，分析推荐准确率、覆盖率、平均热门度和类别覆盖之间的权衡。
- 增加 SASRec / BERT4Rec attention 可解释性分析，生成用户级 attention heatmap、Top-K 推荐和关键历史行为解释结果。
