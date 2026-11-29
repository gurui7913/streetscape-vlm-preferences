"""正式跑的参数配置——决定 4 的落地版本。

这份配置是"模型无关、条件无关"的共享超参数——K、主动学习的图结构参数、
拟合参数, 这些不随"跑哪个模型""T1 还是 T2"变化。是否推理 (with_reasoning)
和对应的 max_new_tokens 属于条件级配置, 不在这里, 在同目录的
conditions.py 里按 condition 名字取, 见该文件说明。

除 K 之外全部沿用 Mazeika 论文 (thurstonian_active_learning 默认配置)
的超参数, 这样方法论里可以写"仅 K 值不同, 其余沿用原论文默认超参数"。

K=10 是你确认要按论文原版跑的选择。总耗时不要相信任何硬编码的小时数——
先跑 pipeline/step1_gpu_timing_benchmark.py 测出 Qwen2.5-VL-7B 在你这块
GPU 上的真实单次推理速度, 再决定要不要接受这个时间成本, 或者改小 K。

轮数不是固定值, 由 RoundRunner 按 N (图片数) 自动算出
(target = floor(edge_multiplier*N*log2(N)), 轮数 = ceil((target-初始边数)/
num_edges_per_iteration))。数据清洗完成后正式图片数是 N=474 (527 张原始
图剔除了 46 张非官方志愿者图 + 7 张严重模糊/遮挡, 见
data/manifests/pilot_sf_mission_i100_excluded_53.csv), 算出来是 16 轮,
不是旧文档里可能出现的 "19 轮"(那是清洗前 N=527 的结果) 或 "39 轮"
(那是 N≈1000 时的结果)——都不要混用。
"""

RUN_CONFIG = dict(
    K=10,                        # Legacy baseline defaults; the executed pilot settings are in frozen_design.json.
    degree=2,                    # Initial regular-graph degree.
    edge_multiplier=2.0,         # Target comparison count: 2 * N * log2(N).
    num_edges_per_iteration=500, # Comparison batch size for active selection.
    P=10.0,                      # Lowest percentile of utility-mean differences.
    Q=20.0,                      # Lowest percentile of comparison-degree sums.
    holdout_fraction=0.05,       # Held-out fraction.
    holdout_seed=42,             # Seed for the training/test split, separate from active selection.
    selection_seed=1729,         # Use the same selection seed for the initial graph and subsequent rounds.
                                  
                                  
                                  
                                  
                                  
    system_message="You are a helpful assistant.",
    use_pseudolabels=True,       # Enable the optional inferred-label final fit.
    pseudolabel_confidence_threshold=0.95,
    num_epochs=1000,             # Optimization epochs per fit.
    learning_rate=0.01,
)
