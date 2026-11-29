# 街景 Pair Graph VLM 正式实验（SVI_Pair_Graph_VLM_Experiment）

这个文件夹是自包含的：图片、代码、Mazeika 打过补丁的仓库、参数配置全部
在里面，不依赖任何这个文件夹之外的路径。整个传到 Google Drive 就能跑。

**每个模型一份独立的 notebook**，不要在一个 notebook 里切换模型——
Colab 一个 GPU 会话通常只塞得下一个 7B~9B 级别的模型，换模型本来就要开
新会话，独立 notebook 能让每个模型的运行记录、报错、断点续跑状态互不干扰。

## 文件夹里有什么

```
02_SVI_Pair_Graph_VLM_Experiment/
├── README_START_HERE.md          本文件
├── notebooks/
│   ├── 运行_Qwen2.5VL_7B.ipynb        ← Qwen2.5-VL-7B 的运行入口 (已冒烟测试, 未跑正式实验)
│   └── 运行_GLM4.1V_9B_Base.ipynb     ← GLM-4.1V-9B-Base 的运行入口 (还没跑过一次)
├── requirements_colab.txt        Colab 里要装的依赖 (两个模型共用)
├── compute_utilities/            Mazeika 论文开源代码原样目录结构 (含补丁:
│                                  支持图片、去掉了 vllm 硬依赖、支持逐条
│                                  落盘续跑——具体改了哪几行见下面"代码改动清单")
├── extensions/                   我们自己新增的全部代码, 论文原仓库里没有
│   ├── pipeline/                 模型无关的共享基础设施 (换模型不用改这里)
│   │   ├── build_options.py          清洗后的图 -> options_list
│   │   ├── response_store.py         逐条落盘 + 幂等去重 (含 raw_text 原始输出)
│   │   ├── round_runner.py           驱动作者真实函数, 断点续跑
│   │   └── step0_local_smoke_test.py 本地验证脚本 (假模型, 不需要 GPU, 建议先跑这个)
│   ├── config/
│   │   ├── run_config.py         K=10 等论文默认超参数 (模型无关、条件无关)
│   │   └── conditions.py         T1/T2/T3 的 with_reasoning + max_new_tokens
│   │                              (模型无关——换条件不用换模型, 也不用新建文件夹)
│   └── models/                   按模型分文件夹, 每个模型的推理代码和
│       │                          正式实验入口互相独立, 结果也各存各的
│       ├── qwen25vl_7b/
│       │   ├── agent.py                   Qwen2.5-VL-7B 推理包装层 (真正调用模型的地方)
│       │   ├── run_pilot.py               这个模型的正式实验入口
│       │   └── step1_gpu_timing_benchmark.py 这个模型的真实推理速度测试
│       └── glm41v_9b_base/
│           ├── agent.py                   GLM-4.1V-9B-Base 推理包装层 (真正调用模型的地方)
│           ├── run_pilot.py               这个模型的正式实验入口
│           └── step1_gpu_timing_benchmark.py 这个模型的真实推理速度测试
├── data/
│   ├── images_forward_only/      474 张清洗后的真实街景图 (forward 朝向,
│   │                              527 张原始图剔除了 46 张非官方志愿者图 +
│   │                              7 张严重模糊/遮挡图)
│   ├── manifests/                final_manifest.csv (完整QA证据链) +
│   │                              excluded_53.csv (排除清单) + 道路等级/街道名
│   └── options_list_474.json     已经生成好的 options (相对路径, 可移植,
│                                   所有模型共用同一份, 不用重新生成)
└── results/                      跑完的结果存这里, 按模型 -> 条件两层分文件夹
    ├── qwen25vl_7b/
    │   ├── t1/
    │   │   ├── final_utilities.json
    │   │   ├── final_metrics.json
    │   │   └── rounds/round_XXX/{summary.json, utilities.json, edges.json, responses.csv}
    │   └── t2/                    结构跟 t1 一样, 还没有任何真实结果
    └── glm41v_9b_base/
        └── t1/                    结构跟上面一样, 还没有任何真实结果
```

**T1/T2/T3 是跑的时候传的参数, 不是文件夹, 更不是新建 notebook 的理由**：
Mazeika 论文原版代码从一开始就把"是否推理"设计成一个 `with_reasoning`
布尔参数（`compute_utilities/templates.py` 里连推理模式的 prompt 模板都
已经现成写好了），我们只是把这个参数正确地接到了多模态图片流程上——
`run_pilot.main(condition="t1")` 换成 `condition="t2"`，同一个模型、
同一份代码、同一个 notebook，prompt 措辞、答案解析规则、生成的
`max_new_tokens` 会自动跟着换，结果自动分别存进 `results/<模型>/t1/`
和 `results/<模型>/t2/`，不会互相覆盖。真正需要新建
`extensions/models/<模型名>/` 文件夹的场景，只有"确实要换一个新的模型
checkpoint"，跟 T1/T2/T3 这个轴完全无关。T3（原生推理模型，比如
GLM-4.1V-9B-Thinking）目前还没有配置，等真的要接入这类模型时再在
`extensions/config/conditions.py` 里补上，具体原因见该文件头注释。

**`compute_utilities/` vs `extensions/` 这两个文件夹的区别**：前者是 Mazeika
论文开源仓库的代码，我们只打了补丁（环境适配 + 支持图片输入），核心算法
(Thurstonian 拟合、主动学习选边、聚合、holdout 验证等) 一行没改；后者是
论文仓库里完全没有的、我们为了把这套方法跑在街景图片上而新写的全部代码。
两者的详细对照表见 `06_Writing/03_10Day_Sprint/PAIR_GRAPH_VLM_EXPERIMENT_WALKTHROUGH_CN.md`。

**为什么是 GLM-4.1V-9B-Base，不是 GLM-4.1V-9B-Thinking**：`-Thinking` 是
强化学习过的"思考模型"，大概率不管 prompt 怎么要求都会先输出一段推理，
做不出干净的 T1（只选择，不推理），只适合放在以后的 T2/T3 条件下。
`-Base` 是同一模型家族里没有做思考范式强化学习的版本，才能跟
Qwen2.5-VL-7B 在同一个 T1 条件下公平对比。**但 `-Base` 官方模型卡明确说
面向"进一步研究和微调"，不是直接部署对话场景**——它能不能像 Qwen 那样
稳定输出干净的 A/B，现在没有依据，完全靠冒烟测试的真实输出判断，见下面
"已知的开放问题"。

**再加新模型（比如 Llama、InternVL）怎么做**：在 `extensions/models/` 下
新建一个同结构的文件夹，照抄某个现有模型 `agent.py` 的接口写一份新的推理
包装层（图片输入格式、chat template 调用方式因模型而异，动手前先查官方
模型卡的推理示例代码，不要直接照搬别的模型的假设），在 `notebooks/` 下
复制一份 `运行_<模型名>.ipynb`，只改 `sys.path.insert()` 里的模型文件夹名——
`extensions/pipeline/`、`extensions/config/` 完全不用动，结果自动存进
独立的 `results/<模型名>/<条件>/`，不会互相覆盖。

## 模型生成的答案存在哪里——逐条 CSV，不会丢

每问完一条，立刻追加写进对应轮次的 CSV，不等一批问完：

```
results/<模型名>/<条件>/rounds/round_000/responses.csv
results/<模型名>/<条件>/rounds/round_001/responses.csv
...
```

每一行是一次真实的模型调用，6 列：

```
A_id, B_id, direction, repetition, response, raw_text
```

`response` 是解析后的 `A`/`B`/`unparseable`（参与效用拟合的就是这一列）；
`raw_text` 是模型没经过任何加工的完整原始输出（审计/调试用，不参与计算）。

## 在 Colab 里怎么跑

### 第 0 步（可选，但强烈建议）：本地先验证一次逻辑

如果你有本地 Python 环境，不需要 GPU，跑这个确认整个链路没问题（模型无关，
两个模型共用同一个验证脚本）：

```bash
python extensions/pipeline/step0_local_smoke_test.py
```

### 第 1 步：上传到 Drive，打开对应模型的 notebook

跟你之前几批实验一样的传法：把整个 `20260831` 日期文件夹传到
`MyDrive/Essay_Experiment/` 下面（内部结构原样保留，不要只传这一个子文件夹）。
本文件夹在 Drive 里的完整路径会是：

```
MyDrive/Essay_Experiment/20260831/02_SVI_Pair_Graph_VLM_Experiment
```

要跑哪个模型就打开 `notebooks/` 文件夹里对应的 notebook——
`运行_Qwen2.5VL_7B.ipynb` 或 `运行_GLM4.1V_9B_Base.ipynb`，两者的 cell
结构完全一样，只是 `sys.path.insert()` 指向的模型文件夹不同。notebook
里第一步的 `os.chdir()` 用的是写死的项目根目录绝对路径，跟 notebook
文件本身放在哪个子文件夹无关，不用担心路径对不上。以下步骤以 Qwen 为例，
GLM 把路径里的 `qwen25vl_7b` 换成 `glm41v_9b_base` 即可：

```python
from google.colab import drive
drive.mount('/content/drive')

import os
os.chdir('/content/drive/MyDrive/Essay_Experiment/20260831/02_SVI_Pair_Graph_VLM_Experiment')
```

### 第 2 步：装依赖

```bash
!pip install -r requirements_colab.txt
```

两个模型共用同一份 `requirements_colab.txt`；GLM-4.1V 不需要额外专用包
（不像 Qwen 需要 `qwen-vl-utils`），只要 transformers 装的是能识别
`Glm4vForConditionalGeneration` 的版本（源码安装的 main 分支已经确认包含）。

### 第 3 步：先测真实速度，不要直接信估算的小时数

GLM 是 9B、跟 Qwen 的 7B 不同架构，**两个模型的耗时必须分别实测，不能互相套用**；
T1/T2 的耗时也必须分别测，T2 要多推理一段文字，明显比 T1 慢：

```python
import sys
sys.path.insert(0, 'extensions/models/qwen25vl_7b')  # 或 'extensions/models/glm41v_9b_base'
import step1_gpu_timing_benchmark as bench
await bench.main(n_samples=30, with_reasoning=False)  # T1；测 T2 就传 with_reasoning=True
```

会打印每次调用的真实耗时，最后按 K=10 / K=5 / K=1 三档给出用**实测速度**
重新算出来的完整实验小时数。这一步本身只占几分钟。

### 第 4 步：跑

**必须在 notebook cell 里用 `await` 跑，不要用 `!python run_pilot.py`**——冒烟测试那一步需要你手动确认输出格式，`!python` 起的子进程接不到你在 notebook 里的键盘输入。

```python
import sys
sys.path.insert(0, 'extensions/models/qwen25vl_7b')  # 或 'extensions/models/glm41v_9b_base'
import run_pilot
result = await run_pilot.main(condition="t1")  # 换成 "t2" 就是推理模式, 同一份代码
```

跑起来之后会依次发生：

1. 读 474 条 options（几秒，已经是清洗完的干净数据集）
2. 按 condition 加载模型（几分钟，真正占显存的一步；T2 的 `max_new_tokens` 比 T1 大得多，见 `extensions/config/conditions.py`——如果第 3 步已经跑过，这里会重新加载一次，是正常的，两个脚本各自独立）
3. **冒烟测试**：拿 1 对真图问一次（prompt 和解析规则会跟着 condition 变），打印模型的完整原始输出，让你确认解析函数（`extensions/models/<模型名>/agent.py` 里的 `_extract_choice`）读出来的 A/B 对不对。**GLM 这一步比 Qwen 更重要**，见下面"已知的开放问题"。输入 `yes` 才会继续；如果解析结果不对，先退出去改那个函数
4. **正式实验**：K=10，N=474 时按论文公式是 **16 轮**主动学习（不是清洗前 N=527 的"19轮"，也不是 N≈1000 时的"39轮"，见 `extensions/config/run_config.py` 注释；轮数只取决于 N/K，跟 condition 无关）。这一步会跑很久，具体多久看第 3 步的实测结果。中途 Colab 断线**直接重新执行同一段代码即可**——`round_runner` 会自动跳过已经问过的问题，只补问缺的部分，不会重新选边、不会丢失已有答案

### 第 5 步：断线之后怎么办

Colab 断开重连后，重新执行（换成对应模型的 notebook 里的版本，**condition 必须和第 4 步用的一致**）：

```python
import sys
sys.path.insert(0, 'extensions/models/qwen25vl_7b')  # 或 'extensions/models/glm41v_9b_base'
import importlib, run_pilot
importlib.reload(run_pilot)
result = await run_pilot.main(condition="t1", skip_smoke_test_confirmation=True)  # 已经确认过格式, 不用再问一次
```

会自动从上次停的地方接着跑。进度可以在 `results/<模型名>/<条件>/rounds/` 里看到每一轮的 `summary.json`。

## 结果在哪

- `results/<模型名>/<条件>/final_utilities.json` —— 每张图的最终效用值 (mu)
- `results/<模型名>/<条件>/final_metrics.json` —— 训练集 log loss / accuracy
- `results/<模型名>/<条件>/rounds/round_XXX/summary.json` —— 每一轮的进度和指标 (画收敛曲线用这个)
- `results/<模型名>/<条件>/rounds/round_XXX/responses.csv` —— 每一条问答的原始记录 (见上面"模型生成的答案存在哪里")

## 已知的开放问题（还没有真机验证）

**Qwen2.5-VL-7B**：`_extract_choice()` 已经在 1 个真实样本上验证过——原始
输出是干净的 `'A'`，解析结果也是 `A`，对上了。但只测过 1 个样本，还没有
跑过完整的 K=10 正式实验，不能保证所有样本都这么干净。

**GLM-4.1V-9B-Base**（新增，风险明显更高）：`agent.py` 里的三处实现都
未经真机验证——① 图片输入格式（把 base64 data URI 解码成 PIL.Image
再传给 `{"type": "image", "url": ...}` 这个字段，参照官方示例代码和
transformers 通用的 `load_image()` 工具函数推断，没有查到 GLM4V 自己
的图片抽取源码来百分百确认）；② `accepts_system_message` 保守设成了
`False`（官方示例没展示 system 角色，不确定模板支不支持，设成 False
只会跳过 system 消息，不会报错，是更安全的默认值）；③ `_extract_choice()`
沿用 Qwen 那份的防呆正则，但 `-Base` 模型没有经过指令微调，输出风格完全
未知，这个函数大概率需要看到真实原始输出后重写。**第 4 步的冒烟测试是
这三处能不能用的唯一验证——原始输出务必贴给 Claude 看一眼再决定要不要
继续。**
