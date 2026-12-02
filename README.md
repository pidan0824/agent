# E-commerce Agent Simulation

使用 KuaiSearch Lite 构造 Customer 与 Seller Agent，通过共享市场环境运行搜索、定价、点击与购买。Full 和 Lite 共用数据处理脚本，本地使用 Lite 核验。

数据划分直接沿用官方 train/test：Customer 保留原始 `split`，Seller 保留经营记录的 `source_split`。发布标签保留官方 train/test；训练期预留的诊断候选另行记录，不能把已经用于选模的 test 称为独立盲测。

## 当前 CoT / SFT 采样入口

正式父请求来自完整 Train 的时间划分 fit，按场景最低覆盖加随机余量采样，冻结后轻量筛去没有基本决策信息的训练样本。配置见 [cot_selection.json](configs/cot_selection.json)，运行说明见 [采样与对照](docs/cot-selection.txt)。
Customer Agent 接收平台 Top-K 短列表（仿真默认10件）。当前离线训练与主开发集统一使用同 query 曝光内的冻结短列表；全曝光评估仅作额外诊断。
当前对齐后的主开发集为 `result/sft-dev-shortlists-v2-20261202`。下方早期发布路径保留为历史实验记录。

## 当前代码与数据

本目录是电商 Agent 项目的正式入口。日常使用固定路径，代码和数据快照由 Git 记录。

| 交付项 | 路径 |
|---|---|
| Customer、Seller 和仿真代码 | `agent_simulation/` |
| SFT 标签池和示例 | [当前服务器发布数据](result/lite-5pct-quality-3k-20261112/release/sft) |
| 模型默认参数与近期历史窗口 | [model_policy.json](agent_simulation/inference/model_policy.json) |
| KuaiSearch 数据源配置 | [Lite](data/kuaisearch/lite/config.json) · [Full](data/kuaisearch/full/config.json) |
| 2% 抽样配置 | [lite_2pct_sampling.json](agent_simulation/datasets/lite_2pct_sampling.json) |
| seed=42 的 2% 候选，按展示商品配对 Customer 与 Seller | `data/kuaisearch/lite/candidates`（标准构建输出，服务器候选见实验配置） |

发布数据包含标签、候选 Parquet 及其清单和校验值；实际路径以各实验配置为准。完整训练输入由标签和事实表按需构造。数据清单中的绝对路径绑定当前机器上的事实目录。重新构造样本还需要本机的 KuaiSearch 源事实、模型和 Tokenizer。原始数据、模型权重和虚拟环境使用本地依赖，训练和评估产物放在 `result/`，构造数据和可重建缓存放在 `runs/`。迁移到其他机器时需准备相同的依赖，并按新路径重建数据清单。

服务器工作目录为 `/root/autodl-tmp/zhz/llm_simulation/ecommerce-agent-simulation`，Python 环境为同级 `../environments/train`，vLLM 服务环境为 `../environments/vllm`。旧环境入口已移除，完整说明见[环境与目录](docs/environment.md)。`agent_simulation/python.sh` 可自动选择服务器环境，也支持 `SANDBOX_PYTHON` 覆盖。

上表是构建后的标准发布路径；当前服务器的训练用发布数据实际保存在 `result/lite-5pct-quality-3k-20261112/release/sft`，候选和检查点由各实验配置记录。根目录 `data/kuaisearch/lite/` 目前只保留配置和源数据链接，运行时须传入已有发布路径。

## 阅读入口

Customer 与 Seller 已增加可开关的 Qwen3-32B 自主查询模式。理论轨迹生成、筛选、SFT→DPO 和传统 Seller 基线的代码入口见[轨迹训练](docs/trajectory-training.md)；原 SFT 默认路径保留。

先读[目录与实现审计](docs/directory-review.md)，再沿 `simulation/run.py → simulation/episode.py → agents/` 检查一轮 Seller → Customer。

[架构设计](docs/architecture.md)说明两个角色各自能看见什么、哪些动作有 SFT 监督，以及一个 Tick 如何结算。

| 想了解什么 | 文档 |
|---|---|
| Agent、Memory 与仿真如何连接 | [架构设计](docs/architecture.md) |
| 代码入口与运行方法 | [Agent 使用说明](agent_simulation/README.md) |
| 原始表、经营事实、数据划分和重建 | [市场数据代码](agent_simulation/data) |
| SFT 标签、完整输入、Token 和样本导出 | [SFT 样本准备](agent_simulation/README.md#sft-data) |
| 模型调用、后端与约束解码 | [Inference](agent_simulation/README.md#inference) |
| LoRA、评估协议和恢复训练 | [SFT 训练](agent_simulation/README.md#training) |
| 查询接口、动作与权限 | [工具说明](agent_simulation/README.md#tools) |
| Memory、检索及共用代码 | [共用能力](agent_simulation/README.md#agent-core) |
| 商品怎么找、怎么排序 | [商品搜索与排序](agent_simulation/README.md#platform) |
| 行为预测与轨迹评价 | [评估入口](agent_simulation/README.md#evaluation) |

## 当前可查看的结果

- [从一次 Episode 的运行库生成时间轴和动画](agent_simulation/README.md#仿真运行与时间线)。
- 本次目录检查与测试证据位于 `result/directory-review-20261119/`；旧实验结果反映各自生成时的版本。

Lite 的完整监督标签池已整理，模型输入按需展开。搜索支持随机抽取、BM25 和 KuaiSearch 召回排序；后者需要显式传入已有训练资产清单。自定义重排接口已接入，Bandit 尚未实现。默认 SFT 路径由程序准备检索上下文，模型输出最终动作；Customer 自主模式由同一个 Qwen3-32B 选择查询并决策。长期记忆的读写链路已接通，基础 3B 的总结事实质量仍需验证。

## 项目目录

| 目录 | 职责 |
|---|---|
| `agent_simulation/agents/` | Customer、Seller、输入装配、Memory 与检索 |
| `agent_simulation/datasets/` | SFT 标签、输入构造、按需读取和 Token 化 |
| `agent_simulation/environment/` | 市场状态、操作权限、价格生效和反馈结算 |
| `agent_simulation/simulation/` | 逻辑时钟、Tick 调度、运行入口和时间线回放 |
| `agent_simulation/platform/` | 找候选商品、打分、决定展示顺序 |
| `agent_simulation/inference/` | 模型客户端、推理后端和输出解码 |
| `agent_simulation/training/` | 模型训练、验证与检查点 |
| `agent_simulation/evaluation/` | 行为预测、轨迹和分布评价 |
| `agent_simulation/data/` | KuaiSearch 事实表、划分、来源校验和只读查询 |
| `data/kuaisearch/` | Lite 发布数据、抽样候选和相关性参考对 |
| `docs/` | 阅读文档和展示素材 |
| `runs/` | 本地仿真工作目录、构造数据和可重建缓存 |
| `result/` | 按实验保存训练检查点、优化器状态、评估结果和日志 |
| `agent_simulation/platform/`、`models/` | 平台召回、排序基线与本地模型资产 |

测试命令见[测试说明](agent_simulation/README.md#tests)，依赖及源码许可见 [源码来源和许可](docs/third-party-notices.txt)。
