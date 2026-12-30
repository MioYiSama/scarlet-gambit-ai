# Scarlet Gambit AI（红藤秘弈 AI 决策引擎与实时助手）

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13+-3776AB.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-Edition_2024-DEA584.svg)](Cargo.toml)

面向肉鸽德州扑克玩法 **《红藤秘弈》（Scarlet Gambit）** 的高性能开源 AI 引擎，集 **Rust 精确规则模拟器、强化学习 Entity Transformer、神经网络引导 SO-ISMCTS + 商店树搜索、OBS 实时推流视觉辅助 WebUI、以及多线程 LCG 牌库种子反推器** 于一体。

---

## 核心特性

- **1:1 Rust 精确模拟器与搜索引擎 (`rust/sg_core` + PyO3)**
  - 完整实现 9 阶段计分管线、72 张知情者（Informant）、18 种火漆印章（Wax Seal）、9 种牌型与 6 名角色（RedRose / Alf / Lorin / Bentham / Argos / Gratia）机制（详见 [rules.txt](rules.txt)）。
  - 支持多核并行向量化环境（VecEnv）、Pareto 出牌候选生成器、知情者最优排序求解器、SO-ISMCTS 局内搜索与商店树搜索。
- **Entity Transformer (~2.9M 参数)**
  - 39-Token 实体编码（全局状态 + 牌库分布 + 12 手牌 + 10 知情者 + 4 商店槽 + 2 火漆 + 9 牌型等级）。
  - 双策略解耦头：局内 Cross-Attention 出牌候选评分 + 自回归 Pointer Network 弃牌/火漆选牌；商店 20 动作战略头。
  - 多头词典序价值网络（`V_R14`、`V_R24`、`E[rounds]`、`E[log(1+MaxHandScore)]`、`V_return`）。
- **实时 OBS 推流 AI 助手（WebUI & 终端）**
  - 通过 FFmpeg 低延迟拉取 OBS 推流（UDP / SRT / RTMP / RTSP）或回放本地录像，内置基于游戏模板的轻量视觉识别器与状态跟踪器。
  - WebUI 在 1920×1080 画面上直接绘制出牌/弃牌/商店购买高亮框，支持手动分析、采纳/拒绝、切换备选方案、手动增删改知情者与牌型等级，并支持手机局域网访问。
- **LCG 牌库种子反推 (`crack-seed` / `predict-seed`)**
  - 利用 Rust `rayon` 多线程搜索 Lua 5.4 LCG 种子空间，仅凭第 1 回合起手牌（文字或 1920×1080 截图）即可反推当前局 `BaseSeed` 并预测后续回合完整发牌顺序。
- **6 维模型可解释性分析 (`interpret`)**
  - 一键生成知情者嵌入 PCA、AI 强度榜、Pareto 特征归因、经济利息边界、注意力实体归因与分角色死亡悬崖图表。

---

## Tier VIII 基准成绩

在 Tier VIII（常规 14 回合 + 红藤尽头 24 回合，6 角色各 100 局共 600 局标准评测）及 50,000 局重尾高分探测中的实测表现：

| 方案 / 权重 | 评测规模 | R14 通关率 | R24 通关率 | 平均回合 | 通关单手最高分 (中位数) | P90 最高分 | 单手极限最高分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Day-1 Heuristic + LocalSearch | 600 局 | 57.7% | 45.3% | 16.81 | 679,549 | 3,048,592 | 39,730,917 |
| `ckpt_stage1_best` (Greedy) | 600 局 | 81.2% | 71.0% | 20.48 | 326,246 | 535,752 | 1,115,112 |
| **`ckpt_stage1_best` + Neural Deep Search** | **600 局** | **90.0%** | **76.5%** | **21.84** | 366,435 | 806,378 | 2,642,227 |
| `ckpt_alf_best` + Heavy Search *(Alf 单角色)* | 100 局 | **74.0%** | **59.0%** | 19.34 | 499,916 | 1,838,540 | 3,281,190 |
| `ckpt_pure_max_best` (Greedy) | 50,000 局 | 76.4% | 61.5% | 19.41 | 728,142 | 5,431,679 | 82,284,117 |
| **`ckpt_exp_highscore_best` (Greedy)** | **50,000 局** | 79.3% | 61.5% | 19.90 | **3,577,392** | **159,823,810** | **1,169,676,042,240 (1.17T)** |

> **分角色亮点**（Neural Deep Search 600 局）：RedRose R14 **98%** / R24 **86%**；Bentham R14 **96%** / R24 **89%**；Gratia R14 **97%** / R24 **84%**；Argos R14 **91%** / R24 **72%**；Lorin R14 **90%** / R24 **80%**；搭配 `ckpt_alf_best` 后 Alf 达 R14 **74%** / R24 **59%**。

---

## 预训练权重下载（GitHub Releases）

所有预训练模型权重已导出为**精简推理格式**（移除了优化器状态与本地训练路径，单个约 `14.5 MB`，完全兼容所有 CLI 命令与模型配置自动识别），托管在 [GitHub Releases (`v0.1.0`)](https://github.com/MioYiSama/scarlet-gambit-ai/releases/tag/v0.1.0)：

| 权重文件 | 大小 | 定位与特点 | 默认本地存放路径 |
| :--- | :---: | :--- | :--- |
| `ckpt_exp_highscore_best.ckpt` | ~14.5 MB | **指数万亿猎手**（`live-web` 默认）：追求指数级高分上限，5 万局实测最高 1.17 万亿 | `runs/exp_highscore/ckpt_exp_highscore_best.ckpt` |
| `ckpt_stage1_best.ckpt` | ~14.5 MB | **全角色稳健通关通用模型**（`live-assist` / `interpret` 默认）：配合搜索达 R14 90% / R24 76.5% | `runs/stage1_ppo/ckpt_stage1_best.ckpt` |
| `ckpt_alf_best.ckpt` | ~14.5 MB | **Alf 专家分支 v2**：针对高难角色 Alf 蒸馏微调，Heavy Search 达 R24 59% | `runs/alf_specialist_v2/ckpt_alf_best.ckpt` |
| `ckpt_pure_max_best.ckpt` | ~14.5 MB | **纯高分实验模型**：从通关模型出发去除生存奖励微调，中位分翻倍 | `runs/pure_max_score/ckpt_pure_max_best.ckpt` |

### 方式 A：使用 `gh` CLI 一键下载并归位

```bash
mkdir -p runs/exp_highscore runs/stage1_ppo runs/alf_specialist_v2 runs/pure_max_score

gh release download v0.1.0 --repo MioYiSama/scarlet-gambit-ai --dir runs/_dl
(cd runs/_dl && sha256sum -c SHA256SUMS.txt)

mv runs/_dl/ckpt_exp_highscore_best.ckpt runs/exp_highscore/
mv runs/_dl/ckpt_stage1_best.ckpt runs/stage1_ppo/
mv runs/_dl/ckpt_alf_best.ckpt runs/alf_specialist_v2/
mv runs/_dl/ckpt_pure_max_best.ckpt runs/pure_max_score/
rm -rf runs/_dl
```

### 方式 B：使用 `curl` 下载

```bash
BASE="https://github.com/MioYiSama/scarlet-gambit-ai/releases/download/v0.1.0"
mkdir -p runs/exp_highscore runs/stage1_ppo runs/alf_specialist_v2 runs/pure_max_score

curl -L "$BASE/ckpt_exp_highscore_best.ckpt" -o runs/exp_highscore/ckpt_exp_highscore_best.ckpt
curl -L "$BASE/ckpt_stage1_best.ckpt"      -o runs/stage1_ppo/ckpt_stage1_best.ckpt
curl -L "$BASE/ckpt_alf_best.ckpt"         -o runs/alf_specialist_v2/ckpt_alf_best.ckpt
curl -L "$BASE/ckpt_pure_max_best.ckpt"    -o runs/pure_max_score/ckpt_pure_max_best.ckpt
```

---

## 环境安装与编译教程

### 1. 前置依赖

- **Python**: `>= 3.13`
- **uv**: [安装指南](https://docs.astral.sh/uv/getting-started/installation/)
- **Rust 工具链**: 支持 Rust 2024 Edition（`rustc >= 1.85`），通过 [rustup](https://rustup.rs/) 安装
- **FFmpeg**（仅实时推流 `live-web` / `live-assist` 需要）：
  - Ubuntu / WSL2: `sudo apt update && sudo apt install -y ffmpeg`
  - macOS: `brew install ffmpeg`

### 2. 克隆仓库并安装 Python 依赖

```bash
git clone https://github.com/MioYiSama/scarlet-gambit-ai.git
cd scarlet-gambit-ai
uv sync
```

> **关于 PyTorch / CUDA 版本说明**：
> `pyproject.toml` 默认指向 PyTorch CUDA 13.5 源（`pytorch-cu135`）。如果你的显卡驱动较旧或使用纯 CPU 推理：
> - 可在 `pyproject.toml` 中将 `pytorch-cu135` 改为对应的 CUDA 源（如 `cu126` / `cu128`）或移除 `[[tool.uv.index]]` 与 `[tool.uv.sources]` 使用 PyPI 默认版本，然后执行 `uv sync`。
> - 推理、实时助手、搜索评测与种子反推在 **纯 CPU** 下均可正常运行（仅大规模 RL 训练建议使用 NVIDIA GPU）。

### 3. 编译 Rust 核心扩展 (`_core`)

项目通过 PyO3 将 Rust 模拟器与搜索引擎编译为 Python 原生模块：

```bash
bash scripts/build_ext.sh
```

> 若未使用项目内置 `.venv`，可通过环境变量指定 Python 路径：`PYO3_PYTHON=$(which python3) bash scripts/build_ext.sh`。

### 4. 验证安装

```bash
# 运行 Rust 单元测试（验证计分管线、知情者效果、搜索与 LCG 种子引擎）
cargo test --release

# 查看 CLI 全部子命令
uv run scarlet-gambit-ai --help
```

---

## 使用教程

### 教程 1：实时 AI 决策 WebUI（OBS 推流 + 画面高亮框，推荐）

`live-web` 会启动一个本地交互式网页服务器，将 OBS 画面实时显示在浏览器中，并在推荐出牌/弃牌/火漆/商店按钮上叠加像素级高亮框。

#### 第 1 步：启动 WebUI

```bash
# 默认：使用“指数万亿猎手”高分模型，监听 UDP 12345 端口，WebUI 端口 8765
uv run scarlet-gambit-ai live-web \
  --source udp://0.0.0.0:12345 \
  --host 0.0.0.0 \
  --port 8765
```

如果想优先追求**最高通关稳定性**（并自动为 Alf 切换专家分支），可指定通用模型与 Alf 专家权重：

```bash
uv run scarlet-gambit-ai live-web \
  --source udp://0.0.0.0:12345 \
  --ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --alf-ckpt runs/alf_specialist_v2/ckpt_alf_best.ckpt \
  --budget-ms 500
```

> **常用可选参数**：
> - `--auto`：开启自动跟屏分析（默认手动点击“分析当前画面”，更适合边打边核对）。
> - `--source /path/to/recording.mp4 --realtime`：回放本地 16:9 游戏录像进行测试。
> - `--char RedRose --tier 8`：强制指定角色与难度（默认自动识别角色头像与回合目标分）。
> - `--play-sims 256 --budget-ms 500`：调整单步 SO-ISMCTS 搜索次数与时间上限（毫秒）。

#### 第 2 步：配置 OBS 推流到 AI 助手

1. 确保游戏窗口分辨率为 **16:9（推荐 1920×1080）**，OBS 画布与输出分辨率为 **1920×1080**，且画面无遮挡/裁切。
2. 打开 OBS：`设置` -> `输出` -> 输出模式选择 **高级** -> 切换到 **录像** 选项卡：
   - 类型：**自定义输出 (FFmpeg)**
   - FFmpeg 输出类型：**输出到 URL**
   - 文件路径或 URL：`udp://<运行AI的机器IP>:12345?pkt_size=1316`
     - 若在同一台机器运行（或 WSL2 镜像网络模式），直接填 `udp://127.0.0.1:12345?pkt_size=1316`。
     - 启动 `live-web` 时终端会自动打印检测到的 WSL/局域网 IP 和推荐推流 URL。
   - 容器格式：**`mpegts`**
   - 视频编码器：建议硬件编码（如 `h264_nvenc`），低延迟 preset，帧率 `15~30 fps` 即可。
3. 在 OBS 主界面点击 **开始录制** 即可向本地推送超低延迟画面。

> **也支持 SRT 协议**（跨设备或防丢包推荐）：将 `--source` 设为 `srt://0.0.0.0:9999?mode=listener`，OBS URL 填 `srt://<IP>:9999`。

#### 第 3 步：打开 WebUI 使用

- 本机浏览器访问：`http://localhost:8765`
- 同一 Wi-Fi 下的手机/平板访问终端打印的局域网地址（如 `http://192.168.x.x:8765`）。
- 交互流程：
  1. 画面稳定后点击 **分析**（或开启自动跟屏），AI 在 ~500ms 内完成神经网络评估 + SO-ISMCTS/商店树搜索，并在画面上标出高亮序号框。
  2. 点击 **采纳** 会通过 Rust 引擎精确同步成长型知情者数值、牌型等级与消耗品状态；也可点击右侧 **备选方案** 切换不同打法，或在状态面板中手动增删/调整知情者顺序与数值。

---

### 教程 2：终端实时助手 (`live-assist`)

如果更喜欢轻量的命令行 Rich 彩色面板（无需浏览器），可直接运行：

```bash
uv run scarlet-gambit-ai live-assist \
  --source udp://0.0.0.0:12345 \
  --ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --alf-ckpt runs/alf_specialist_v2/ckpt_alf_best.ckpt \
  --budget-ms 500
```

终端会实时打印当前手牌/商店货架、最佳建议、是否需要调整知情者左右顺序、本轮胜率估计、局势价值与 Top-4 备选方案。

---

### 教程 3：牌库种子反推与后续发牌预测 (`crack-seed` / `predict-seed`)

在开局第 1 回合看到起手 8 张牌（Argos 为 10 张）后，可以秒级反推出整局 `BaseSeed` 并查看后面回合的发牌顺序：

#### 方式 1：手动输入起手牌反推

```bash
uv run scarlet-gambit-ai crack-seed \
  --hand "♥K ♥Q ♠J ♦9 ♥8 ♥7 ♣7 ♦4" \
  --char RedRose \
  --predict-rounds 5
```

- **花色写法灵活支持**：
  - 蔷薇 / 红桃：`♥`、`蔷薇`、`玫瑰`、`红桃`、`Rose`、`H`、`R`
  - 羽毛 / 梅花：`♣`、`羽毛`、`梅花`、`Feather`、`C`、`F`
  - 雪花 / 方片：`♦`、`雪花`、`方片`、`Snowflake`、`D`
  - 月牙 / 黑桃：`♠`、`月牙`、`黑桃`、`Moon`、`S`、`M`
- 如果第 1 回合仅凭 8 张起手牌出现多个候选种子，可以打/弃一次牌后追加 `--draw`（可重复传多次）快速收敛到唯一种子：

```bash
uv run scarlet-gambit-ai crack-seed \
  --hand "♥K ♥Q ♠J ♦9 ♥8 ♥7 ♣7 ♦4" \
  --draw "♠A ♣10 ♦6" \
  --char RedRose
```

#### 方式 2：直接从 1920×1080 截图反推

```bash
uv run scarlet-gambit-ai crack-seed --image /path/to/round1_screenshot.png --predict-rounds 5
```

#### 方式 3：已知 `BaseSeed` 预测指定回合发牌顺序

```bash
uv run scarlet-gambit-ai predict-seed --seed 455532886 --char RedRose --start-round 1 --rounds 5
```

---

### 教程 4：离线基准评测 (`bench-*` / `eval-nn`)

```bash
# 1. 纯 Rust 启发式 + 局部搜索基准（6 角色 × 100 局 = 600 局）
uv run scarlet-gambit-ai bench-heuristic --seeds 100 --out runs/bench_heuristic.json

# 2. 纯 Rust SO-ISMCTS + 商店树搜索基准
uv run scarlet-gambit-ai bench-search --play-sims 64 --seeds 100 --out runs/bench_search.json

# 3. 评测神经网络权重（纯 Greedy 策略，速度极快）
uv run scarlet-gambit-ai eval-nn \
  --ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --seeds 100 \
  --out runs/eval_stage1_greedy.json

# 4. 评测神经网络 + Neural-Guided Deep Search
uv run scarlet-gambit-ai eval-nn \
  --ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --deep-search \
  --play-sims 160 \
  --seeds 100 \
  --out runs/eval_stage1_deep_search.json
```

---

### 教程 5：从零训练与微调模型

所有训练均基于 **PyTorch Lightning** + **Rust 多线程 VecEnv**，自动启用 CUDA `bf16-mixed` 混合精度，并保存 TensorBoard / CSV 日志与最优 Checkpoint。

```bash
# Stage 1: Rust 教师行为克隆 (BC) 热启动 + 6 角色联合双策略 PPO
uv run scarlet-gambit-ai train-stage1 --run-dir runs/stage1_ppo --bc-updates 40 --ppo-updates 120

# Stage 2: 搜索引导蒸馏 + 弱势角色微调
uv run scarlet-gambit-ai train-stage2 \
  --init-ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --run-dir runs/stage2_distill

# Alf 专属分支微调（带 KL 正则与专家蒸馏）
uv run scarlet-gambit-ai train-alf \
  --init-ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --run-dir runs/alf_specialist

# 指数万亿猎手高分模型训练（全新初始化 + 高分教师 BC + 凸函数高分 PPO）
uv run python -m scarlet_gambit_ai.exp_highscore_train

# 纯 MaxHandScore 对照实验（从通用模型出发剥离生存奖励微调）
uv run python -m scarlet_gambit_ai.max_score_exp
```

---

### 教程 6：6 维可解释性分析 (`interpret`)

分析模型学到的知情者表征、经济利息临界点、出牌特征重要性与死亡回合分布，输出 6 张高清 PNG 图表与汇总 JSON：

```bash
uv run scarlet-gambit-ai interpret \
  --ckpt runs/stage1_ppo/ckpt_stage1_best.ckpt \
  --out-dir runs/interpretability \
  --seeds 50
```

---

## 项目目录结构

```text
scarlet-gambit-ai/
├── Cargo.toml                        # Rust Workspace 配置
├── pyproject.toml                    # Python 包配置与入口脚本
├── rules.txt                         # 《红藤秘弈》完整英文规则规格文档
├── scripts/
│   └── build_ext.sh                  # 编译安装 Rust PyO3 扩展脚本
├── rust/
│   ├── sg_core/src/                  # 核心游戏引擎（计分/牌型/商店/搜索/种子反推/VecEnv）
│   └── sg_py/src/                    # PyO3 Python 绑定层（_core）
├── src/scarlet_gambit_ai/
│   ├── cli.py                        # 统一命令行入口
│   ├── model.py                      # Entity Transformer + 双策略头 + 词典序 Critic
│   ├── ppo.py                        # Stage 1 BC + Dual-Policy PPO (Lightning)
│   ├── distill.py                    # Stage 2 搜索蒸馏与 Neural Deep Search 评测
│   ├── alf_finetune.py               # Alf 角色专家分支训练
│   ├── exp_highscore_train.py        # 指数高分万亿猎手训练流水线
│   ├── max_score_exp.py              # 纯 MaxHandScore 对照实验
│   ├── eval_bench.py                 # 600 局 Tier VIII 评测框架
│   ├── interpret.py                  # 6 维可解释性分析与可视化
│   └── live/                         # 实时助手模块（FFmpeg流/视觉识别/状态跟踪/WebUI/种子反推）
└── assets/                           # 视觉识别模板素材（牌面/知情者/火漆/汽水/角色头像）
```

---

## 声明与开源协议

- 本项目代码采用 [Apache License 2.0](LICENSE) 开源协议。
- 本项目仅供强化学习、博弈搜索、计算机视觉与游戏机制研究交流使用；`assets/` 中仅包含实时视觉模板匹配所需的图像素材，未包含游戏客户端代码或录屏文件。相关游戏素材版权归原游戏版权方所有。
