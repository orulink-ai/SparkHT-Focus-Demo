# DGX Spark 迁移与环境复现

本页定义“可复现”的实际边界：一台安装了标准 DGX Spark NVIDIA
软件栈的全新机器，应当能够只依赖本公开仓库、公开模型源和
WatcheRobot Python SDK，重建 8010、8030、8040、11434 和 8780
五个本地服务。迁移流程不依赖 `WatcheRobot_server` 或私有
`VILab-server` 工作区。

模型权重、虚拟环境、机器人配对码和用户会话不会进入 Git。模型通过
公开模型源下载，并用仓库中的 SHA-256 清单验证。

## 一键迁移

前置条件：

- NVIDIA DGX Spark，aarch64；
- Ubuntu 24.04 / DGX OS、NVIDIA 驱动与 CUDA 13；
- Python 3.12、Git、curl、systemd user session；
- 至少 80 GiB 可用磁盘；
- 能访问 PyPI、TestPyPI、Hugging Face、GitHub 和 Ollama 模型源。

执行：

```bash
git clone https://github.com/orulink-ai/SparkHT-Focus-Demo.git
cd SparkHT-Focus-Demo
git switch dev

scripts/bootstrap_dgx_spark.sh --yes
```

该命令会：

1. 校验 DGX Spark 架构、迁移清单和脚本完整性；
2. 创建 `.venv`、`.asr-venv`、`.tts-venv` 和 `.vllm-venv`；
3. 安装锁定的 Qwen3-ASR、Qwen3-TTS、Step3-VL 和网关依赖；
4. 下载三个模型，并验证关键权重 SHA-256；
5. 安装 Ollama（机器尚未安装时）并拉取 `qwen3:0.6b`；
6. 生成并启用五个 systemd user service；
7. 按 Ollama → ASR → TTS → Step3-VL → Focus 的顺序启动和等待；
8. 运行一次真实 ASR → Ollama → TTS 链路验收。

先查看所有操作但不修改机器：

```bash
scripts/bootstrap_dgx_spark.sh --dry-run
```

只准备环境和服务定义，稍后再传输模型：

```bash
scripts/bootstrap_dgx_spark.sh \
  --yes --skip-models --skip-start
```

## 局域网离线传输模型

模型目录保持以下结构：

```text
.models/
├── Qwen3-ASR-1.7B/
├── Qwen3-TTS-12Hz-0.6B-CustomVoice/
└── Step3-VL-10B-FP8/
```

从 Windows 11 传输后，在 Spark 上执行：

```bash
scripts/verify_qwen3_asr_model.sh
scripts/verify_qwen3_tts_model.sh
scripts/verify_step3_model.sh
```

三个校验全部通过后安装并启动服务：

```bash
scripts/install_user_services.sh

systemctl --user enable \
  sparkht-ollama.service \
  sparkht-qwen-asr.service \
  sparkht-qwen-tts.service \
  sparkht-step3-vllm.service \
  sparkht-focus.service

systemctl --user start sparkht-ollama.service
systemctl --user start sparkht-qwen-asr.service
systemctl --user start sparkht-qwen-tts.service
systemctl --user start sparkht-step3-vllm.service
systemctl --user start sparkht-focus.service
```

## 精确运行基线

机器、CUDA、Python、模型、端口、启动入口及关键包版本统一记录在
[`deploy/runtime-manifest.json`](../deploy/runtime-manifest.json)。当前基线：

| 服务 | 模型/实现 | 精确版本 |
|---|---|---|
| ASR 8010 | `Qwen/Qwen3-ASR-1.7B` | `qwen-asr 0.0.6`、`vLLM 0.13.0+cu130`、`torch 2.9.0+cu130` |
| TTS 8030 | `Qwen3-TTS-12Hz-0.6B-CustomVoice` | 模型 revision `85e237c…`、`vllm-omni 0.22.0`、`vLLM 0.22.0` |
| VLM 8040 | `stepfun-ai/Step3-VL-10B-FP8` | `vLLM 0.22.0`、`transformers 4.57.6` |
| LLM 11434 | Ollama `qwen3:0.6b` | 现场基线 Ollama `0.31.2` |
| 网关 8780 | SparkHT Focus | Python 3.12、WatcheRobot SDK `0.1.0a4` |

TTS 的两阶段显存比例、异步 chunk、codec 上下文和采样参数完整保存在
[`deploy/qwen3_tts_spark.yaml`](../deploy/qwen3_tts_spark.yaml)。

ASR 不再复用旧机器的 VILab recovery binary。本仓库的
`focus.asr_service` 直接加载官方 `qwen-asr`，保留已经验证的
`gpu_memory_utilization=0.08`、`max_model_len=2048`、单并发和 48 token
上限，并提供网关需要的：

```text
GET  /health
POST /v1/audio/transcriptions
```

这使迁移后的 Demo 仍然不以 `WatcheRobot_server` 或 `VILab-server`
作为运行依赖。

## systemd 服务与恢复

模板位于 `deploy/systemd/`。安装器会把仓库绝对路径写入当前用户的
`~/.config/systemd/user/`；若同名 unit 已存在，会先备份至：

```text
runtime/migration-backups/<timestamp>/
```

检查状态和日志：

```bash
systemctl --user status \
  sparkht-qwen-asr.service \
  sparkht-qwen-tts.service \
  sparkht-step3-vllm.service \
  sparkht-focus.service

journalctl --user -u sparkht-qwen-asr.service -f
```

需要机器退出登录后仍持续运行时，可执行：

```bash
sudo loginctl enable-linger "$USER"
```

## 验收

静态校验不会启动模型：

```bash
python3 scripts/validate_migration_bundle.py
bash -n scripts/*.sh
```

服务启动后执行：

```bash
scripts/check_focus_services.sh --full
```

最后打开 `http://<spark-ip>:8780/`，输入机器人当前六位配对码，再完成
“开始专注 → 状态查询 → 停止专注”的真机流程。

## 已知边界

- 上游模型仓库若替换权重，SHA-256 校验会失败；不要绕过校验，应按
  哈希找到对应 revision 或使用已验证的局域网备份。
- 安装脚本不会提交或复制 `.env`、配对码、原始音频、抓拍或报告。
- 全量模型下载耗时取决于网络。网络受限时优先使用局域网传输模式。
- 本方案是黑客松 Demo 的单机、单用户基线，不包含高可用、容器编排或
  多租户隔离。
