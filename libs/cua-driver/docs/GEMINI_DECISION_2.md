# Cua Driver × Gemini Decision 2

> **Ultra-fast, ultra-low-cost local Computer Use MCP for macOS** — powered by `cua-driver` (Rust) + Google **Gemini Decision 2** (`POST /v1beta/decisions`, **0 output tokens**, **USD 0.10 / 1M input tokens**).

这个分支（`feat/gemini-decision-2`）是 [`trycua/cua`](https://github.com/trycua/cua) 的社区增强 fork：把多步 UI 寻址、同屏并行批处理、Electron 大窗口 AX 树裁剪、后置状态验收、安全门控，以及**无 AX 树纯像素界面的 2 枪网格放大镜点击**全部原生写进了 `cua-driver` 的 Rust 引擎里。

---

## 为什么快、为什么省钱？

传统 Computer Use 每执行 1 步都要「截屏 → 发给慢脑大模型 → 慢脑逐 token 生成工具调用 → 执行 → 再截屏」，10 步往往要 40–90 秒。

本方案将 **规划（Slow Brain）** 与 **寻址/验收（Fast Brain · Decision 2）** 分层：

1. **主 Agent 一次只下发高层 Plan**（`run_intent_plan`），不再每步截屏往返。
2. **有 Accessibility（AX）树的应用**（原生 AppKit / Electron 如 Spotify、Slack、Notion、VS Code、浏览器等）：
   - `cua-driver` 在本地抓取并裁剪 AX 树（自动过滤容器噪声、合并 `AXRow`/`AXButton` 重复包装、保留 `AXWebArea` 实时页面标题、优先保留视口内可见控件），压缩到 `<= 244` 个候选。
   - **同屏多步（`same_view_group`）**打包进 **1 次** Decision 2 API 调用并行寻址（0 输出 token），再用 `run_steps` + `turbo` 模式连续执行。
3. **没有 AX 树的纯图形界面**（Canvas 网页、游戏、远程桌面、iPhone 镜像、自定义绘制面板）：
   - **零外部 OCR / YOLO 模型依赖**！内置纯 Rust **2 枪粗到细视觉网格放大镜（`VisualGrid`）**：
     - Stage 1：`8×6`（`A1..F8`）粗网格 + 同步 0–3 级安全评分（`low` 分辨率）；
     - Stage 2：从 Retina 原始截图 2× 扩边裁剪放大 + `6×6`（`A1..F6`）细网格 + 邻域 Top-2 概率加权（Soft-Argmax）映射回原始截图像素坐标 `(x, y)`，直接原子点击。
4. **安全与可靠性（Codex 审阅加固版）**：
   - 宿主不可削弱的安全下限（`HostSafetyFloor`）、单动作绑定审批 Token（`cua-driver approve-checkpoint`）；
   - 敏感密码框像素级打码后再上传（`redact_screenshot_bytes`）；
   - 进程级 WAL 崩溃恢复、`client_run_id` 幂等防重、实时 MCP `notifications/progress` 与 `notifications/cancelled`；
   - 每次调用自动写入纯元数据账本 `~/.cua-driver/decision_usage.jsonl`（不存 prompt/截图/密码），随时执行 `cua-driver decision-usage` 查用量与美元/人民币估算。

### 实机基准数据（Apple Silicon Mac）

| 场景 | 步数 | 耗时（1.0× 原速） | Decision 2 调用 | 总费用 |
|---|---:|---:|---:|---:|
| **跨 3 应用 3-Plan**（Spotify + 计算器 + TextEdit 排版粘贴保存） | **64 步** | **23.8 秒** | 28 次（0 输出 token） | **USD 0.0135（≈ ¥0.10）** |
| **Spotify 单次长链路**（切歌单 → 点播第 3 首 → 暂停 → 5 步批处理搜索 → 首页 → 复原） | **11 步**（含 7 次验收） | **9.73 秒** | 14 次 | **USD 0.0077（≈ ¥0.06）** |
| **纯像素零 AX 树盲点**（`visual_grid_only: true` 盲点计算器 5 个小圆键 `9 × 6 = 54` + 视觉验收） | **5 步** | **12.33 秒** | 11 次（5×2 枪 + 1 验收） | **USD 0.0011（< ¥0.01）** |

---

## 3 分钟快速上手（macOS）

### 1. 环境准备

- **macOS 14+**（推荐 Apple Silicon）
- **Rust 工具链**（`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`）
- **Gemini API Key**：在 [Google AI Studio](https://aistudio.google.com/apikey) 创建（`gemini-decision-2` 需在 Google AI Studio / Gemini Developer API 启用）

### 2. 克隆并编译 Release 二进制

```bash
git clone -b feat/gemini-decision-2 https://github.com/p2o51/cua.git cua-d2
cd cua-d2/libs/cua-driver/rust
cargo build --release -p cua-driver
```

> 首次编译约 3–5 分钟，产物位于 `target/release/cua-driver`。

### 3. 安装软链接与安全密钥启动脚本

推荐把 `GEMINI_API_KEY` 放在独立的 `0600` 权限文件中，**不要明文写进各个 Agent 的 MCP JSON 配置**：

```bash
mkdir -p ~/.local/bin ~/.config/cua-driver

# 1. 软链接可执行文件（以后重新 cargo build --release 会自动全局生效）
ln -sf "$(pwd)/target/release/cua-driver" ~/.local/bin/cua-driver

# 2. 保存你的 Gemini API Key（仅当前用户可读）
printf '%s\n' 'YOUR_GEMINI_API_KEY' > ~/.config/cua-driver/gemini_api_key
chmod 600 ~/.config/cua-driver/gemini_api_key

# 3. 创建共享 MCP 启动器
cat <<'EOF' > ~/.local/bin/cua-driver-mcp
#!/usr/bin/env bash
set -euo pipefail
if [ -z "${GEMINI_API_KEY:-}" ] && [ -r "$HOME/.config/cua-driver/gemini_api_key" ]; then
  GEMINI_API_KEY="$(tr -d '\r\n' < "$HOME/.config/cua-driver/gemini_api_key")"
  export GEMINI_API_KEY
fi
exec "$HOME/.local/bin/cua-driver" mcp --direct "$@"
EOF
chmod +x ~/.local/bin/cua-driver-mcp
```

确保 `~/.local/bin` 在你的 `PATH` 中（如 `~/.zshrc` 加入 `export PATH="$HOME/.local/bin:$PATH"`）。

### 4. 授予 macOS 权限

在 **系统设置 → 隐私与安全性** 中，为你的终端或宿主 Agent App（如 Claude Code 所在终端 / Codex / Antigravity / Cursor）开启：
1. **辅助功能（Accessibility）** — 读取 AX 树与后台点击/键入
2. **录屏与系统录音（Screen Recording）** — Lazy Vision、视觉验收与 2 枪纯视觉网格点击

验证安装与 MCP 握手：

```bash
cua-driver decision-usage
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"check","version":"1.0"}}}\n' \
  | ~/.local/bin/cua-driver-mcp
```

---

## 接入主流 Agent（MCP 配置）

`cua-driver` 内置的 MCP `initialize.instructions` 已自动引导 Agent 优先走 `run_intent_plan` 与 `decide_window` 快路径。

### Claude Code

```bash
claude mcp add --scope user cua-driver -- ~/.local/bin/cua-driver-mcp
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.cua-driver]
command = "/Users/<YOUR_USER>/.local/bin/cua-driver-mcp"
```

### Antigravity / Cursor / Windsurf (`mcp_config.json`)

```json
{
  "mcpServers": {
    "cua-driver": {
      "command": "/Users/<YOUR_USER>/.local/bin/cua-driver-mcp",
      "args": []
    }
  }
}
```

> 可选：在你的 Agent 全局提示词（`AGENTS.md` / `CLAUDE.md`）里补一句：
> *"操作原生 macOS 桌面应用时优先用 `cua-driver` 的 `run_intent_plan`（同屏多步填相同 `same_view_group`，`policy.pacing: "turbo"`，关键结果步加 `verify`，密码放 `variables`）；仅快速判定窗口状态时用 `decide_window`。"*

---

## 新增的 4 个 MCP 工具与 CLI 命令

### 1. `run_intent_plan` — 多步意图一键执行（核心工具）

```json
{
  "app": "Calculator",
  "policy": {
    "pacing": "turbo",
    "auto_act_confidence": 0.75,
    "enable_visual_grid": true
  },
  "steps": [
    { "id": "s1", "op": "click", "intent": "Click All Clear (AC)", "same_view_group": "calc" },
    { "id": "s2", "op": "click", "intent": "Click digit 9", "same_view_group": "calc" },
    { "id": "s3", "op": "click", "intent": "Click Multiply (×)", "same_view_group": "calc" },
    { "id": "s4", "op": "click", "intent": "Click digit 6", "same_view_group": "calc" },
    { "id": "s5", "op": "click", "intent": "Click Equals (=)", "same_view_group": "calc", "verify": "Calculator shows 54" }
  ]
}
```

**常用策略字段（`policy`）：**
- `pacing`: `"turbo"`（默认，零人为延迟）| `"batched"` | `"normal"`
- `enable_visual_grid`: `true`（默认）— 当窗口无 AX 树或 AX 树找不到目标时，自动降级到纯 Rust **2 枪网格放大镜**直接算像素坐标点击
- `visual_grid_only`: `false`（默认）— 设为 `true` 时直接走 2 枪视觉网格，适合游戏、Canvas、远程桌面、iPhone 投屏
- `safety_confirm_score` / `safety_critical_prob`: 触发人工审批的 0–3 级安全阈值（宿主下限不可由调用方削弱）

### 2. `decide_window` — 零上下文膨胀的状态探针

不把整棵 AX 树或截图塞回主 Agent 上下文，直接用 Decision 2 返回校准后的 `noul`（是/否概率）、`choice` 或 `score`：

```json
{
  "app": "Spotify",
  "screenshot_resolution": "none",
  "questions": {
    "is_playing": {
      "type": "noul",
      "instructions": "Is Spotify currently playing music (Pause button visible)?"
    }
  }
}
```

### 3. `resume_intent_plan` & `get_intent_trace`

- 遇到高风险操作触发 `status: "input_required"`（`safety_gate_triggered`）时，操作员在终端运行宿主审批命令签发一次性单动作 Token：
  ```bash
  cua-driver approve-checkpoint <checkpoint_id> --digest <approval_digest>
  ```
  再传给 `resume_intent_plan` 放行该单步动作（绝不放宽后续步骤策略）。
- `get_intent_trace` 支持按 `run_id` / `client_run_id` 分页查询执行账本与事件流。

### 4. 本地用量与费用账本 CLI

```bash
cua-driver decision-usage           # 累计全部调用、按天/App/工具汇总及 USD/CNY 估算
cua-driver decision-usage --days 7  # 最近 7 天
cua-driver decision-usage --json    # JSON 输出
```

---

## 环境变量与安全控制

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `GEMINI_API_KEY` | *(必填)* | Gemini Developer API 密钥 |
| `GEMINI_DECISION_MODEL` | `gemini-decision-2` | 可覆写 Decisions 模型 ID |
| `CUA_DRIVER_DECISION_ALLOW_APPS` | *(空=允许全部)* | 逗号分隔的允许上传窗口上下文的 App 白名单 |
| `CUA_DRIVER_DECISION_USAGE_LOG` | `~/.cua-driver/decision_usage.jsonl` | 用量账本路径（设 `none` 或 `0` 禁用） |
| `CUA_DRIVER_DECISION_MAX_SAFETY_SCORE` | `1.50` | 宿主安全阈值硬上限（Agent 不可调松） |
| `CUA_DRIVER_DECISION_MAX_CRITICAL_PROB` | `0.25` | 3 级不可逆风险概率硬上限 |
| `CUA_DRIVER_DISABLE_DECISION_TOOLS` | `0` | 设为 `1` 关闭 4 个 Decision 工具 |

---

## 运行离线测试

```bash
cd libs/cua-driver/rust
cargo test -p cua-decision
cargo test -p cua-driver-core --lib decision_tools::tests
cargo test -p cua-driver-core --lib protocol::
```

## 开源协议

基于上游 [`trycua/cua`](https://github.com/trycua/cua) 的 **MIT License** 开源（新增 `cua-decision` crate 全部采用 MIT License，零 AGPL 依赖）。
