# mock-ppu

面向 Out-of-Tree（OOT）硬件加速后端的 PyTorch Mock 仓库，按照 PyTorch 社区 **Cross-Repo CI Relay (CRCR)** 标准协议组织 CI 流水线。

## 架构与分工

- **自托管加速卡 Runner**：通过 GitHub Actions Runner Controller（ARC）按需拉起临时加速卡容器（`minRunners: 0`，用完即毁），执行完实卡测试后自动释放。
- **轻量调度与回调解耦**：
  - `extract`（`ubuntu-latest`）：解析上游 CRCR `repository_dispatch` 载荷，过滤已关闭 PR（避免浪费硬件算力），并在 PR 模式下发送 `status: in_progress` 回调；
  - `accel-test`（self-hosted accelerator runner）：仅在需要实卡验证时拉起临时加速卡 Runner，运行 [scripts/ppu_smoke_test.py](scripts/ppu_smoke_test.py)，产出符合 RFC-0054 的脱敏 `test-results` 和 `failed-tests-detail` JSON 报告；
  - `report`（`ubuntu-latest`）：通过官方 `pytorch/test-infra/.github/actions/cross-repo-ci-relay-callback@main`（GitHub OIDC `id-token: write`）上报 `status: completed`、结论与测试摘要。

## Workflows 说明

| Workflow | 触发方式 | 作用 |
|---|---|---|
| [.github/workflows/pytorch_ci_trigger_pr.yml](.github/workflows/pytorch_ci_trigger_pr.yml) | `repository_dispatch` (`types: [pull_request]`) / `workflow_dispatch` | 接收 PyTorch 上游 CRCR 转发的 PR 事件（或手动模拟上游 PR 触发），在自托管加速卡上执行验证并回传状态 |
| [.github/workflows/crcr-nightly.yml](.github/workflows/crcr-nightly.yml) | `schedule`（每日定时） / `workflow_dispatch` | Nightly 自报模式：解析 `pytorch/pytorch` `main` 最新 SHA，执行回归并以 `event-type: nightly` 上报 CRCR |
| [.github/workflows/_ppu_ci.yml](.github/workflows/_ppu_ci.yml) | `workflow_call` | 上述两条主流程复用的核心 CI 流水线（`extract` → `accel-test` → `report`） |

## 联调配置（可选）

在尚未合入官方 `pytorch/pytorch/.github/allowlist.yml` 之前，如需对接自建测试中继服务，可在仓库 `Settings -> Secrets and variables -> Actions -> Variables` 中设置：

- `CRCR_CALLBACK_URL`：指向测试环境的 CRCR Callback URL（不设置时默认使用 PyTorch 官方 CRCR Callback URL）。

## 本地运行单元测试（无加速卡）

```bash
python3 -m unittest discover -s scripts/tests -p "test_*.py" -v
```
