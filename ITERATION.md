# Community Notes 迭代记录

第一版沿用官方赛题 feed 和提交接口。先研究并起草，经本地格式检查后，再起一次独立搜索核对引文、事实和相关性。第二轮只处理初筛通过的草稿，请求失败时跳过该帖。当前默认使用官方 starter 的 Grok 后端。

## 离线回归

```sh
uv sync --locked
PYTHONPATH=src uv run --locked python -m unittest discover -s tests -v
```

本地模拟覆盖通过、证据不足、格式异常、无需注释和核验超时。测试中的搜索结果预先设定，用于验证决策分支。

## 真实测试

按 README 为 AI Note Writer 账号配置 xurl 的 OAuth 2.0 用户授权，在本地 .env 填入 XAI_API_KEY 并保留 TEST_MODE=true。先运行 dry-run 验证 feed、检索与草稿，再在测试模式交注释和读取评估结果。

```sh
TEST_MODE=true uv run --locked python src/main.py --num-posts 3 --dry-run
TEST_MODE=true uv run --locked python src/main.py --num-posts 3
uv run --locked python src/check_scores.py
```

下一轮在同一批样本上对比官方 starter 和双阶段版本，记录证据核验通过率、跳过率、每条草稿耗时和服务端评分。正式赛目标是提高 CRH 条数，同时观察提交量和每条获评 CRH 的成本。Grok 版用于总榜，开放权重专项需更换研究和验证后端。

已有 OAuth 1.0a 的旧应用可在本地 .env 设置 X_AUTH_MODE=oauth1 和四个 X 凭据字段，运行同样的命令。资格赛 feed 已用旧应用做只读验证。官方公告给出的旧应用迁移截止日为 2027 年 1 月 31 日。

## 第三方模型网关

将 `NOTE_MODEL_BASE_URL`、`NOTE_MODEL_API_KEY` 和 `NOTE_MODEL_NAME` 配置在本地 .env。非默认网关只使用自己的密钥。模型必须能通过 Responses API 检索并返回可解析的 JSON。模型列表中出现的名称不代表账户有可用渠道。接入新的网关时，先用公开的合成样本验证，再用资格赛 feed 做 dry run。使用 Grok 走总榜。

## 持续质量试跑

`uv run --locked python src/iterate.py --evaluate` 读取资格赛 feed，交替测试配置的模型，并把帖子 ID、草稿和每项判断追加到 .run/quality.jsonl。至少一条草稿通过格式与证据核验后结束本轮。使用 --evaluate 时，还要求该草稿的 X claim-opinion 分数大于零。这个入口不发布注释。每轮从当前 feed 取样，日志保留在本地。

## X 准入提交

`uv run --locked python src/iterate.py --submit-test --models gpt-5.4,gpt-6.2-astra --posts 24 --workers 8 --rounds 24 --log .run/qualification.jsonl` 向 X 测试模式提交通过来源核验且 X 草稿评分为正的 Note。提交成功后记录 Note ID，每轮读取已有测试注释及评估进度。支持用 --seed-log 恢复此前有正分记录的草稿。本入口始终显式提交 test_mode=true。X 发放公开写入权限后，公开提交流程走官方 starter 的非测试路径。

用户授权转公开时，可加 `--publish-when-admitted --rounds 0`。进程会保存已处理候选和提交记录，持续跟踪资格赛。在 X 开放正式 feed 后，才从该 feed 自动筛选一条近 8 小时内的候选，通过相同格式、来源和正分门槛后提交首条公开候选，记录成功的 Note ID 后结束。该 Note 仍由 X 的贡献者评分决定是否广泛展示。
