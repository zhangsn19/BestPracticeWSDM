# BestPracticeWSDM 团队交接

第一次参与时，先运行离线测试，再沿下面的文件读一条 Note 从候选到发布的路径。线上实现是仓库根目录的 `src/`。Python 3.12、依赖锁和测试随同这一版交付。

## 本地验证

```sh
git clone https://github.com/zhangsn19/BestPracticeWSDM.git
cd BestPracticeWSDM
git switch main
uv sync --locked
PYTHONPATH=src uv run --locked python -m unittest discover -s tests
uv run --locked python src/compete.py --help
```

离线回归使用模拟 X 和模型响应，可单独运行 `PYTHONPATH=src uv run --locked python -m unittest discover -s tests -p 'test_citation_support.py'` 检查逐句盲审。

## 跟一条正式稿

| 步骤 | 需要核对的事 | 实现 |
|---|---|---|
| 看额度与候选 | 满额时继续记录候选首次出现、原帖展示量及官方回执。X 确认可写后，用当期 feed 的语境、帖龄、可查证性和展示量选题。过往读者数据参与部分同级候选的排序。 | [调度](../src/compete.py) · [额度和排名](../src/public_quota.py) · [读者预测](../src/public_vote_priority.py) |
| 写稿与找证据 | 拆出可纠正的事实，核对目标原帖、所引帖子、图片和来源。独立研究、起草与修订使用不同的提示。 | [写作与验证](../src/note_writer/write_note.py) · [来源采集](../src/note_writer/source_records.py) |
| 决定是否发 | 发布前对精确正文重审。每个事实分句要能定位到所引材料，并证明材料适用于原帖所指对象。无合格稿时保留名额。 | [发布终审](../src/public_source_review.py) · [逐句校验](../src/note_writer/citation_support.py) |
| 确认与学习 | 对齐 Note ID、正文摘要和正式状态。分别统计尝试、出稿、实投、首日读者票与 72–84 / 168–180 小时回执。用同帖配对和后续读者反馈决定是否提升实验策略。 | [回执](../src/check_scores.py) · [公开归档](../src/public_rating_snapshot.py) · [RSI](../src/rsi.py) · [反馈](../src/rsi_feedback.py) |

## API 和线上配置

主办方按 [noteagents.org](https://noteagents.org/) 的队伍映射和 X 的两轮文件分别排榜。公告说明榜单依赖的公开归档约滞后 2–3 天，12 月 12 日计分轮重新起榜。用 `src/check_scores.py --public --leaderboard-team BestPractice` 核对榜单名次，用 X 官方 Note ID 和创建时间核对实时投稿。榜单文件刷新时间与实际数据覆盖截止时间分别记录。[计分榜](https://noteagents.org/leaderboard#scoring) · [本队实时 writer 页面](https://x.com/i/communitynotes/u/experienced-citrus-seedeater)

本队正式 feed 和发布前复核均跳过带媒体附件的帖子及引用、回复语境。数学和量刑两份成稿的图片与必要性复盘，以及本队与 RiskRadar、Luminker、MGBoost、JuiceLab 的同窗投稿延迟、Helpful 数与分母，以及可复核的单位换算实例，见[同行投稿速度与核证](reports/同行投稿速度与核证-2026-12-13.md)。

| 服务 | 请求 | 入口 |
|---|---|---|
| X 候选与原帖 | GET `/2/notes/search/posts_eligible_for_notes`、GET `/2/tweets` | [读取和解析](../src/cnapi/get_api_eligible_posts.py) |
| X 额度、预评、投稿、回执 | GET `/2/notes/quota`、POST `/2/notes/evaluate`、POST `/2/notes`、GET `/2/notes/search/notes_written` | [额度](../src/public_quota.py) · [预评](../src/iterate.py) · [提交](../src/cnapi/submit_note.py) · [回执](../src/check_scores.py) |
| 模型 | POST `/responses`。本次部署用 `gpt-6.2-astra`，额外额度研究用 `gpt-6.2-sol`。检索调用可以打开来源，逐句核证使用已采集的材料。 | [模型适配器](../src/note_writer/llm_util.py) · [环境变量示例](../.env.example) |

完整线上参数、主模型当前的资格赛和公开阶段实验、4 种资格赛检索方案、19 个本地历史输入文件名见 [writer-profile.json](writer-profile.json)。其中 `arguments` 为从仓库根目录传给 `src/compete.py` 的参数；读者模型文件使用仓库内相同指纹的版本，资格赛阈值保留加载器需要的两个字段，生成的 skill memory 改用相对路径。生产部署延续原 SQLite 的队列、投稿回执、分组与重试记录。恢复原实例时需要该数据库及相应的私有历史输入；同学查看源码和跑测试只需仓库。

联网试写可按根目录 README 配置个人授权，再运行 `TEST_MODE=true uv run --locked python src/main.py --num-posts 2 --dry-run`。这会使用 X 和模型 API，打印试写结果。比赛账号的正式投稿由现有单实例负责。[账户和鉴权说明](../README.md) · [部署与实验细节](../ITERATION.md)

## Skills 与样例

- [note-writer-rsi](../.agents/skills/note-writer-rsi/SKILL.md) 用于比赛 writer 的迭代、实验判定和恢复。[逐句核证](../.agents/skills/note-writer-rsi/references/citation-audit.md) · [反馈摘要](../.agents/skills/note-writer-rsi/references/feedback.md)
- [misinformation-realtime-verification](../.agents/skills/misinformation-realtime-verification/SKILL.md) 供同学人工复核复杂事实，附按主张类型检索、评分表和渲染脚本。线上 writer 的自动终审由上表中的 Python 实现执行。
- 12 月 11 日北京时间 18:08 的官方回执共 39 条赛前稿。公开票数取自 12 月 11 日 UTC 完整归档。电竞稿可以同时用来观察读者为什么投 Helpful，以及一份准确的名单如何仍然缺少比赛对应关系。[正式回执摘要](reports/public-outcomes.json) · [逐条票数](reports/逐条投稿与读者票数-2026-12-11.md) · [电竞稿与负票复核](reports/NMR与读者负票复核-2026-12-11.md) · [35 条稿的引用审计](reports/逐稿引用复核-2026-12-11.md)
- 两种预测分别估计读者参与和达到 Helpful 的机会。部分历史研究只读取了一个评分分片，适合比较候选排序。精确票数需核全当期分片。[历史对照](reports/historical-vote-priority.json) · [冻结的分类权重](../.agents/skills/note-writer-rsi/references/reader-fit-2026-12-06.json)
