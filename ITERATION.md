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

下一轮在同一批样本上对比官方 starter 和双阶段版本，记录证据核验通过率、跳过率、每条草稿耗时和服务端评分。正式赛目标是提高 CRH 条数，同时观察提交量和每条获评 CRH 的成本。总榜允许任意模型。开放权重专项要求在整个正式计分期满足所报档位的模型规模限制。

已有 OAuth 1.0a 的旧应用可在本地 .env 设置 X_AUTH_MODE=oauth1 和四个 X 凭据字段，运行同样的命令。资格赛 feed 已用旧应用做只读验证。官方公告给出的旧应用迁移截止日为 2027 年 1 月 31 日。

## 第三方模型网关

将 `NOTE_MODEL_BASE_URL`、`NOTE_MODEL_API_KEY` 和 `NOTE_MODEL_NAME` 配置在本地 .env。非默认网关只使用自己的密钥。模型必须能通过 Responses API 检索并返回可解析的 JSON。模型列表中出现的名称不代表账户有可用渠道。接入新的网关时，先用公开的合成样本验证，再用资格赛 feed 做 dry run。Grok 额度可用于 xAI 后端，其他符合赛事规则的模型也可参加总榜。[主办方赛事说明](https://wsdmcup2027.github.io/)

## 持续质量试跑

`uv run --locked python src/iterate.py --evaluate` 读取资格赛 feed，交替测试配置的模型，并把帖子 ID、草稿和每项判断追加到 .run/quality.jsonl。至少一条草稿通过格式与证据核验后结束本轮。使用 --evaluate 时，还要求该草稿的 X claim-opinion 分数大于零。这个入口不发布注释。每轮从当前 feed 取样，日志保留在本地。

## 正式 Note 的评分与引用

`uv run src/check_scores.py --public` 按正式 Note ID 去重，列出最新评级和已提交正文中的链接。账号有权限且同一评分模型的三个评分者因子组都有完整票数时，才给出该模型报告的票数。X 最多返回最近 500 票。Note 自身的 Factor 在这个接口中不可见。[X API 说明](https://github.com/twitter/communitynotes/blob/main/documentation/api/overview.md)

`src/early_rating_reasons.py` 从公开评分快照计算 `ratings_at_eight_hours`。限于八小时时尚未获得明确评级、且在样本中最终有评分的 API writer Note。按八小时内不同评分者人数和正文中的不同 URL 数分组，观察到七十二小时首次明确评级为 CRH 的条数。RSI 分别读取前后两个时段的计数，用于设计后续对照；策略晋级仍取决于本队的同龄正式结果。

## 早期资格赛入口

`uv run --locked python src/iterate.py --submit-test --models gpt-5.4,gpt-6.2-astra --posts 24 --workers 8 --rounds 24 --log .run/qualification.jsonl` 向 X 测试模式提交通过来源核验且 X 草稿评分为正的 Note。提交成功后记录 Note ID，每轮读取已有测试注释及评估进度。支持用 --seed-log 恢复此前有正分记录的草稿。本入口始终显式提交 test_mode=true。X 发放公开写入权限后，公开提交流程走官方 starter 的非测试路径。

用户授权转公开时，可加 `--publish-when-admitted --rounds 0`。进程会保存已处理候选和提交记录，持续跟踪资格赛。在 X 开放正式 feed 后，才从该 feed 自动筛选一条近 8 小时内的候选，通过相同格式、来源和正分门槛后提交首条公开候选，记录成功的 Note ID 后结束。该 Note 仍由 X 的贡献者评分决定是否广泛展示。

## 运行 RSI writer

X 一旦开放正式 feed，writer 就持续写正式 Note，包括计分前。正式初筛和独立确认时，每个帖子的现用策略先完成研究、独立核验和 X 预评，符合条件就排入提交队列并尝试提交，再为同帖运行实验策略。正式 Note ID 与后台对照结果分别记录。重启时没有取得实验结果的对照单列。

主办方建议连续消费正式 feed、跳过首次拉取的存量，并考虑在原帖未满八小时时发 Note。总榜按计分期投稿的 CRH 数排名。使用 `src/public_timing.py --eight-hour-boundary` 配合同一发布日期的 notes、status 和 enrollment 档案，可比较不同帖龄下，Note 创建后 72 小时内首次明确获评 CRH 的比例。每组保留缺失状态的分母，同时比较同一帖子在八小时时点两侧由不同作者发布的 Note。本队是否有候选因此错过，应查 `public_intake_by_first_observation` 中审计首页之后的新到记录及队列过期的草稿。[主办方运营建议](https://wsdmcup2027.github.io/tips.html) · [赛制](https://wsdmcup2027.github.io/)

公开阶段可启用 `--public-evidence-retry`。当正式初筛或确认阶段的现用策略未通过证据核验，或报告证据不足时，writer 保留首次结果，在当前 feed 仍可见且未满八小时的帖子上比较两种补查方式。一组沿用原检索，另一组寻找能判定具体主张的原始记录。两组均重新核验证据并要求 X 预评分大于零。按入组、起草、正式提交和已满 72 小时且能对上原文的 CRH 统计结果。补查使用常规批次余下的名额。

`public_evidence_retry_coverage` 记录初筛和确认阶段有证据缺口的帖子数、入组数和已完成补查数。只跑了主策略的帖子从启用记录时起纳入统计，与同时跑过对照策略的帖子分别分组。尚未入组的帖子可区分仍在八小时内、已过期以及已有其他分配或投稿。补查若需要找回已离开首页的帖子，与常规待处理帖共用最多两页的查询预算；只有赛事 feed 再次返回该帖才会研究。正式质量试验中的分配独立保留。

正式 feed 首页一经返回就保存新帖的首次观测时间，即使后续回执同步失败，下一批仍可在八小时内从后续页找回该帖。`public_intake_by_first_observation` 分列首次记录已满八小时、以及首次记录时仍年轻但研究前已过期的帖子。升级时首页中首次记录就已超龄的帖子另列，其过往出现时间未知。

使用 `--public-reader-query-retry` 会在同一次补查中对有读者线索的新入组帖单独随机分组。一组从原帖规划查询，另一组在规划查询时额外参考入组时的读者线索。两组最多各查两次，同样核验原始来源，写稿和核验都不接收读者原文。无读者线索的帖子继续参加原有补查对照。按 `public_evidence_retry` 中的实验、入组时段和首次失败原因比较各组。从检索返回来源、过核验且引用该来源，到 X 正预评和确认提交分别计数。72–84 小时内从同一条官方回执核对 Note ID、正文和评级；同龄 CRH、仍需评级以及缺失数据各自列出。

`--public-shadow-recheck` 使用常规服务和上述补查之后的剩余名额。正式新帖在同帖对照中仅候选策略得到 X 正预评时，先等主策略及其适用的证据补查结束。原帖仍在赛事 feed、未满八小时且没有其他正式投稿或质量试验分配时，才按当时代的候选策略从头检索和核验。研究者只收到本轮帖子及策略，再次得到有限正分才进入同一正式投稿队列。

在 `public_evidence_retry` 的 `shadow_reproduction` 组，分别统计入组、实际复查、起草、再次正分和正式 Note ID。离开 feed 和过期的入组帖保留在分母。获得官方 Note ID 的稿件按相同正文核对 72–84 小时评级。此组按对照结果筛选，只能衡量这些候选帖的补查产量和获评情况；比较两种策略在全部新帖上的效果仍用独立的前瞻对照。

`public_media_yield` 按原帖有附件、无附件和未知分别统计新到帖、研究帖、起草帖和正式回执。可用图片包括原帖、引用和回复里的照片或视频封面。传入研究流程的图片按帖去重，同一帖的线上策略、对照或补查任一调用带图即计一次。到达、研究和提交按各自发生时间区分计分前和计分期。当前 CRH 与提交后 72–84 小时的评级分别记录。

`reader_query` 让查询规划模型用读者建议中的实体、日期或出处寻找可核验的原始记录。回放 `src/replay_reader_queries.py` 在同帖上比较两种检索，两组均最多查两次，写作和独立核验采用同一流程。首屏研究样本与正式新帖补查仍缺少证据的样本分开报告。对照中关闭直接向写作模型提供读者建议的选项。反馈统计找回来源、通过核验且引用找回来源的草稿，以及 X 正预评。正式策略仍以新帖和官方人评检验。

`score_outcomes.py` 的 `public_delivery_seconds` 将正式提交分为原帖创建至首次观测、首次观测至同稿通过预评、通过预评至 X 创建 Note 三段。相同正文有多次正预评时单列。历史对照 `src/public_timing.py` 在同一帖子上选取一小时内两位 API 作者的注释，在多个帖子间配平这两位作者谁先发，再比较各自 72 小时内首次非 NMR 状态为 CRH 的数量。可用 `--help` 查看归档参数，汇总存为 `.run/public-timing.json` 供后续 RSI 读取。

启用 `--learn-from-feedback --compare-media` 时，RSI 可以根据实际附件覆盖和过去单独测试媒体输入的配对结果，提出“开启或关闭图片输入”这一项变化。在仍可见、未投稿且证据补查后仍无法核实的正式帖上，用 `src/replay_public_media.py --model MODEL --log .run/replays/public-media-RUN.jsonl` 比较附图与纯文本研究。两组使用相同检索、核验和 X 预评。回放仅记录结果，正式 writer 在新帖子上检验策略并跟踪人评。

领奖活跃度要求是八个正式计分周中至少六周各提交 35 条。公开回执里的 `weekly_prize_activity` 用正式 Note ID 的创建时间归周，给出各周已确认条数、距 35 条的差额和已达标周数。总榜按计分期 CRH 总数排序，同分时先比较投稿总数，较少者优先。[赛事排名与领奖规则](https://wsdmcup2027.github.io/)

当前参赛使用 `.venv/bin/python src/compete.py --model MODEL --publish-when-admitted` 启动单个 writer。X 正式 feed 首次成功响应后，它记录当时已存在的帖子。每个正式批次结束后等待 30 秒，再检查新到的候选。按原帖在正式提交时的年龄分组，比较提交后 72–84 小时的 CRH 率。首条提交成功后继续处理下一条，计分前也运行。正式 Note ID 确认提交，计分期以 X 的 CRH 和主办方榜单检验成绩。它沿用已有模型、X 授权及核验配置。去掉公开发布参数可以只跑资格赛。另一种入口 `.venv/bin/python src/compete.py --public-corpus --publish-when-admitted` 只用本机文本匹配，独立读取 Full Fact 的公开订阅和 ClaimReview。这个入口要求原帖完整陈述与被核查主张匹配，保留原文的纠正说明，经 X 正分评估后才提交，因而覆盖范围有限。

资格赛可用 `--test-qualify-score-band` 检查筛选偏差。实验冻结此前已核验、X 预评在 [−0.25, 0] 且未提交的原稿。帖子再次出现在测试 feed 时，独立查证来源，判断原帖是否需要这条注释、能否选出适用的误导标签，再对原文重新预评。新分仍在区间和新分转正分别统计。实验最多提交 3 条测试稿，按正文摘要和 Note ID 对上三项 High 后才继续，任一项出现 Medium 或 Low 就停止。首次 50 条名额用完或正式 feed 开放后停止纳入。[主办方预评建议](https://wsdmcup2027.github.io/tips.html)

正式运行启用 `--public-quota-fill --public-research-on-quota` 后，保留同轮的不同稿件。前两份不同稿均为非正分、至少一份达到 −0.5 且上下文完整时，同一模型另开一次独立检索，只看原帖与检索线索，优先核对主管机构的规则、原始数据和逐字记录。明确判定无需注释时，交回独立复议流程。

−0.5 到 0 是本地试行的复核区间。进入这个区间的稿件必须有直接证据或完整记录，逐项核对来源、主体、原文摘录和全部事实表述，并将一手来源对应到具体段落。入队后仍按原流程重新获取原帖并终审。同批不同原帖优先选择直接纠错，再比较预评分。日志 `public_quota_decision.basis` 中的 `primary_passage` 表示经过额外核验，原始预评分保留。统计 CRH 时应按实际提交的正文摘要和回执匹配，不能用同一原帖下其他写手的成绩替代。

后续实验 `--test-fresh-score-band` 先冻结现用检索策略和一批未提交的新实验帖。按此前不同稿件首次预评的最高值，分为 [−0.25, 0] 和 [−0.5, −0.25) 两组，两组使用相同流程。帖子出现在测试页且该批常规任务完成后仍有空余额度时，writer 才重新检索，不向研究模型展示旧稿或旧分。已打过分的相同文本跳过。初评至少 −0.25 的新稿需按原文再通过独立来源核验、必要性判断和 X 复评。输出按组保留分配、尝试、起草、获预分与官方三 High 的数量，新旧实验合计最多提交三条测试稿。用 `archived_receipts` 和 `fresh_research` 核对两批结果。

模型版用同一批帖子的两个版本进行初筛（12 帖）和独立确认（另外 24 帖）。两组经过相同格式、证据核验和 X 草稿评分。候选版能产生合格草稿且覆盖量持平或增加，才进入官方质量对照。对照开始前按帖子分配策略，测试期约一半分给候选，公开期约五分之一，每组最多预留 8 次提交。资格赛逐条核对三项是否全部 High；公开期在每条发出 72–84 小时时固定一次 CRH 观测。官方榜单随后的评级另行跟踪。

质量对照要求同一条官方回执同时给出匹配的 Note ID、提交正文及评级，并检查投稿来自分配到的策略或其改写。正式稿在 72–84 小时窗口内记录首次匹配的评级，缺失者留在已提交分母中。资格赛官方三 High 与能逐字归到某个实验策略的三 High 分别统计。两组都没有官方成功样本时保留现用策略。正式质量对照在 `ratings_at_72h` 中分别记录已观测的 CRH、NMR 和 CRNH，对照结果仍使用 72–84 小时窗口。晋级要求每条已评提交、每个分配帖、每个生成过草稿的帖子的成功比例都持平或提高，同时在覆盖量的配对符号检验或官方质量的单侧 Fisher 检验中观察到改进（单次阈值 0.05）。缺少结果的样本单列。七天仍缺数据则保留当前策略。这些小样本统计用于控制切换，不保证未来每帖成功的概率。运行 `.venv/bin/python src/funnel.py` 查看真实帖数、草稿、评分次数及官方成功结果的不同分母。研究版会把候选上下文、稿件及汇总反馈发送给配置的模型提供方。

正式回执的实时票数不可见时，运行 `.venv/bin/python src/check_scores.py --public --rating-snapshot YYYY-MM-DD`，使用 X 快照的 UTC 发布日期。`--archive-root` 默认为 `.run/x-public-data`，下按 `YYYY/MM/DD` 分目录。每个 `--fetch-archive` 对应一个官方分片，例如 `noteRatings/ratings-00008.zip`；需要核实零票时可同时指定 `notes/notes-NNNNN.zip`。归档按 Note ID 和评分者去重。分片不全时，有命中可报人数下界。核实过该日官方评分分片总数后可传 `--published-rating-shards N`，全部通过校验才报精确人数。零票还须同日 Note 文件证实收录。快照滞后约 48 小时，输出的截止时间是上界，各日累计人数分开记录。[X 公开快照说明](https://github.com/twitter/communitynotes/blob/main/documentation/under-the-hood/download-data.md)

`.run/competition.sqlite3` 保存每代策略、成对结果、页游标、已提交的 Note ID 和待核对的写请求。写入结果不明时通过官方回执对账。原路径重启可续跑。`.venv/bin/python src/rsi.py` 查询实验报告，`.venv/bin/python src/rsi.py --replay-legacy .run/qualification.jsonl` 回放已有改写记录。后台记录 `.run/competition.jsonl` 的 `official_receipts` 事件可核对测试评估和公开注释的评级。计分日期暂按 UTC 日界线，最终以官方榜单为准。采用日期见[赛程和评分规则](https://wsdmcup2027.github.io/)。
