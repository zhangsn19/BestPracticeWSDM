"""Summarize dated topic assignments with separate post and Note denominators."""
import csv
import sys
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
from study_post_topics import originals, day_ms


def metrics(rows):
    notes = sum(r[4] for r in rows)
    wins = sum(r[3] for r in rows)
    hits = sum(r[3] > 0 for r in rows)
    multiple = sum(r[3] > 1 for r in rows)
    return [len(rows), hits, f"{hits/len(rows):.2%}", notes, wins, f"{wins/notes:.2%}", multiple]


def report(root, names):
    labels = np.load(root / "topic_labels.npy")
    rows = list(originals(root))
    assert list(np.load(root / "topic_vectors.npz")["ids"]) == [r[0] for r in rows]
    with (root / "topic_posts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["簇", "话题", "原帖", "UTC日期", "语言", "Note数", "72h CRH数"])
        for k, (pid, _, at, wins, notes, lang) in zip(labels, rows, strict=True):
            writer.writerow([k, names[k], "https://x.com/i/status/" + pid,
                             datetime.fromtimestamp(at / 1000, UTC).date(), lang, notes, wins])
    table = []
    for name in sorted(set(names)):
        group = [r for k, r in zip(labels, rows) if names[k] == name]
        early = [r for r in group if r[2] < day_ms("2026-11-25")]
        late = [r for r in group if r[2] >= day_ms("2026-11-29")]
        table.append([name, *metrics(group), *metrics(early)[3:6], *metrics(late)[3:6]])
    table.sort(key=lambda r: -r[5]/r[4])
    with (root / "topic_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["话题", "帖数", "命中帖", "命中率", "Note数", "72h CRH", "Note成功率", "多条命中帖",
                         "前期Note", "前期CRH", "前期成功率", "后期Note", "后期CRH", "后期成功率"])
        writer.writerows(table)
    for row in table:
        print(*row)
    print("Total", *metrics(rows))


# Names assigned from nearest posts and salient terms before viewing CRH rates.
TOPICS = [
    "金融与加密资产", "混合与短评", "个人经历与故事", "混合与短评",
    "警务执法与治安", "电影与漫威系列", "混合与短评", "混合与短评",
    "混合与短评", "社会争议与公共言论", "足球与俱乐部", "英伟达与高管动态",
    "混合与短评", "医疗健康与疫苗", "其他体育赛事与联赛", "移民与文化争议",
    "AI产品与科技发布", "宗教与历史争议", "混合与短评", "历史与国际关系",
    "科技产业与AI研究", "国际政治与外交", "政府与公共政策", "电子游戏与GTA系列",
    "自然灾害与突发事件", "混合与短评", "社会事件与现场视频", "明星与流行文化",
    "美国选举与政党", "公共支出与税收", "自然奇观与科学影像", "收入与生活成本",
    "混合与短评", "交通出行与事故", "混合与短评", "国际冲突与战事",
]

if __name__ == "__main__":
    report(Path(sys.argv[1]), TOPICS)
