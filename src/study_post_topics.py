"""Offline semantic topic clustering. The embedding and clustering steps never read ratings."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from post_cohorts import prose
from study_post_cohorts import day_ms, DAY


def originals(root):
    posts = json.loads((root / "posts.json").read_text())
    status = json.loads((root / "status.json").read_text())
    seen = set()
    for line in (root / "texts.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        pid = row["id"]
        at = (int(pid) >> 22) + 1288834974657
        body = prose(row.get("text", ""))
        if len(body.casefold()) < 12 or body.casefold() in seen or at + 4 * DAY > day_ms("2026-12-09"):
            continue
        if not all(n in status for n in posts[pid]):
            continue
        seen.add(body.casefold())
        wins = sum(first == "CURRENTLY_RATED_HELPFUL" and 0 <= when - created <= 3 * DAY
                   for created, first, when, _ in (status[n] for n in posts[pid]))
        yield pid, body, at, wins, len(posts[pid]), row["lang"]


def embed(root, texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(10)
    tokenizer = AutoTokenizer.from_pretrained(root / "e5", local_files_only=True)
    model = AutoModel.from_pretrained(root / "e5", local_files_only=True).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = np.empty((len(texts), 384), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 48):
            batch = order[start:start+48]
            inputs = tokenizer(["query: " + texts[i] for i in batch], padding=True,
                               truncation=True, max_length=160, return_tensors="pt")
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            result[batch] = ((hidden * mask).sum(1) / mask.sum(1)).numpy()
            if start % 960 == 0:
                print("Encoded", start + len(batch), flush=True)
    return normalize(result)


def main(root):
    rows = list(originals(root))
    print(len(rows), flush=True)
    cache = root / "topic_vectors.npz"
    ids = [r[0] for r in rows]
    if cache.exists():
        data = np.load(cache)
        assert list(data["ids"]) == ids
        vectors = data["vectors"]
    else:
        vectors = embed(root, [r[1] for r in rows])
        np.savez(cache, ids=ids, vectors=vectors)
    # Shrink each language offset towards the pooled mean for small languages.
    x = vectors - vectors.mean(axis=0)
    languages = np.array([r[5] for r in rows])
    for language in np.unique(languages):
        mask = languages == language
        x[mask] -= x[mask].sum(axis=0) / (mask.sum() + 10)
    x = normalize(x)
    model = KMeans(n_clusters=36, n_init=12, random_state=42).fit(x)
    distances = model.transform(x)
    with (root / "topic_preview.txt").open("w", encoding="utf8") as f:
        for k in range(36):
            members = np.where(model.labels_ == k)[0]
            nearest = members[np.argsort(distances[members, k])]
            print(k, len(members), " | ".join(rows[i][1][:90] for i in nearest[:5]), file=f)
    np.save(root / "topic_labels.npy", model.labels_)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
