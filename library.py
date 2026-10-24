from collections import Counter

import numpy as np
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"


def doc_text(title, report):
    # what we embed for each video
    return f"{title}. Topics: {', '.join(report.topics)}. {report.summary}"


def embed(client, texts, task="RETRIEVAL_DOCUMENT"):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=256),
    )
    vectors = np.array([e.values for e in result.embeddings], dtype=float)
    # normalize so a dot product equals cosine similarity
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def usable(videos):
    # skip anything without a vector (for example from a bad uploaded file)
    return [v for v in videos if v.get("vector")]


def search(client, query, videos):
    videos = usable(videos)
    if not videos:
        return []

    q = embed(client, [query], task="RETRIEVAL_QUERY")[0]
    matrix = np.array([v["vector"] for v in videos])
    scores = matrix @ q
    order = np.argsort(scores)[::-1]
    return [(float(scores[i]), videos[i]) for i in order]


def group(videos):
    videos = usable(videos)

    # needs a few videos before clustering means anything
    if len(videos) < 4:
        return None

    # only imported here so the rest of the app stays fast
    from sklearn.cluster import KMeans
    from sklearn.metrics import