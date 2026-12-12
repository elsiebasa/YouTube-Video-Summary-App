import re
from collections import Counter

import requests
from google.genai import types
from pydantic import BaseModel

MODEL = "gemini-3.8-flash"

# small list, just enough to keep filler words from winning
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "it", "this", "that", "as", "at",
    "by", "be", "from", "they", "their", "its", "he", "she", "his", "her",
    "you", "your", "we", "our", "can", "will", "also", "has", "have", "had",
}


class VideoReport(BaseModel):
    summary: str
    topics: list[str]
    tone: str    # for example: educational, casual, persuasive
    level: str   # beginner, intermediate, or advanced


def get_video_info(link):
    # title and thumbnail from youtube's oembed endpoint
    r = requests.get(
        "https://www.youtube.com/oembed",
        params={"url": link, "format": "json"},
        timeout=10,
    )
    r.raise_for_status()
    data = r.json()
    return data["title"], data["thumbnail_url"]


def analyze(client, link):
    # one call: gemini watches the video and fills in the fields above
    response = client.models.generate_content(
        model=MODEL,
        contents=types.Content(parts=[
            types.Part(
                file_data=types.FileData(file_uri=link),
                video_metadata=types.VideoMetadata(fps=0.5),
            ),
            types.Part(text=(
                "Summarize this video concisely in 1-2 short paragraphs. "
                "Also give 3-5 short topic tags, the overall tone, "
                "and the difficulty level for a viewer."
            )),
        ]),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VideoReport,
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW,
            ),
        ),
    )
    return response.parsed


def key_sentences(text, n=3):
    # score each sentence by how common its words are across the whole text,
    # then keep the top n in their original order
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) <= n:
        return sentences

    words = [re.findall(r"[a-z']+", s.lower()) for s in sentences]
    freq = Counter(w for ws in words for w in ws if w not in STOPWORDS)

    scores = []
    for ws in words:
        useful = [w for w in ws if w not in STOPWORDS]
        # divide by length so long sentences don't win just for being long
        scores.append(sum(freq[w] for w in useful) / (len(useful) or 1))

    top = sorted(sorted(range(len(sentences)), key=lambda i: scores[i])[-n:])
    return [sentences[i] for i in top]
