import json

import streamlit as st
from google import genai

import library
import youtube_get

st.set_page_config(page_title="YouTube Video Summarization App", page_icon="🎬")


@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_data(show_spinner=False)
def video_info(url):
    return youtube_get.get_video_info(url)


@st.cache_data(show_spinner=False, ttl=3600)
def make_report(url):
    # repeat links come back instantly and don't use API quota
    return youtube_get.analyze(get_client(), url)


client = get_client()

# saved videos for this visit, keyed by link
if "videos" not in st.session_state:
    st.session_state["videos"] = {}
videos = st.session_state["videos"]

col1, col2 = st.columns([3, 1])

# youtube logo
col1.image("https://t3.ftcdn.net/jpg/03/00/38/90/360_F_300389025_b5hgHpjDprTySl8loTqJRMipySb1rO0I.jpg", width=250)

st.title("YouTube Video Summarization App")

tab1, tab2 = st.tabs(["Summarize", "My library"])

with tab1:
    user_input = st.text_input("Enter a YouTube Link:").strip()
    title = None

    # show the title and thumbnail
    if user_input:
        try:
            title, thumbnail_url = video_info(user_input)
            st.markdown(f'<p style="font-size: 32px;">{title}</p>', unsafe_allow_html=True)
            st.image(thumbnail_url, caption="Video Thumbnail")
        except Exception:
            st.write("An error occurred: URL not found")

    # button to make the summary
    if st.button("Summarize!"):
        if not user_input:
            st.write("Please enter a valid YouTube link")
        elif title is None:
            st.write("Please enter a valid YouTube link")
        else:
            with st.spinner("Generating video summary..."):
                try:
                    report = make_report(user_input)
                    st.session_state["last"] = {"url": user_input, "report": report}
                except Exception as e:
                    st.session_state.pop("last", None)
                    st.write(f"An error occurred: the video may be private or the free limit was hit. {e}")
                    report = None

                # save it to the library (separate try so a failure keeps the summary)
                if report and user_input not in videos:
                    try:
                        vector = library.embed(client, [library.doc_text(title, report)])[0]
                        videos[user_input] = {
                            "url": user_input,
                            "title": title,
                            "summary": report.summary,
                            "topics": report.topics,
                            "vector": vector.tolist(),
                        }
                    except Exception:
                        st.caption("Couldn't save this one to the library.")

    # show the latest result (it stays visible when other widgets rerun the page)
    last = st.session_state.get("last")
    if last and last["url"] == user_input:
        report = last["report"]
        st.write(report.summary)

        st.subheader("Key points")
        for sentence in youtube_get.key_sentences(report.summary):
            st.write("- " + sentence)

        st.write("**Topics:** " + ", ".join(report.topics))
        st.write(f"**Tone:** {report.tone}  |  **Level:** {report.level}")

with tab2:
    if not videos:
        st.write("Nothing saved yet. Summarize a video and it shows up here.")
    else:
        # search by meaning
        query = st.text_input("Search your summaries (by meaning, not exact words):")
        if query:
            try:
                for score, v in library.search(client, query, list(videos.values()))[:5]:
                    st.markdown(f"**{v['title']}**  (match {score:.2f})")
                    st.caption(v["url"])
                    st.write(v["summary"][:200] + "...")
            except Exception as e:
                st.write(f"Search failed: {e}")

        # groups made with KMeans
        st.subheader("Groups")
        groups = library.group(list(videos.values()))
        if groups is None:
            st.write("Save at least 4 videos to see them grouped by topic.")
        else:
            for name, items in groups.items():
                with st.expander(f"{name} ({len(items)})"):
                    for v in items:
                        st.write(f"- [{v['title']}]({v['url']})")

    # the app's storage resets when it restarts, so let people keep a copy
    st.divider()
    if videos:
        st.download_button(
            "Download my library",
            json.dumps(list(videos.values())),
            file_name="library.json",
        )
    uploaded = st.file_uploader("Load a saved library", type="json")
    if uploaded:
        for v in json.load(uploaded):
            videos[v["url"]] = v