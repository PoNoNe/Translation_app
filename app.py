# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import os
import re
import time
from io import StringIO
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from dotenv import load_dotenv

try:
    from langdetect import detect_langs
except ImportError:  # Optional dependency for language fallback
    detect_langs = None

try:
    from openai import OpenAI
except ImportError:  # Optional dependency for Summary mode
    OpenAI = None

BASE_URL = "https://openlibrary.org"

LANG_NAME_TO_OL = {
    "english": "eng",
    "japanese": "jpn",
    "polish": "pol",
    "french": "fre",
    "german": "ger",
    "spanish": "spa",
    "italian": "ita",
    "portuguese": "por",
    "russian": "rus",
    "chinese": "chi",
    "korean": "kor",
}

LANG_ISO2_TO_OL = {
    "en": "eng",
    "ja": "jpn",
    "pl": "pol",
    "fr": "fre",
    "de": "ger",
    "es": "spa",
    "it": "ita",
    "pt": "por",
    "ru": "rus",
    "zh": "chi",
    "ko": "kor",
}
LANG_CODE_TO_NAME = {v: k.title() for k, v in LANG_NAME_TO_OL.items()}



st.set_page_config(page_title="Translation Checker", page_icon="📚")

st.title("Translation Checker")
st.caption("Check which Japanese authors have translations in a target language.")

st.sidebar.header("Search Options")
data_source = st.sidebar.selectbox(
    "Data source",
    ["Open Library (API)", "Japan Foundation DB (link)", "Japanese Literature in English (link)"],
    index=0,
)
mode = st.sidebar.selectbox("Mode", ["Basic", "Summary"], index=0)
use_lang_fallback = st.sidebar.checkbox("Language detection fallback (unlabeled editions)", value=False)
fallback_threshold = st.sidebar.slider(
    "Fallback confidence threshold",
    min_value=0.50,
    max_value=0.95,
    value=0.70,
    step=0.05,
)
include_non_jpn_without_lang = st.sidebar.checkbox(
    "Include non-Japanese titles even if language is unknown",
    value=False,
)
supplemental_search = st.sidebar.checkbox(
    "Supplement with edition search (author name)",
    value=False,
)
fast_mode = st.sidebar.checkbox("Fast mode (fewer editions per work)", value=True)
max_editions_per_work = st.sidebar.slider(
    "Max editions per work",
    min_value=50,
    max_value=500,
    value=150,
    step=50,
    disabled=not fast_mode,
)

summary_output = None
if mode == "Summary":
    summary_output = st.sidebar.selectbox("Summary language", ["English"], index=0)
    generate_ai = st.sidebar.checkbox("Use AI when no annotation", value=False)

max_works = st.sidebar.slider("Max works to scan", min_value=20, max_value=300, value=120, step=20)

st.subheader("Search")

author_query = st.text_input("Author name (kanji or romaji)", placeholder="芥川 龍之介 / Akutagawa Ryunosuke")

if data_source != "Open Library (API)":
    st.subheader("External Sources")
    if data_source == "Japan Foundation DB (link)":
        st.write("Open the Japan Foundation translation database and search manually.")
        st.link_button(
            "Open Japan Foundation DB",
            "https://www.bookmark.jpf.go.jp/e/database/",
        )
    elif data_source == "Japanese Literature in English (link)":
        st.write("Open the Japanese Literature in English database and search manually.")
        st.link_button(
            "Open Japanese Literature in English",
            "https://japaneseliteratureinenglish.com/",
        )
    elif data_source == "CSV upload":
        st.write("Upload your own CSV with columns like: title, translated_title, language, year.")
        uploaded_csv = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_csv:
            content = uploaded_csv.read().decode("utf-8", errors="replace")
            reader = csv.DictReader(StringIO(content))
            rows = list(reader)
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("No rows found in the CSV.")
    st.info("Switch to Open Library (API) to use automatic lookup.")
    st.stop()

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key) if OpenAI and api_key else None


@st.cache_data(show_spinner=False)
def _fetch_json(url: str, params: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def _language_name(code: str) -> str:
    return LANG_CODE_TO_NAME.get(code, code)


def _search_authors(query: str) -> List[Dict[str, object]]:
    if not query:
        return []
    queries = [query]
    ascii_only = all(ord(c) < 128 for c in query)
    if ascii_only:
        parts = [p for p in query.strip().split() if p]
        if len(parts) == 2:
            queries.append(f"{parts[1]} {parts[0]}")

    results: Dict[str, Dict[str, object]] = {}
    for q in queries:
        data = _fetch_json(
            f"{BASE_URL}/search/authors.json",
            params={"q": q, "fields": "key,name,alternate_names,top_work,work_count"},
        )
        for doc in data.get("docs", []):
            key = doc.get("key")
            if key:
                results[key] = doc
    return list(results.values())


def _author_label(author: Dict[str, object]) -> str:
    name = author.get("name", "")
    top_work = author.get("top_work") or ""
    work_count = author.get("work_count")
    if work_count is None:
        return f"{name}"
    if top_work:
        return f"{name} — {top_work} ({work_count} works)"
    return f"{name} ({work_count} works)"


def _normalize_name(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())




def _pick_exact_author(authors: List[Dict[str, object]], query: str) -> Optional[Dict[str, object]]:
    if not authors or not query:
        return None
    norm_query = _normalize_name(query)
    query_variants = {norm_query}
    ascii_only = all(ord(c) < 128 for c in query)
    if ascii_only:
        parts = [p for p in norm_query.split(" ") if p]
        if len(parts) == 2:
            query_variants.add(f"{parts[1]} {parts[0]}")
    matches = []
    for author in authors:
        name = author.get("name") or ""
        if _normalize_name(name) in query_variants:
            matches.append(author)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    # If multiple exact matches, pick the one with the highest work_count.
    return max(matches, key=lambda a: a.get("work_count") or 0)


def _get_author_works(author_key: str, limit: int) -> List[Dict[str, object]]:
    works: List[Dict[str, object]] = []
    offset = 0
    while len(works) < limit:
        data = _fetch_json(
            f"{BASE_URL}/authors/{author_key}/works.json",
            params={"limit": 100, "offset": offset},
        )
        entries = data.get("entries") or data.get("works") or []
        if not entries:
            break
        works.extend(entries)
        offset += len(entries)
        if len(entries) < 100:
            break
    return works[:limit]


def _search_editions_by_author(author_name: str, limit: int = 200) -> List[Dict[str, object]]:
    data = _fetch_json(
        f"{BASE_URL}/search.json",
        params={
            "author": author_name,
            "limit": limit,
            "fields": "key,title,author_name,language,first_publish_year,edition_key",
        },
    )
    return data.get("docs", [])


def _get_work_detail(work_key: str) -> Dict[str, object]:
    return _fetch_json(f"{BASE_URL}{work_key}.json")


def _extract_description(data: Dict[str, object]) -> Optional[str]:
    desc = data.get("description")
    if isinstance(desc, dict):
        value = desc.get("value")
        return value.strip() if isinstance(value, str) and value.strip() else None
    if isinstance(desc, str) and desc.strip():
        return desc.strip()
    return None


def _detail_has_author(detail: Dict[str, object], author_key: str) -> bool:
    authors = detail.get("authors") or []
    for author in authors:
        if isinstance(author, dict):
            ref = author.get("author") or author
            if isinstance(ref, dict):
                key = ref.get("key", "")
            else:
                key = ""
        else:
            key = ""
        if isinstance(key, str) and key.endswith(f"/{author_key}"):
            return True
    return False




def _extract_year(text: str) -> Optional[int]:
    if not text:
        return None
    match = re.search(r"(1[5-9]\d{2}|20\d{2})", text)
    if match:
        return int(match.group(1))
    return None


def _looks_japanese(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", text))


def _extract_language_codes(edition: Dict[str, object]) -> List[str]:
    languages = edition.get("languages") or []
    codes = []
    for lang in languages:
        if isinstance(lang, dict):
            key = lang.get("key", "")
            if isinstance(key, str) and "/languages/" in key:
                codes.append(key.split("/")[-1])
        elif isinstance(lang, str) and "/languages/" in lang:
            codes.append(lang.split("/")[-1])
    return codes


def _guess_language_code(edition: Dict[str, object], threshold: float) -> Optional[str]:
    # Heuristic 1: publisher/place hints
    hints = []
    for key in ("publish_places", "publishers"):
        value = edition.get(key) or []
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list):
            hints.extend([str(v) for v in value if v])
    hint_text = " ".join(hints).lower()
    if hint_text:
        country_map = {
            "eng": ["usa", "united states", "uk", "england", "london", "new york", "canada", "australia"],
            "pol": ["poland", "polska", "warszawa", "warsaw", "krakow", "kraków"],
            "fre": ["france", "paris", "lyon", "belgium", "québec", "quebec"],
            "ger": ["germany", "deutschland", "berlin", "munich", "münchen", "austria", "wien", "vienna"],
            "spa": ["spain", "españa", "madrid", "barcelona", "mexico", "argentina"],
            "ita": ["italy", "italia", "roma", "rome", "milano", "milan"],
            "por": ["portugal", "lisbon", "lisboa", "brazil", "brasil", "rio"],
            "rus": ["russia", "moscow", "moskva", "saint petersburg", "petersburg"],
            "chi": ["china", "beijing", "peking", "shanghai", "taipei", "hong kong"],
            "kor": ["korea", "seoul", "busan"],
            "jpn": ["japan", "tokyo", "osaka", "kyoto"],
        }
        for code, tokens in country_map.items():
            for token in tokens:
                if token in hint_text:
                    return code

    # Heuristic 2: language detection on edition text fields
    if not detect_langs:
        return None
    text_parts = []
    for key in ("title", "subtitle", "description", "notes", "first_sentence"):
        value = edition.get(key)
        if isinstance(value, dict):
            value = value.get("value")
        if isinstance(value, str) and value.strip():
            text_parts.append(value.strip())
    if not text_parts:
        return False
    text = " ".join(text_parts)
    try:
        guesses = detect_langs(text)
    except Exception:
        return False
    if not guesses:
        return None
    top = guesses[0]
    if top.prob < threshold:
        return None
    detected = LANG_ISO2_TO_OL.get(top.lang, top.lang)
    return detected


def _get_translation_stats(
    work_key: str,
    allow_guess: bool,
    threshold: float,
    include_unknown: bool,
    edition_limit: Optional[int],
) -> Tuple[int, Optional[int], Optional[int], List[str], List[str]]:
    count = 0
    years: List[int] = []
    titles: List[str] = []
    languages_found: List[str] = []
    offset = 0
    while True:
        data = _fetch_json(
            f"{BASE_URL}{work_key}/editions.json",
            params={"limit": 100, "offset": offset},
        )
        entries = data.get("entries", [])
        if not entries:
            break
        if edition_limit is not None and offset >= edition_limit:
            break
        for edition in entries:
            lang_codes = _extract_language_codes(edition)
            if not lang_codes and allow_guess:
                guessed = _guess_language_code(edition, threshold)
                if guessed:
                    lang_codes = [guessed]
            lang_codes = [code for code in lang_codes if code]
            non_jpn = [code for code in lang_codes if code != "jpn"]
            if not non_jpn:
                title = edition.get("title")
                if include_unknown and isinstance(title, str) and title.strip() and not _looks_japanese(title):
                    count += 1
                    if title.strip() not in titles:
                        titles.append(title.strip())
                    continue
                continue
            count += 1
            for code in non_jpn:
                if code not in languages_found:
                    languages_found.append(code)
            title = edition.get("title")
            if isinstance(title, str) and title.strip():
                if not _looks_japanese(title):
                    titles.append(title.strip())
            year = None
            if isinstance(edition.get("publish_year"), list):
                years.extend([y for y in edition.get("publish_year") if isinstance(y, int)])
            else:
                year = _extract_year(str(edition.get("publish_date", "")))
                if year:
                    years.append(year)
        offset += len(entries)
        if len(entries) < 100:
            break
        time.sleep(0.1)
    if years:
        return count, min(years), max(years), titles, languages_found
    return count, None, None, titles, languages_found


def _generate_summary_text(
    title: str,
    description: Optional[str],
    subjects: List[str],
    output_lang: str,
    target_lang_name: str,
) -> Optional[str]:
    if not client:
        return None
    subject_text = ", ".join(subjects[:10])
    base = f"Title: {title}\n"
    if description:
        base += f"Annotation: {description}\n"
    if subject_text:
        base += f"Subjects: {subject_text}\n"
    language_note = "English" if output_lang == "English" else target_lang_name
    prompt = (
        "Write a short 2-4 sentence summary for non-specialists.\n"
        f"Output language: {language_note}.\n"
        "Use the information provided and do not invent details.\n\n"
        f"{base}"
    )
    response = client.responses.create(
        model="gpt-4o-mini",
        input=[{"role": "user", "content": prompt}],
    )
    text = response.output_text.strip()
    return text if text else None


if author_query:
    if use_lang_fallback and not detect_langs:
        st.warning("Language fallback is enabled but langdetect is not installed.")

    with st.spinner("Searching authors..."):
        authors = _search_authors(author_query)

    if not authors:
        st.warning("No authors found. Try a different spelling or script.")
        st.stop()

    selected_author = _pick_exact_author(authors, author_query)
    if not selected_author:
        if len(authors) == 1:
            selected_author = authors[0]
        else:
            options = {_author_label(a): a for a in authors[:20]}
            label = st.selectbox("Select author", list(options.keys()))
            selected_author = options[label]

    author_key = selected_author.get("key", "").replace("/authors/", "")
    if not author_key:
        st.error("Author record is missing a key.")
        st.stop()

    with st.spinner("Loading works..."):
        works = _get_author_works(author_key, max_works)

    if not works:
        st.warning("No works found for this author in Open Library. Trying edition search fallback...")
        edition_docs = _search_editions_by_author(selected_author.get("name", ""), limit=200)
        fallback_rows = []
        for doc in edition_docs:
            title = doc.get("title", "(untitled)")
            languages = doc.get("language") or []
            if isinstance(languages, str):
                languages = [languages]
            languages = [lang for lang in languages if lang and lang != "jpn"]
            if not languages:
                continue
            lang_name = _language_name(languages[0])
            fallback_rows.append(
                {
                    "Translated title(s)": title,
                    "Language": lang_name,
                    "Translated editions": "-",
                    "First year": doc.get("first_publish_year") or "-",
                    "Last year": "-",
                }
            )
        if fallback_rows:
            st.subheader("Results (edition search fallback)")
            st.dataframe(fallback_rows, use_container_width=True)
            st.success(f"Found {len(fallback_rows)} translated works via edition search fallback.")
        else:
            st.info("No works found for this author.")
        st.stop()

    st.subheader("Results")
    progress = st.progress(0, text="Scanning works...")
    status = st.status("Scanning works…", expanded=False)
    current = st.empty()
    results = []
    unlinked = []
    for idx, work in enumerate(works, start=1):
        work_key = work.get("key", "")
        title = work.get("title", "(untitled)")
        current.write(f"Checking: {title}")
        if not work_key:
            continue
        edition_limit = max_editions_per_work if fast_mode else None
        count, year_min, year_max, titles, langs = _get_translation_stats(
            work_key, use_lang_fallback, fallback_threshold, include_non_jpn_without_lang, edition_limit
        )
        if count > 0:
            detail = _get_work_detail(work_key)
            if not _detail_has_author(detail, author_key):
                unlinked.append(title)
            unique_titles = []
            for t in titles:
                if t not in unique_titles:
                    unique_titles.append(t)
            lang_names = [_language_name(code) for code in langs[:1]]
            results.append(
                {
                    "work_key": work_key,
                    "work_title": title,
                    "Translated title(s)": " / ".join(unique_titles) if unique_titles else "(unknown)",
                    "Language": lang_names[0] if lang_names else "(unknown)",
                    "Translated editions": count,
                    "First year": year_min or "-",
                    "Last year": year_max or "-",
                }
            )
        progress.progress(min(idx / len(works), 1.0), text=f"Scanned {idx}/{len(works)} works")
        status.update(label=f"Scanning works… {idx}/{len(works)}", state="running")
    status.update(label="Scanning complete", state="complete")
    current.empty()

    if results:
        if unlinked:
            st.warning(
                "Some translated works are not explicitly linked to this author in Open Library "
                "(author linkage may be incomplete)."
            )
            st.write(", ".join(sorted(set(unlinked))[:10]))
        if mode == "Basic":
            known_rows = [
                {
                    "Translated title(s)": r["Translated title(s)"],
                    "Language": r["Language"],
                    "Translated editions": r["Translated editions"],
                    "First year": r["First year"],
                    "Last year": r["Last year"],
                }
                for r in results
                if r["Language"] != "(unknown)"
            ]
            unknown_rows = [
                {
                    "Translated title(s)": r["Translated title(s)"],
                    "Translated editions": r["Translated editions"],
                    "First year": r["First year"],
                    "Last year": r["Last year"],
                }
                for r in results
                if r["Language"] == "(unknown)"
            ]
            if supplemental_search:
                edition_docs = _search_editions_by_author(selected_author.get("name", ""), limit=200)
                extra = []
                seen_titles = {r["Translated title(s)"] for r in known_rows + unknown_rows}
                for doc in edition_docs:
                    title = doc.get("title", "(untitled)")
                    if title in seen_titles:
                        continue
                    languages = doc.get("language") or []
                    if isinstance(languages, str):
                        languages = [languages]
                    languages = [lang for lang in languages if lang and lang != "jpn"]
                    if not languages:
                        continue
                    lang_name = _language_name(languages[0])
                    extra.append(
                        {
                            "Translated title(s)": title,
                            "Language": lang_name,
                            "Translated editions": "-",
                            "First year": doc.get("first_publish_year") or "-",
                            "Last year": "-",
                        }
                    )
                if extra:
                    known_rows.extend(extra)
                    st.info(f"Supplemented with {len(extra)} results from edition search.")
            if known_rows:
                st.dataframe(known_rows, use_container_width=True)
            if unknown_rows:
                with st.expander("Could not determine languages for the following instances", expanded=False):
                    st.dataframe(unknown_rows, use_container_width=True)
            st.success(f"Found {len(results)} works with translations.")
        else:
            st.success(f"Found {len(results)} works with translations.")
            summary_cache = st.session_state.setdefault("summary_cache", {})
            if generate_ai and not client:
                st.warning("OPENAI_API_KEY is not set or openai package not installed. AI summaries are disabled.")
            for row in results:
                work_key = row["work_key"]
                translated_title = row["Translated title(s)"]
                with st.expander(translated_title):
                    st.write(f"Original work: {row['work_title']}")
                    detail = _get_work_detail(work_key)
                    description = _extract_description(detail)
                    subjects = detail.get("subjects") or []
                    if isinstance(subjects, str):
                        subjects = [subjects]

                    summary_key = (work_key, summary_output)
                    summary = summary_cache.get(summary_key)
                    if not summary and generate_ai:
                        summary = _generate_summary_text(
                            row["work_title"],
                            description,
                            subjects if isinstance(subjects, list) else [],
                            summary_output or "English",
                            "English",
                        )
                        if summary:
                            summary_cache[summary_key] = summary

                    if summary:
                        st.write(summary)
                    elif description:
                        st.write(description)
                    else:
                        st.info("No annotation data found for this work.")
    else:
        st.info("No translations found for the scanned works.")
else:
    st.info("Enter an author name to start.")
