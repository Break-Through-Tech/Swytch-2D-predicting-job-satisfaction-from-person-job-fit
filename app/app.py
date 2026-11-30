from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Swytch",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #f7f5f0;
        --card: #ffffff;
        --wash: #eeeae1;
        --border: #d8d2c7;
        --text: #1b222c;
        --subtext: #475261;
        --accent: #1d4ed8;
        --accent-hover: #1e40af;
        --accent-soft: #e8effd;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--text);
        color-scheme: light;
    }

    .stApp,
    .stAppViewContainer,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(247, 245, 240, 0.94) !important;
        border-bottom: 1px solid var(--border);
    }

    /* Sidebar */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: var(--wash) !important;
        border-right: 1px solid var(--border) !important;
        color: var(--text) !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] span,
    [data-testid="stSidebar"] [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stTickBarMax"],
    [data-testid="stSidebar"] [data-testid="stThumbValue"] {
        color: var(--text) !important;
    }

    /* Headings & brand */
    .brand {
        color: var(--accent) !important;
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        margin: 0 0 0.4rem;
        text-transform: uppercase;
    }
    .hero-title {
        color: var(--text) !important;
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: clamp(2.15rem, 4.4vw, 3.35rem);
        font-weight: 700;
        letter-spacing: -0.03em;
        line-height: 1.1;
        margin: 0.2rem 0 0.75rem;
        max-width: 760px;
    }
    .hero-copy {
        color: var(--subtext) !important;
        font-size: 1.02rem;
        line-height: 1.62;
        margin: 0 0 1.4rem;
        max-width: 680px;
    }
    .section-tag {
        color: var(--accent) !important;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    /* Cards, forms, containers, metrics */
    div[data-testid="stForm"],
    div[data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMetric"],
    [data-testid="stExpander"] {
        background-color: var(--card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        color: var(--text) !important;
    }
    [data-testid="stMetric"] {
        padding: 0.95rem 1.05rem;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: var(--subtext) !important;
        font-size: 0.78rem !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: var(--text) !important;
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 1rem !important;
        font-weight: 600;
        line-height: 1.3 !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    [data-testid="stAlert"],
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div {
        font-size: 0.85rem !important;
        line-height: 1.35 !important;
        padding-top: 0.45rem !important;
        padding-bottom: 0.45rem !important;
    }

    /* Tabs */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border);
        gap: 0.5rem;
    }
    [data-testid="stTabs"] button {
        font-weight: 600;
        color: var(--subtext) !important;
        background-color: transparent !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom-color: var(--accent) !important;
    }

    /* Inputs, textareas, selects, file uploader, popovers */
    input,
    textarea,
    [data-baseweb="input"],
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"],
    [data-baseweb="textarea"] > div,
    [data-baseweb="select"],
    [data-baseweb="select"] > div,
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderDropzone"] > div {
        background-color: var(--card) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }
    input::placeholder,
    textarea::placeholder {
        color: var(--subtext) !important;
        opacity: 0.85;
    }
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    ul[data-baseweb="menu"],
    ul[data-baseweb="menu"] > div {
        background-color: var(--card) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }
    ul[data-baseweb="menu"] li,
    ul[data-baseweb="menu"] li * {
        background-color: var(--card) !important;
        color: var(--text) !important;
    }
    ul[data-baseweb="menu"] li:hover,
    ul[data-baseweb="menu"] li:hover * {
        background-color: var(--accent-soft) !important;
        color: var(--text) !important;
    }

    /* Buttons */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        background-color: var(--accent) !important;
        border: 1px solid var(--accent) !important;
        border-radius: 8px;
        min-height: 2.75rem;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }
    div.stButton > button[kind="primary"],
    div.stButton > button[kind="primary"] *,
    div.stFormSubmitButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] * {
        color: #ffffff !important;
    }

    div.stButton > button:not([kind="primary"]),
    [data-testid="stLinkButton"] a {
        background-color: var(--card) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
    }
    div.stButton > button:not([kind="primary"]):hover,
    [data-testid="stLinkButton"] a:hover {
        background-color: var(--wash) !important;
        color: var(--text) !important;
    }

    /* General text & captions */
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp li,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stWidgetLabel"] span,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * {
        color: var(--text) !important;
    }
    .stApp .hero-copy,
    .stApp .fine-print,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * {
        color: var(--subtext) !important;
    }
    .stApp .brand,
    .stApp .section-tag {
        color: var(--accent) !important;
    }
    .stApp button[kind="primary"],
    .stApp button[kind="primary"] * {
        color: #ffffff !important;
    }

    .fine-print {
        font-size: 0.82rem;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
OCCUPATIONS_CSV = ARTIFACTS / "occupations.csv"

from jobsat_tool import matching, scoring
from jobsat_tool.features import PERSON
from jobsat_tool.listings import ListingsCsvError

VALUE_LABELS = {
    "IMP_ADV": "Advancement",
    "IMP_BEN": "Benefits",
    "IMP_CHAL": "Intellectual challenge",
    "IMP_IND": "Independence",
    "IMP_LOC": "Location",
    "IMP_RESP": "Responsibility",
    "IMP_SAL": "Pay",
    "IMP_SEC": "Job security",
    "IMP_SOC": "Social impact",
}


@st.cache_data(show_spinner=False)
def load_all_occupations() -> list[tuple[str, str]]:
    """Return (profile_id, occupation_title) pairs from occupations.csv if available."""
    if not OCCUPATIONS_CSV.exists():
        return []
    df = pd.read_csv(OCCUPATIONS_CSV)
    id_col = next((c for c in ("profile_id", "id", "onet_soc_code", "code") if c in df.columns), None)
    title_col = next((c for c in ("occupation", "title", "name", "label") if c in df.columns), None)
    if title_col is None:
        return []
    if id_col is None:
        df = df.copy()
        df["_id"] = df.index.astype(str)
        id_col = "_id"
    cleaned = df[[id_col, title_col]].dropna(subset=[title_col]).drop_duplicates(subset=[title_col])
    return [(str(row[id_col]), str(row[title_col])) for _, row in cleaned.iterrows()]


def get_candidate_matches(query: str, k: int = 20) -> list[tuple[str, str, float]]:
    try:
        return matching.top_matches(query, k=k)
    except TypeError:
        return matching.top_matches(query)


def current_values() -> dict[str, int]:
    return {key: st.session_state[f"value_{key}"] for key in PERSON}


def compare_uploaded_csv(csv_bytes: bytes, values: dict[str, int]) -> tuple[dict, list[dict]]:
    from jobsat_tool.listings import ListingStore, load_csv, match_unmatched, rank_for_user

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as upload_file:
        upload_file.write(csv_bytes)
        csv_path = Path(upload_file.name)

    try:
        listings, report = load_csv(csv_path)
    finally:
        csv_path.unlink()

    store = ListingStore(":memory:")
    try:
        store.save(listings)
        report["newly_matched"] = match_unmatched(store)
        ranked = rank_for_user(store, values, k=max(1, len(listings)))
        return report, ranked
    finally:
        store.conn.close()


def show_fit_label(label: str) -> None:
    if label == "Strong fit":
        st.success(label)
    elif label == "Moderate fit":
        st.info(label)
    else:
        st.warning(label)


def show_breakdown(breakdown: list[dict], why: list[str]) -> None:
    st.markdown("#### Priority vs. occupation profile")
    chart = pd.DataFrame(breakdown).set_index("dimension")[["you", "job"]]
    chart.columns = ["Your rating", "Occupation profile"]
    st.bar_chart(chart, height=270)
    for reason in why:
        st.markdown(f"- {reason}")


st.sidebar.markdown('<p class="brand">Swytch · Work values</p>', unsafe_allow_html=True)
st.sidebar.markdown("## Your priorities")
for value_key in PERSON:
    st.sidebar.slider(
        VALUE_LABELS[value_key],
        min_value=1,
        max_value=4,
        value=3,
        key=f"value_{value_key}",
        help="1 = low priority · 4 = high priority",
    )
st.sidebar.markdown("---")

values = current_values()
all_occupations = load_all_occupations()

st.markdown('<p class="brand">Swytch</p>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Check how roles match<br>what you care about.</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-copy">Set what matters to you in the sidebar, then test a job posting, '
    'rank a CSV of listings, or browse occupations.</p>',
    unsafe_allow_html=True,
)

evaluate_tab, compare_tab, explore_tab = st.tabs(
    ["Single listing", "CSV batch", "Browse occupations"]
)

with evaluate_tab:
    st.markdown('<p class="section-tag">Single listing</p>', unsafe_allow_html=True)
    st.subheader("Evaluate a job posting")
    st.write("Enter a job title and paste the description if you have it.")

    with st.form("evaluate_listing"):
        title = st.text_input("Job title", placeholder="e.g. Software Engineer")
        company, location = st.columns(2)
        with company:
            company_name = st.text_input("Company (optional)", placeholder="Company name")
        with location:
            job_location = st.text_input("Location (optional)", placeholder="City, state, or remote")
        description = st.text_area(
            "Job description (optional)",
            placeholder="Paste key responsibilities, compensation/benefits notes, or work setup...",
            height=175,
        )
        evaluate = st.form_submit_button("Check fit", type="primary", use_container_width=True)

    if evaluate:
        if not title.strip():
            st.error("Enter a job title first.")
        else:
            query = f"{title.strip()} {description.strip()}".strip()
            candidates = get_candidate_matches(query, k=20)
            if not candidates and not all_occupations:
                st.error("No occupation profiles could be loaded.")
            else:
                st.session_state["evaluated_listing"] = {
                    "title": title.strip(),
                    "company": company_name.strip(),
                    "location": job_location.strip(),
                    "candidates": candidates,
                }

    result = st.session_state.get("evaluated_listing")
    if result:
        st.markdown("---")
        listing_context = " · ".join(
            part for part in (result["company"], result["location"]) if part
        )
        st.markdown(f"### {result['title']}")
        if listing_context:
            st.caption(listing_context)

        candidates = result["candidates"]
        candidate_map = {profile_id: (occupation, score) for profile_id, occupation, score in candidates}
        all_map = {pid: occ for pid, occ in all_occupations}

        use_full_catalog = st.checkbox(
            "Search all occupations instead of top text matches",
            value=False,
            key="use_full_catalog_eval",
        )

        if use_full_catalog and all_occupations:
            filter_text = st.text_input(
                "Filter occupations",
                placeholder="Type a keyword like software, data, nurse, analyst...",
                key="occupation_filter_text",
            ).strip().lower()
            filtered = [
                (pid, occ)
                for pid, occ in all_occupations
                if not filter_text or filter_text in occ.lower() or filter_text in pid.lower()
            ]
            if not filtered:
                st.info("No occupations match that filter. Showing all occupations.")
                filtered = all_occupations
            options = [pid for pid, _ in filtered]
            option_labels = {pid: occ for pid, occ in filtered}
            selected_id = st.selectbox(
                "Occupation profile",
                options=options,
                format_func=lambda pid: option_labels[pid],
                key="evaluation_occupation_full",
            )
            match_score = candidate_map[selected_id][1] if selected_id in candidate_map else None
        else:
            options = list(candidate_map.keys())
            selected_id = st.selectbox(
                "Closest occupation matches",
                options=options,
                format_func=lambda pid: f"{candidate_map[pid][0]} ({candidate_map[pid][1]:.2f})",
                key="evaluation_occupation_top",
            )
            match_score = candidate_map[selected_id][1]

        selected_name = (
            all_map.get(selected_id)
            or (candidate_map[selected_id][0] if selected_id in candidate_map else str(selected_id))
        )
        fit_label = scoring.label(values, selected_id)

        metric_columns = st.columns(3)
        metric_columns[0].metric("Fit rating", fit_label)
        metric_columns[1].metric("Occupation", selected_name)
        if match_score is not None:
            metric_columns[2].metric(
                "Text match",
                f"{match_score:.2f}",
                help="Lexical/embedding similarity to an occupation profile, not a fit probability.",
            )
        else:
            metric_columns[2].metric("Text match", "Manual pick")

        if match_score is not None and match_score < 0.2:
            st.warning(
                "Low text similarity for this title. Switch to another match or check the full occupation list."
            )

        breakdown = scoring.breakdown(values, selected_id)
        show_breakdown(breakdown, scoring.explain(breakdown))

with compare_tab:
    st.markdown('<p class="section-tag">CSV batch</p>', unsafe_allow_html=True)
    st.subheader("Rank a CSV of job listings")
    st.write("Upload a CSV with a job title column to sort listings against your priorities.")
    st.caption(
        "Required: title column. Optional: description, company, location, remote, employment_type, url."
    )
    with st.form("compare_listings"):
        uploaded_csv = st.file_uploader("Upload CSV", type=["csv"], key="job_listings_csv")
        compare = st.form_submit_button("Rank listings", type="primary", use_container_width=True)

    if compare:
        if uploaded_csv is None:
            st.session_state.pop("listing_comparison", None)
            st.error("Select a CSV file first.")
        else:
            st.session_state["listing_comparison"] = {
                "csv_bytes": uploaded_csv.getvalue(),
                "values": None,
            }

    comparison = st.session_state.get("listing_comparison")
    if comparison and comparison["values"] != values:
        try:
            report, ranked_listings = compare_uploaded_csv(comparison["csv_bytes"], values)
            comparison.update({"report": report, "ranked": ranked_listings, "values": values.copy()})
        except (ListingsCsvError, UnicodeDecodeError, OSError) as exc:
            st.session_state.pop("listing_comparison", None)
            st.error(f"Could not parse CSV: {exc}")
            comparison = None

    if comparison:
        report = comparison["report"]
        ranked = comparison["ranked"]
        st.markdown("---")
        st.caption(
            f"Loaded {report['loaded']}/{report['rows']} rows · "
            f"{report['skipped_no_title']} missing title · "
            f"{report['skipped_duplicate']} duplicate"
        )
        if not ranked:
            st.info("No matched listings found in this file.")
        else:
            st.markdown(f"### Ranked listings ({len(ranked)})")
            for rank, listing in enumerate(ranked, start=1):
                with st.container(border=True):
                    heading, fit = st.columns([4, 1])
                    with heading:
                        st.markdown(f"#### {rank:02d} · {listing['title']}")
                        details = " · ".join(
                            part for part in (listing.get("company"), listing.get("location")) if part
                        )
                        if details:
                            st.caption(details)
                    with fit:
                        show_fit_label(listing["label"])
                    st.caption(
                        f"Occupation: {listing['matched_occupation']} · "
                        f"Text match: {listing['match_confidence']:.2f}"
                    )
                    if listing["low_confidence"]:
                        st.warning("Weak title match to occupation profiles.")
                    with st.expander("Breakdown"):
                        show_breakdown(listing["breakdown"], listing["why"])
                    url = listing.get("url") or ""
                    if url.startswith(("https://", "http://")):
                        st.link_button("Open listing", url)

with explore_tab:
    st.markdown('<p class="section-tag">Browse occupations</p>', unsafe_allow_html=True)
    st.subheader("Top occupations for your settings")
    st.write("See occupations that score highest given your current sidebar sliders.")
    st.caption("Based on occupation profiles rather than live job postings.")

    if st.button("Load top occupations", type="primary"):
        st.session_state["occupation_recommendations"] = {
            "values": None,
            "results": None,
        }

    recommendations = st.session_state.get("occupation_recommendations")
    if recommendations and recommendations["values"] != values:
        recommendations.update(
            {"values": values.copy(), "results": scoring.recommend(values, k=10)}
        )

    if recommendations and recommendations["results"]:
        for rank, recommendation in enumerate(recommendations["results"], start=1):
            with st.container(border=True):
                heading, fit = st.columns([4, 1])
                with heading:
                    st.markdown(f"#### {rank:02d} · {recommendation['occupation']}")
                with fit:
                    show_fit_label(recommendation["label"])
                with st.expander("Breakdown"):
                    show_breakdown(recommendation["breakdown"], recommendation["why"])

st.markdown("---")
