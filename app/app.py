from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Swytch", layout="wide", initial_sidebar_state="expanded")

# Colors come from .streamlit/config.toml. This CSS only styles the fit tags and a few small details.
# Every text/background pair below has a contrast ratio of at least 7:1.
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] { border-right: 1px solid #CDD3CC; }
    .tag { display: inline-block; padding: .2rem .65rem; border-radius: 4px; font-weight: 600; font-size: .9rem; }
    .tag-strong { background: #DCEFE6; color: #0B4F3F; }
    .tag-moderate { background: #DCEAF5; color: #1D4A6B; }
    .tag-weaker { background: #FBEBD3; color: #7A3E00; }
    .note { color: #4A5560; font-size: .92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    from jobsat_tool import matching, scoring
    from jobsat_tool.features import PERSON
    from jobsat_tool.listings import ListingsCsvError, ListingStore, load_csv, match_unmatched, rank_for_user
except FileNotFoundError as exc:
    st.error(f"The model files are missing. Run `python train.py` first. ({exc})")
    st.stop()

VALUE_LABELS = {
    "IMP_ADV": "Opportunities for advancement",
    "IMP_BEN": "Benefits",
    "IMP_CHAL": "Intellectual challenge",
    "IMP_IND": "Independence",
    "IMP_LOC": "Location",
    "IMP_RESP": "Level of responsibility",
    "IMP_SAL": "Salary",
    "IMP_SEC": "Job security",
    "IMP_SOC": "Contribution to society",
}
CSV_TEMPLATE = "title,company,location,description,url\n"
TAG_CLASS = {"Strong fit": "tag-strong", "Moderate fit": "tag-moderate"}


def current_values() -> dict[str, int]:
    return {key: st.session_state[f"value_{key}"] for key in PERSON}


def fit_tag(label: str) -> str:
    return f'<span class="tag {TAG_CLASS.get(label, "tag-weaker")}">{label}</span>'


def compare_uploaded_csv(csv_bytes: bytes, values: dict[str, int]) -> tuple[dict, list[dict]]:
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
        report["unmatched_titles"] = [row["title"] for row in store.unmatched()]
        ranked = rank_for_user(store, values, k=max(1, len(listings)))
        return report, ranked
    finally:
        store.conn.close()


def show_breakdown(breakdown: list[dict], why: list[str]) -> None:
    st.markdown("**How your priorities compare with this occupation**")
    chart = pd.DataFrame(breakdown).set_index("dimension")[["you", "job"]]
    chart.columns = ["Your priorities", "Typical for this occupation"]
    st.bar_chart(chart, color=["#0F6B57", "#B45F06"], height=270)
    st.caption(
        "Scores are relative (0 is average) across five dimensions. "
        "The model also uses your answers to location and benefits."
    )
    for reason in why:
        st.markdown(f"- {reason}")


def show_model_explanation() -> None:
    with st.container(border=True):
        st.markdown("**How this evaluation works**")
        st.write(
            "First, Swytch compares a listing's title and description with occupation categories "
            "from survey data. You can review or change the suggested category. Then a logistic "
            "regression model combines your work-value priorities with that occupation's typical "
            "values to estimate relative job-satisfaction fit. The labels compare occupations in "
            "the model; they are not probabilities or a prediction about a specific employer."
        )


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Your priorities")
st.sidebar.caption("Rate each from 1 (not important) to 4 (very important).")
for value_key in PERSON:
    st.sidebar.slider(VALUE_LABELS[value_key], min_value=1, max_value=4, value=3, key=f"value_{value_key}")

values = current_values()

# ---------------------------------------------------------------- header
st.title("Check how a job fits what you value")
st.write(
    "Set your priorities in the sidebar. Then check one listing, compare a spreadsheet of listings, "
    "or browse occupations that suit you."
)

check_tab, compare_tab, browse_tab = st.tabs(["Check a listing", "Compare listings", "Browse occupations"])

# ---------------------------------------------------------------- check a listing
with check_tab:
    st.subheader("Check a listing")
    st.write("Enter the job title. Adding the description makes the occupation match more reliable.")

    with st.form("evaluate_listing"):
        title = st.text_input("Job title", placeholder="Software engineer")
        company_col, location_col = st.columns(2)
        company_name = company_col.text_input("Company (optional)")
        job_location = location_col.text_input("Location (optional)")
        description = st.text_area("Job description (optional)", height=160)
        evaluate = st.form_submit_button("Check fit", type="primary")

    if evaluate:
        if not title.strip():
            st.error("Enter a job title first.")
        else:
            st.session_state.pop("evaluation_occupation", None)      # new listing: forget the last choice
            st.session_state["evaluated_listing"] = {
                "title": title.strip(),
                "company": company_name.strip(),
                "location": job_location.strip(),
                "matches": matching.match_listing(title, description, k=5),
            }

    result = st.session_state.get("evaluated_listing")
    if result:
        st.markdown("---")
        context = ", ".join(part for part in (result["company"], result["location"]) if part)
        st.markdown(f"### {result['title']}")
        if context:
            st.caption(context)

        matches = result["matches"]
        similarity = {profile_id: score for profile_id, _, score in matches}
        all_titles = dict(matching.all_occupations())
        suggested = [profile_id for profile_id, _, _ in matches]
        options = suggested + [pid for pid in all_titles if pid not in suggested]

        if suggested:
            st.markdown(
                '<p class="note">The closest categories are listed first. You can type in the box to '
                "search all 123.</p>",
                unsafe_allow_html=True,
            )
        else:
            st.info("No category matched this title automatically. Search the full list and pick the closest one.")

        selected_id = st.selectbox(
            "Occupation category",
            options=options,
            index=0 if suggested else None,
            format_func=lambda pid: all_titles[pid] + (" (suggested)" if pid in similarity else ""),
            placeholder="Search occupation categories",
            key="evaluation_occupation",
        )
        st.caption(
            "Categories come from a national survey of college graduates, so they are broader than most "
            "job titles. For example, software roles fall under computer-related categories."
        )

        if selected_id is not None:
            label_col, detail_col = st.columns([1, 3])
            label_col.markdown(fit_tag(scoring.label(values, selected_id)), unsafe_allow_html=True)
            if selected_id in similarity:
                detail_col.markdown(f"Matched to **{all_titles[selected_id]}** (text similarity {similarity[selected_id]:.2f}).")
                if similarity[selected_id] < 0.2:
                    st.warning("This is a loose match. Try another category before relying on the result.")
            else:
                detail_col.markdown(f"Category chosen by you: **{all_titles[selected_id]}**.")
            breakdown = scoring.breakdown(values, selected_id)
            show_breakdown(breakdown, scoring.explain(breakdown))
            show_model_explanation()

# ---------------------------------------------------------------- compare listings
with compare_tab:
    st.subheader("Compare listings")
    st.write("Upload a CSV of job listings to rank them against your priorities.")
    st.caption(
        "The file needs a title column. Description, company, location, remote, employment type and URL "
        "are optional."
    )
    st.download_button("Download a blank template", CSV_TEMPLATE, file_name="job_listings_template.csv", mime="text/csv")

    with st.form("compare_listings"):
        uploaded_csv = st.file_uploader("Job listings (CSV)", type=["csv"], key="job_listings_csv")
        compare = st.form_submit_button("Rank listings", type="primary")

    if compare:
        if uploaded_csv is None:
            st.session_state.pop("listing_comparison", None)
            st.error("Choose a CSV file first.")
        else:
            st.session_state["listing_comparison"] = {"csv_bytes": uploaded_csv.getvalue(), "values": None}

    comparison = st.session_state.get("listing_comparison")
    if comparison and comparison["values"] != values:
        try:
            report, ranked_listings = compare_uploaded_csv(comparison["csv_bytes"], values)
            comparison.update({"report": report, "ranked": ranked_listings, "values": values.copy()})
        except (ListingsCsvError, UnicodeDecodeError, OSError) as exc:
            st.session_state.pop("listing_comparison", None)
            st.error(f"Could not read this file: {exc}")
            comparison = None

    if comparison:
        report, ranked = comparison["report"], comparison["ranked"]
        st.markdown("---")
        st.caption(
            f"Read {report['loaded']} of {report['rows']} rows. "
            f"{report['skipped_no_title']} had no title and {report['skipped_duplicate']} were duplicates."
        )
        unmatched = report.get("unmatched_titles", [])
        if unmatched:
            with st.expander(f"{len(unmatched)} listing(s) could not be matched to an occupation"):
                st.write("Try rewording these titles, or check them one at a time on the first tab.")
                for name in unmatched:
                    st.markdown(f"- {name}")
        if not ranked:
            st.info("None of the listings could be matched to an occupation. Try clearer job titles.")
        else:
            st.markdown(f"### Ranked listings ({len(ranked)})")
            for rank, listing in enumerate(ranked, start=1):
                with st.container(border=True):
                    heading, fit = st.columns([4, 1])
                    heading.markdown(f"**{rank}. {listing['title']}**")
                    details = ", ".join(part for part in (listing.get("company"), listing.get("location")) if part)
                    if details:
                        heading.caption(details)
                    fit.markdown(fit_tag(listing["label"]), unsafe_allow_html=True)
                    st.caption(
                        f"Matched to {listing['matched_occupation']} (text similarity {listing['match_confidence']:.2f})"
                    )
                    if listing["low_confidence"]:
                        st.warning("Loose match. Check this title on the first tab.")
                    with st.expander("Why this ranking"):
                        show_breakdown(listing["breakdown"], listing["why"])
                    url = listing.get("url") or ""
                    if url.startswith(("https://", "http://")):
                        st.link_button("Open listing", url)
            show_model_explanation()

# ---------------------------------------------------------------- browse occupations
with browse_tab:
    st.subheader("Browse occupations")
    st.write("Occupation categories that score well for your priorities.")
    st.caption("These are categories from the model, not live job openings.")
    if st.button("Show recommendations", type="primary"):
        st.session_state["occupation_recommendations"] = {"values": None, "results": None}

    recommendations = st.session_state.get("occupation_recommendations")
    if recommendations and recommendations["values"] != values:
        recommendations.update({"values": values.copy(), "results": scoring.recommend(values, k=10)})

    if recommendations and recommendations["results"]:
        for rank, recommendation in enumerate(recommendations["results"], start=1):
            with st.container(border=True):
                heading, fit = st.columns([4, 1])
                heading.markdown(f"**{rank}. {recommendation['occupation']}**")
                fit.markdown(fit_tag(recommendation["label"]), unsafe_allow_html=True)
                with st.expander("Why this ranking"):
                    show_breakdown(recommendation["breakdown"], recommendation["why"])

st.markdown("---")
st.caption(
    "Fit labels compare model scores across occupations. They are not probabilities, and they describe a "
    "typical occupation, not a specific employer."
)