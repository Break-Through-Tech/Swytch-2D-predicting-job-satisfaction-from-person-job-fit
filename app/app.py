from __future__ import annotations

import html
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Swytch", layout="wide")

# Dark theme. Base colors come from .streamlit/config.toml. This CSS styles the hero, cards, dividers and fit tags.
# Palette: Jade #3A8A6D, Lapis #1A4BB1, Saffron #C8A027, Stone #6A655F, Vermillion #C13420, Cloud #F4F0E5.
# On a dark background, small text uses lighter tints of the palette so it stays readable.
st.markdown(
    """
    <style>
    [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
    h3 { font-family: Georgia, "Times New Roman", serif; }

    /* hero */
    .hero { text-align: center; padding: 2rem 0 .5rem; }
    .hero h1 { font-family: Georgia, "Times New Roman", serif; font-size: 3.2rem; line-height: 1.1;
               font-weight: 700; margin: 0 0 .9rem; color: #F4F0E5; }
    .hero h1 span { color: #3A8A6D; }
    .hero p { color: #B8B2A7; font-size: 1.1rem; max-width: 42rem; margin: 0 auto; }

    .steps { display: flex; gap: .8rem; justify-content: center; flex-wrap: wrap; margin: 1.4rem 0 .5rem; }
    .step { background: #151C19; border: 1px solid #26302B; border-radius: 10px; padding: .65rem 1.1rem;
            color: #F4F0E5; font-size: .95rem; }
    .step b { color: #7FC4A8; margin-right: .4rem; }

    /* section headings and dividers */
    .eyebrow { text-align: center; color: #7FC4A8; font-size: .8rem; font-weight: 700;
               letter-spacing: .18em; text-transform: uppercase; }
    .sec-title { text-align: center; font-family: Georgia, "Times New Roman", serif; font-size: 2rem;
                 font-weight: 700; color: #F4F0E5; margin: .2rem 0 .6rem; }
    .sec-rule { width: 64px; height: 3px; background: #C8A027; margin: 0 auto 1.4rem; border-radius: 2px; }
    hr.rule { border: 0; border-top: 1px solid #26302B; margin: 2.2rem 0; }

    /* numbered priority cards */
    .pillar-bar { height: 4px; border-radius: 4px; margin-bottom: 1rem; }
    .pillar-head { text-align: center; margin-bottom: .6rem; }
    .pillar-num { display: inline-flex; align-items: center; justify-content: center; width: 2.6rem; height: 2.6rem;
                  border-radius: 50%; font-family: Georgia, "Times New Roman", serif; font-weight: 700;
                  font-size: 1.05rem; border: 2px solid #C8A027; }
    .pillar-title { font-family: Georgia, "Times New Roman", serif; font-size: 1.4rem; font-weight: 700;
                    color: #F4F0E5; margin-top: .5rem; }

    /* matched role highlight */
    .match { border: 1px solid #3A8A6D; background: #12261F; border-radius: 12px; padding: 1rem 1.25rem;
             box-shadow: 0 0 0 3px rgba(58, 138, 109, .22); margin-bottom: .9rem; }
    .match .label { color: #7FC4A8; font-size: .75rem; font-weight: 700; letter-spacing: .16em;
                    text-transform: uppercase; }
    .match .name { font-family: Georgia, "Times New Roman", serif; font-size: 1.7rem; font-weight: 700;
                   color: #F4F0E5; line-height: 1.2; margin: .2rem 0; }
    .match .detail { color: #B8B2A7; font-size: .92rem; }

    /* fit tags */
    .tag { display: inline-block; padding: .2rem .65rem; border-radius: 6px; font-weight: 600; font-size: .9rem; }
    .tag-big { font-size: 1.35rem; padding: .35rem .9rem; }
    .tag-strong { background: #123A2D; color: #8FD3B8; }
    .tag-moderate { background: #14295E; color: #A9C0F5; }
    .tag-weaker { background: #3F3410; color: #EBD073; }

    .note { color: #B8B2A7; font-size: .92rem; }
    .summary { font-size: 1.05rem; margin-top: .6rem; color: #F4F0E5; }

    /* closing banner */
    .banner { background: #101A16; border: 1px solid #C8A027; border-radius: 16px; padding: 1.8rem 1.5rem;
              text-align: center; box-shadow: 0 10px 30px rgba(0, 0, 0, .35); margin-bottom: 1rem; }
    .banner h3 { font-size: 1.7rem; color: #F4F0E5; margin: 0 0 .5rem; }
    .banner .gold { color: #E3C25B; font-weight: 700; font-size: 1.05rem; margin: 0 0 .6rem; }
    .banner p { color: #B8B2A7; max-width: 40rem; margin: 0 auto; }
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
# Priorities are grouped into three numbered cards: (title, value keys, bar color, number text color).
PILLARS = [
    ("Pay and security", ["IMP_SAL", "IMP_BEN", "IMP_SEC"], "#3A8A6D", "#0D1210"),
    ("Growth and challenge", ["IMP_ADV", "IMP_CHAL", "IMP_RESP"], "#1A4BB1", "#F4F0E5"),
    ("Freedom and purpose", ["IMP_IND", "IMP_LOC", "IMP_SOC"], "#C8A027", "#0D1210"),
]
CSV_COLUMNS = ["title", "company", "location", "description", "url"]
CSV_TEMPLATE = ",".join(CSV_COLUMNS) + "\n"
TAG_CLASS = {"Strong fit": "tag-strong", "Moderate fit": "tag-moderate"}
TAG_ICON = {"Strong fit": "✓ ", "Moderate fit": "~ "}  # anything else is shown as "!"
CHART_COLORS = ["#3A8A6D", "#C8A027"]  # Jade (you), Saffron (this job): Lapis is too dim on a dark background
EXAMPLE_TITLES = ["Data analyst", "Registered nurse", "Software engineer", "Teacher"]


# Helpers
def current_values() -> dict[str, int]:
    return {key: st.session_state[f"value_{key}"] for key in PERSON}


def fit_tag(label: str, big: bool = False) -> str:
    css = TAG_CLASS.get(label, "tag-weaker") + (" tag-big" if big else "")
    icon = TAG_ICON.get(label, "! ")
    return f'<span class="tag {css}">{icon}{label}</span>'


def fit_text(label: str) -> str:
    """Plain-text version of the tag, for tables and expander titles."""
    return f"{TAG_ICON.get(label, '! ')}{label}"


def match_box(name: str, detail: str) -> str:
    """Highlighted box that shows which occupation a job was matched to."""
    return (
        '<div class="match"><div class="label">Matched role</div>'
        f'<div class="name">{html.escape(name)}</div>'
        f'<div class="detail">{html.escape(detail)}</div></div>'
    )


def section_heading(eyebrow: str, title: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div><div class="sec-title">{title}</div><div class="sec-rule"></div>',
        unsafe_allow_html=True,
    )


def divider() -> None:
    st.markdown('<hr class="rule">', unsafe_allow_html=True)


def mark_priorities_set() -> None:
    st.session_state["priorities_set"] = True


def reset_priorities() -> None:
    for key in PERSON:
        st.session_state[f"value_{key}"] = 3
    st.session_state["priorities_set"] = False


def use_example(name: str) -> None:
    st.session_state["job_title"] = name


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
    st.markdown("**You vs. this job**")
    chart = pd.DataFrame(breakdown).set_index("dimension")[["you", "job"]]
    chart.columns = ["You", "This occupation"]
    st.bar_chart(chart, color=CHART_COLORS, height=270)
    st.caption(
        "Scores are relative (0 is average) across five dimensions. "
        "The model also uses your answers to location and benefits."
    )
    for reason in why:
        st.markdown(f"- {reason}")


def show_model_explanation() -> None:
    with st.expander("How does this work?"):
        st.write(
            "First, Swytch compares a listing's title and description with occupation categories "
            "from survey data. You can review or change the suggested category. Then a logistic "
            "regression model combines your work-value priorities with that occupation's typical "
            "values to estimate relative job-satisfaction fit. The labels compare occupations in "
            "the model; they are not probabilities or a prediction about a specific employer."
        )


# Header
st.markdown(
    """
    <div class="hero">
      <h1>Find the job that <span>fits what you value</span></h1>
      <p>Rate what matters to you, then check a job, compare several, or explore careers that match.</p>
    </div>
    <div class="steps">
      <div class="step"><b>1</b>Rate your priorities</div>
      <div class="step"><b>2</b>Add a job</div>
      <div class="step"><b>3</b>See how it fits</div>
    </div>
    """,
    unsafe_allow_html=True,
)

divider()

# Priorities
section_heading("Your priorities", "What matters most to you?")
st.caption("Rate each from 1 (not important) to 4 (very important).")

if not st.session_state.get("priorities_set"):
    st.info(
        "You're using the default priorities (everything rated 3). "
        "Adjust the sliders below so the results reflect what you care about."
    )

grouped_keys = {key for _, keys, _, _ in PILLARS for key in keys}
leftover_keys = [key for key in PERSON if key not in grouped_keys]  # any value not placed in a card goes in the last one

pillar_cols = st.columns(3)
for number, (pillar_col, (pillar_title, pillar_keys, bar_color, number_color)) in enumerate(
    zip(pillar_cols, PILLARS), start=1
):
    shown_keys = [key for key in pillar_keys if key in PERSON]
    if number == len(PILLARS):
        shown_keys += leftover_keys
    with pillar_col.container(border=True):
        st.markdown(
            f'<div class="pillar-bar" style="background:{bar_color}"></div>'
            '<div class="pillar-head">'
            f'<span class="pillar-num" style="background:{bar_color};color:{number_color}">0{number}</span>'
            f'<div class="pillar-title">{pillar_title}</div></div>',
            unsafe_allow_html=True,
        )
        for value_key in shown_keys:
            st.slider(
                VALUE_LABELS[value_key],
                min_value=1,
                max_value=4,
                value=3,
                key=f"value_{value_key}",
                on_change=mark_priorities_set,
            )

st.button("Reset priorities", on_click=reset_priorities)

values = current_values()

divider()

check_tab, compare_tab, browse_tab = st.tabs(["Check a job", "Compare jobs", "Explore careers"])

# Check a job
with check_tab:
    section_heading("Check a job", "Does this job fit what you value?")
    st.write("Enter the job title. Adding the description makes the match more reliable.")

    st.caption("Try an example:")
    example_cols = st.columns(len(EXAMPLE_TITLES))
    for example_col, example in zip(example_cols, EXAMPLE_TITLES):
        example_col.button(example, key=f"example_{example}", on_click=use_example, args=(example,))

    with st.form("evaluate_listing"):
        title = st.text_input("Job title", placeholder="Software engineer", key="job_title")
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
        divider()
        context = ", ".join(part for part in (result["company"], result["location"]) if part)
        st.markdown(f"### {result['title']}")
        if context:
            st.caption(context)

        matches = result["matches"]
        similarity = {profile_id: score for profile_id, _, score in matches}
        all_titles = dict(matching.all_occupations())
        suggested = [profile_id for profile_id, _, _ in matches]
        options = suggested + [pid for pid in all_titles if pid not in suggested]

        # Layout order: result card (top), category picker (middle), details (bottom).
        top_area = st.container()
        with st.expander("Not the right category? Change it", expanded=not suggested):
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
        bottom_area = st.container()

        if selected_id is not None:
            breakdown = scoring.breakdown(values, selected_id)
            why = scoring.explain(breakdown)
            label = scoring.label(values, selected_id)

            with top_area:
                with st.container(border=True):
                    if selected_id in similarity:
                        detail = f"Text similarity {similarity[selected_id]:.2f}"
                    else:
                        detail = "Category chosen by you"
                    st.markdown(match_box(all_titles[selected_id], detail), unsafe_allow_html=True)
                    st.markdown(fit_tag(label, big=True), unsafe_allow_html=True)
                    if why:
                        st.markdown(f'<p class="summary">{html.escape(why[0])}</p>', unsafe_allow_html=True)
                    if selected_id in similarity and similarity[selected_id] < 0.2:
                        st.warning("This is a loose match. Try another category before relying on the result.")

            with bottom_area:
                with st.expander("See the full breakdown", expanded=True):
                    show_breakdown(breakdown, why)

# Comparison of jobs
with compare_tab:
    section_heading("Compare jobs", "Which one fits best?")
    st.write("Add a few jobs and rank them against your priorities.")

    mode = st.radio("How do you want to add jobs?", ["Type them in", "Upload a CSV"], horizontal=True)

    with st.form("compare_listings"):
        uploaded_csv = None
        typed_rows = None
        if mode == "Type them in":
            st.caption("Only the title is required. Click a cell to edit, and use the + at the bottom to add rows.")
            typed_rows = st.data_editor(
                pd.DataFrame({column: [""] * 3 for column in CSV_COLUMNS}),
                num_rows="dynamic",
                use_container_width=True,
                key="typed_listings",
            )
        else:
            st.caption(
                "The file needs a title column. Description, company, location, remote, employment type "
                "and URL are optional."
            )
            uploaded_csv = st.file_uploader("Job listings (CSV)", type=["csv"], key="job_listings_csv")
        compare = st.form_submit_button("Rank jobs", type="primary")

    if mode == "Upload a CSV":
        st.download_button(
            "Download a blank template", CSV_TEMPLATE, file_name="job_listings_template.csv", mime="text/csv"
        )

    if compare:
        csv_bytes = None
        if mode == "Type them in":
            filled = typed_rows.fillna("")
            filled = filled[filled["title"].astype(str).str.strip() != ""]
            if not filled.empty:
                csv_bytes = filled.to_csv(index=False).encode("utf-8")
            problem = "Enter at least one job title first."
        else:
            if uploaded_csv is not None:
                csv_bytes = uploaded_csv.getvalue()
            problem = "Choose a CSV file first."

        if csv_bytes is None:
            st.session_state.pop("listing_comparison", None)
            st.error(problem)
        else:
            st.session_state["listing_comparison"] = {"csv_bytes": csv_bytes, "values": None}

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
        divider()
        st.caption(
            f"Read {report['loaded']} of {report['rows']} rows. "
            f"{report['skipped_no_title']} had no title and {report['skipped_duplicate']} were duplicates."
        )
        unmatched = report.get("unmatched_titles", [])
        if unmatched:
            with st.expander(f"{len(unmatched)} job(s) could not be matched to an occupation"):
                st.write("Try rewording these titles, or check them one at a time on the first tab.")
                for name in unmatched:
                    st.markdown(f"- {name}")
        if not ranked:
            st.info("None of the jobs could be matched to an occupation. Try clearer job titles.")
        else:
            section_heading("Your ranking", f"{len(ranked)} job(s), best fit first")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Rank": rank,
                            "Job": listing["title"],
                            "Company": listing.get("company") or "",
                            "Fit": fit_text(listing["label"]),
                            "Matched role": listing["matched_occupation"],
                        }
                        for rank, listing in enumerate(ranked, start=1)
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.markdown("**Details for each job**")
            for rank, listing in enumerate(ranked, start=1):
                with st.expander(f"{rank}. {listing['title']} — {fit_text(listing['label'])}"):
                    details = ", ".join(part for part in (listing.get("company"), listing.get("location")) if part)
                    if details:
                        st.caption(details)
                    st.markdown(
                        match_box(
                            listing["matched_occupation"],
                            f"Text similarity {listing['match_confidence']:.2f}",
                        ),
                        unsafe_allow_html=True,
                    )
                    if listing["low_confidence"]:
                        st.warning("Loose match. Check this title on the first tab.")
                    show_breakdown(listing["breakdown"], listing["why"])
                    url = listing.get("url") or ""
                    if url.startswith(("https://", "http://")):
                        st.link_button("Open listing", url)

# Exploration of careers
with browse_tab:
    section_heading("Explore careers", "Careers that score well for you")
    st.write("Occupation categories that match your priorities. They update when you move the sliders.")
    st.caption("These are categories from the model, not live job openings.")

    recommendations = scoring.recommend(values, k=10)
    for row_start in range(0, len(recommendations), 2):
        grid_cols = st.columns(2)
        for grid_col, offset in zip(grid_cols, range(2)):
            index = row_start + offset
            if index >= len(recommendations):
                break
            recommendation = recommendations[index]
            with grid_col.container(border=True):
                st.markdown(f"**{index + 1}. {recommendation['occupation']}**")
                st.markdown(fit_tag(recommendation["label"]), unsafe_allow_html=True)
                with st.expander("Why this ranking"):
                    show_breakdown(recommendation["breakdown"], recommendation["why"])

# Footer
divider()
st.markdown(
    """
    <div class="banner">
      <h3>Fit is a guide, not a verdict.</h3>
      <p class="gold">Use it to narrow down, then look closely at the real job.</p>
      <p>Fit labels compare model scores across occupations. They are not probabilities, and they describe a
      typical occupation, not a specific employer.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
show_model_explanation()
