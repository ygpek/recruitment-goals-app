from __future__ import annotations

import streamlit as st

from pca_backend import (
    build_cluster_figure,
    build_radar_figure,
    get_available_players,
    get_available_squads,
    get_role_options,
    get_stat_group_options,
    load_player_data,
    run_analysis,
)


st.set_page_config(
    page_title="Football PCA recruitment analyzer",
    page_icon="⚽",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(34, 197, 94, 0.20), transparent 32%),
                radial-gradient(circle at top right, rgba(96, 165, 250, 0.18), transparent 28%),
                linear-gradient(180deg, #08111f 0%, #0f172a 55%, #020617 100%);
            color: #e5e7eb;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] {
            background: rgba(2, 6, 23, 0.88);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        h1, h2, h3 {
            letter-spacing: -0.03em;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> object:
    return load_player_data()


data = load_data()

st.title("Football PCA recruitment analyzer")
st.caption("Choose a reference player, run PCA on a focused stat profile, and compare the most similar replacement candidates.")

with st.sidebar:
    st.header("Filters")
    role = st.selectbox("Position group", get_role_options())
    squads = get_available_squads(data, role)
    squad = st.selectbox("Reference team", squads)
    players = get_available_players(data, role, squad)
    player = st.selectbox("Reference player", players)
    feature_group = st.selectbox("Stat profile", get_stat_group_options(role))
    max_age = st.slider("Maximum age", min_value=17, max_value=int(data["Age"].max()), value=30)
    min_matches = st.slider("Minimum matches played", min_value=0, max_value=int(data["MP"].max()), value=15)
    n_replacements = st.slider("Number of possible replacements", min_value=1, max_value=10, value=5)
    n_clusters = st.slider("Number of clusters", min_value=2, max_value=7, value=3)
    show_contribs = st.checkbox("Show PCA variable contributions", value=False)
    show_corrs = st.checkbox("Show original variable correlations to PCA dimensions", value=False)
    show_variance = st.checkbox("Show PCA variance explained", value=False)

try:
    analysis = run_analysis(
        frame=data,
        role=role,
        squad=squad,
        player=player,
        feature_group=feature_group,
        max_age=max_age,
        min_matches=min_matches,
        n_replacements=n_replacements,
        n_clusters=n_clusters,
    )
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.success(analysis.summary)

metric_left, metric_middle, metric_right, metric_fourth = st.columns(4)
metric_left.metric("Players in pool", f"{len(analysis.filtered_df)}")
metric_middle.metric("PCA dimensions", f"{analysis.n_components}")
metric_right.metric("Top variables used", f"{len(analysis.top_variables)}")
metric_fourth.metric("Replacement candidates", f"{len(analysis.replacements)}")

tab_data, tab_pca, tab_cluster = st.tabs([
    "Data table",
    "Best replacement",
    "PCA and cluster results",
])

with tab_data:
    st.subheader("Reference player")
    reference_frame = analysis.combined_df.loc[analysis.combined_df["Player"] == analysis.reference_player]
    st.dataframe(reference_frame, use_container_width=True, hide_index=True)

    st.subheader("Replacement candidates")
    st.dataframe(analysis.replacements, use_container_width=True, hide_index=True)

with tab_pca:
    if analysis.replacements.empty:
        st.info("No replacement candidates are available with the current filters.")
    else:
        comparison_player = st.selectbox(
            "Choose a player for comparison",
            analysis.replacements["Player"].tolist(),
            index=0,
        )
        st.plotly_chart(build_radar_figure(analysis, comparison_player), use_container_width=True)

        coord_columns = [column for column in analysis.combined_df.columns if column.startswith("Dim.")]
        selected_coords = analysis.combined_df.loc[
            analysis.combined_df["Player"].isin([analysis.reference_player, comparison_player]),
            ["Player", *coord_columns, "cluster"],
        ]
        st.dataframe(selected_coords, use_container_width=True, hide_index=True)

with tab_cluster:
    st.plotly_chart(build_cluster_figure(analysis), use_container_width=True)

    st.subheader("PCA results")
    if show_variance:
        st.dataframe(analysis.variance_table, use_container_width=True, hide_index=True)
    if show_contribs:
        st.dataframe(analysis.contribution_table, use_container_width=True, hide_index=False)
    if show_corrs:
        st.dataframe(analysis.correlation_table, use_container_width=True, hide_index=False)

