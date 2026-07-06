from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sample data" / "cleaned_full_data.csv"

IDENTITY_COLUMNS = ["Player", "Position", "Squad", "Nation", "Age", "MP", "Min"]

ROLE_GROUPS = {
    "All outfield": ["Overall", "Attacking", "Passing", "Possession", "Defensive"],
    "Defenders": ["Overall", "Defensive", "Passing", "Possession"],
    "Midfielders": ["Overall", "Passing", "Possession", "Attacking", "Defensive"],
    "Forwards": ["Overall", "Attacking", "Passing", "Possession"],
}

ROLE_FILTERS = {
    "All outfield": lambda frame: pd.Series(True, index=frame.index),
    "Defenders": lambda frame: frame["Position"].astype(str).str.contains("DF", na=False),
    "Midfielders": lambda frame: frame["Position"].astype(str).str.contains("MF", na=False),
    "Forwards": lambda frame: frame["Position"].astype(str).str.contains("FW", na=False),
}

FEATURE_GROUPS: dict[str, list[str]] = {
    "Defensive": [
        "PlayersTackled",
        "TacklesWon",
        "DribblersTackled%",
        "Blocks",
        "ShotsBlocked",
        "PassesBlocked",
        "Interceptions",
        "Clearances",
    ],
    "Passing": [
        "TotalPassCmp%",
        "TotDist",
        "PrgDist",
        "ShortPassCmp%",
        "MediumPAssCmp%",
        "LongPassCmp%",
        "Assists",
        "xAG",
        "xA",
        "KeyPasses",
        "PassesFinalThird",
        "PassesPenaltyArea",
        "CrossesPenaltyArea",
        "ProgressivePasses",
    ],
    "Possession": [
        "Touches",
        "TouchesDef3rd",
        "TouchesMid3rd",
        "TouchesAtt3rd",
        "LiveTouches",
        "TakeOnSuccess%",
        "Carries",
        "ProgressiveCarries",
        "CarriesFinalThird",
        "CarriesPenaltyArea",
        "ProgressivePassesReceived",
    ],
    "Attacking": [
        "Goals",
        "Shots",
        "ShotsonTarget",
        "ShotsonTarget%",
        "Goals/Shot",
        "Goals/ShotonTarget",
        "AverageShotDistance",
        "npxG",
        "npxG/Sh",
        "np:G-xG",
    ],
}


@dataclass(slots=True)
class AnalysisResult:
    filtered_df: pd.DataFrame
    reference_player: str
    reference_squad: str
    role: str
    feature_group: str
    feature_columns: list[str]
    n_components: int
    pca: PCA
    coords: pd.DataFrame
    combined_df: pd.DataFrame
    replacements: pd.DataFrame
    top_variables: list[str]
    contribution_table: pd.DataFrame
    correlation_table: pd.DataFrame
    variance_table: pd.DataFrame
    radar_frame: pd.DataFrame
    summary: str


def load_player_data(data_path: Path | str = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(data_path, sep="|")
    frame = frame.copy()

    for column in ["Age", "MP", "Min"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in frame.columns:
        if column in IDENTITY_COLUMNS:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["Age"] = frame["Age"].fillna(0)
    frame["MP"] = frame["MP"].fillna(0)
    frame["Min"] = frame["Min"].fillna(0)
    frame = frame.fillna(0)
    return frame


def get_role_mask(frame: pd.DataFrame, role: str) -> pd.Series:
    try:
        return ROLE_FILTERS[role](frame)
    except KeyError as exc:
        raise ValueError(f"Unknown role: {role}") from exc


def get_role_options() -> list[str]:
    return list(ROLE_GROUPS.keys())


def get_available_squads(frame: pd.DataFrame, role: str) -> list[str]:
    role_frame = frame.loc[get_role_mask(frame, role)]
    return sorted(role_frame["Squad"].dropna().astype(str).unique().tolist())


def get_available_players(frame: pd.DataFrame, role: str, squad: str) -> list[str]:
    subset = frame.loc[get_role_mask(frame, role) & (frame["Squad"].astype(str) == squad)]
    return sorted(subset["Player"].dropna().astype(str).unique().tolist())


def get_stat_group_options(role: str) -> list[str]:
    return ROLE_GROUPS[role]


def get_feature_columns(frame: pd.DataFrame, feature_group: str) -> list[str]:
    if feature_group == "Overall":
        ordered_columns = []
        for values in FEATURE_GROUPS.values():
            ordered_columns.extend(values)
        columns = [column for column in dict.fromkeys(ordered_columns) if column in frame.columns]
    else:
        columns = [column for column in FEATURE_GROUPS[feature_group] if column in frame.columns]

    usable_columns: list[str] = []
    for column in columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        if series.dropna().nunique() <= 1:
            continue
        usable_columns.append(column)

    return usable_columns


def filter_reference_pool(
    frame: pd.DataFrame,
    role: str,
    squad: str,
    player: str,
    max_age: float,
    min_matches: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    role_mask = get_role_mask(frame, role)
    reference_mask = role_mask & (frame["Squad"].astype(str) == squad) & (frame["Player"].astype(str) == player)
    reference_row = frame.loc[reference_mask]
    if reference_row.empty:
        raise ValueError("The selected player is not available for the chosen squad and role.")

    reference_squad = str(reference_row.iloc[0]["Squad"])
    comparison_pool = frame.loc[
        role_mask
        & (frame["Squad"].astype(str) != reference_squad)
        & (frame["Age"] <= max_age)
        & (frame["MP"] >= min_matches)
    ]

    filtered = pd.concat([reference_row, comparison_pool], ignore_index=False)
    filtered = filtered.drop_duplicates(subset=["Player"], keep="first").reset_index(drop=True)
    return filtered, reference_row.reset_index(drop=True)


def _build_variance_table(pca: PCA) -> pd.DataFrame:
    variance = pd.DataFrame(
        {
            "Component": [f"Dim.{index + 1}" for index in range(len(pca.explained_variance_))],
            "Eigenvalue": pca.explained_variance_,
            "Variance (%)": pca.explained_variance_ratio_ * 100,
        }
    )
    variance["Cumulative (%)"] = variance["Variance (%)"].cumsum()
    return variance.round(3)


def _build_contribution_table(feature_columns: list[str], pca: PCA) -> pd.DataFrame:
    component_names = [f"Dim.{index + 1}" for index in range(pca.components_.shape[0])]
    loadings = pd.DataFrame(pca.components_.T, index=feature_columns, columns=component_names)
    contributions = (loadings**2) * 100
    contributions["Total"] = contributions.sum(axis=1)
    return contributions.sort_values("Total", ascending=False).round(3)


def _build_correlation_table(feature_columns: list[str], pca: PCA) -> pd.DataFrame:
    component_names = [f"Dim.{index + 1}" for index in range(pca.components_.shape[0])]
    correlations = pd.DataFrame(
        pca.components_.T * np.sqrt(pca.explained_variance_), index=feature_columns, columns=component_names
    )
    return correlations.round(3)


def _build_radar_frame(filtered_df: pd.DataFrame, top_variables: list[str]) -> pd.DataFrame:
    scaler = StandardScaler()
    radar_values = filtered_df[["Player", *top_variables]].copy()
    radar_values[top_variables] = scaler.fit_transform(radar_values[top_variables])
    return radar_values


def _build_similarity_rankings(combined_df: pd.DataFrame, reference_player: str, n_replacements: int) -> pd.DataFrame:
    coordinate_columns = [column for column in combined_df.columns if column.startswith("Dim.")]
    coords = combined_df[coordinate_columns].to_numpy()
    distances = pairwise_distances(coords, metric="euclidean")
    max_distance = float(np.max(distances))
    if max_distance == 0:
        similarity = np.ones_like(distances)
    else:
        similarity = 1 - (distances / max_distance)

    reference_index = combined_df.index[combined_df["Player"] == reference_player][0]
    ranked_indices = np.argsort(-similarity[reference_index])
    ranked_indices = [index for index in ranked_indices if index != reference_index]
    ranked_indices = ranked_indices[: min(n_replacements, len(ranked_indices))]

    replacement_columns = ["Player", "Squad", "Position", "Age", "MP", *coordinate_columns]
    replacements = combined_df.loc[ranked_indices, replacement_columns].copy()
    replacements["similarity"] = np.round(similarity[reference_index, ranked_indices], 3)
    return replacements.sort_values("similarity", ascending=False).reset_index(drop=True)


def run_analysis(
    frame: pd.DataFrame,
    role: str,
    squad: str,
    player: str,
    feature_group: str,
    max_age: float,
    min_matches: float,
    n_replacements: int,
    n_clusters: int,
) -> AnalysisResult:
    filtered_df, reference_row = filter_reference_pool(frame, role, squad, player, max_age, min_matches)
    feature_columns = get_feature_columns(filtered_df, feature_group)
    if not feature_columns:
        raise ValueError("No usable statistics are available for the selected stat profile.")
    if len(filtered_df) < 2:
        raise ValueError("Need at least two players in the comparison pool to run PCA.")

    feature_data = filtered_df[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(feature_data)

    full_pca = PCA().fit(scaled_data)
    candidate_dimensions = int(np.sum(full_pca.explained_variance_ > 1))
    n_components = max(1, min(candidate_dimensions, scaled_data.shape[0], scaled_data.shape[1]))

    pca = PCA(n_components=n_components, random_state=42)
    coordinate_array = pca.fit_transform(scaled_data)
    coordinate_columns = [f"Dim.{index + 1}" for index in range(n_components)]
    coords = pd.DataFrame(coordinate_array, columns=coordinate_columns)
    coords.insert(0, "Player", filtered_df["Player"].values)

    combined_df = filtered_df.merge(coords, on="Player", how="left")

    cluster_count = min(max(2, n_clusters), len(combined_df))
    if len(combined_df) >= cluster_count:
        kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
        combined_df["cluster"] = kmeans.fit_predict(combined_df[coordinate_columns]) + 1
    else:
        combined_df["cluster"] = 1

    contribution_table = _build_contribution_table(feature_columns, pca)
    correlation_table = _build_correlation_table(feature_columns, pca)
    variance_table = _build_variance_table(pca)

    top_variables = contribution_table.head(6).index.tolist()
    radar_frame = _build_radar_frame(filtered_df, top_variables)
    replacements = _build_similarity_rankings(combined_df, player, n_replacements)

    if replacements.empty:
        summary = "No replacement candidates were found with the current filters."
    else:
        summary = f"Successfully found {len(replacements)} replacement candidates for {player}."

    return AnalysisResult(
        filtered_df=filtered_df,
        reference_player=player,
        reference_squad=str(reference_row.iloc[0]["Squad"]),
        role=role,
        feature_group=feature_group,
        feature_columns=feature_columns,
        n_components=n_components,
        pca=pca,
        coords=coords,
        combined_df=combined_df,
        replacements=replacements,
        top_variables=top_variables,
        contribution_table=contribution_table,
        correlation_table=correlation_table,
        variance_table=variance_table,
        radar_frame=radar_frame,
        summary=summary,
    )


def build_radar_figure(result: AnalysisResult, comparison_player: str) -> go.Figure:
    players = [result.reference_player, comparison_player]
    palette = ["#22c55e", "#60a5fa"]
    figure = go.Figure()

    for index, player in enumerate(players):
        row = result.radar_frame.loc[result.radar_frame["Player"] == player]
        if row.empty:
            continue
        values = row.iloc[0][result.top_variables].tolist()
        values.append(values[0])
        categories = result.top_variables + [result.top_variables[0]]
        figure.add_trace(
            go.Scatterpolar(
                r=values,
                theta=categories,
                fill="toself",
                name=player,
                line=dict(color=palette[index], width=3),
            )
        )

    figure.update_layout(
        template="plotly_dark",
        title="Reference player vs selected replacement",
        polar=dict(radialaxis=dict(visible=True, showticklabels=False)),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return figure


def build_cluster_figure(result: AnalysisResult) -> go.Figure:
    combined_df = result.combined_df.copy()
    x_axis = "Dim.1"
    y_axis = "Dim.2" if result.n_components > 1 else "Dim.1"

    figure = go.Figure()
    cluster_values = sorted(combined_df["cluster"].dropna().unique().tolist())
    colors = ["#60a5fa", "#34d399", "#f59e0b", "#f472b6", "#a78bfa", "#f87171", "#22c55e"]

    for index, cluster in enumerate(cluster_values):
        cluster_frame = combined_df.loc[combined_df["cluster"] == cluster]
        figure.add_trace(
            go.Scatter(
                x=cluster_frame[x_axis],
                y=cluster_frame[y_axis],
                mode="markers",
                name=f"Cluster {cluster}",
                marker=dict(size=12, color=colors[index % len(colors)], opacity=0.8),
                text=[
                    f"Player: {player}<br>Squad: {squad}<br>Age: {age}<br>MP: {mp}<br>Nation: {nation}<br>Cluster: {cluster}"
                    for player, squad, age, mp, nation in zip(
                        cluster_frame["Player"],
                        cluster_frame["Squad"],
                        cluster_frame["Age"],
                        cluster_frame["MP"],
                        cluster_frame["Nation"],
                    )
                ],
                hovertemplate="%{text}<extra></extra>",
            )
        )

    reference_row = combined_df.loc[combined_df["Player"] == result.reference_player]
    if not reference_row.empty:
        figure.add_trace(
            go.Scatter(
                x=reference_row[x_axis],
                y=reference_row[y_axis],
                mode="markers+text",
                name=result.reference_player,
                text=[result.reference_player],
                textposition="top center",
                marker=dict(size=18, color="#f8fafc", line=dict(color="#111827", width=2)),
                hovertemplate="Reference player<extra></extra>",
            )
        )

    x_title = f"Most contributed is {x_axis}" if result.n_components > 0 else x_axis
    y_title = f"Most contributed is {y_axis}" if result.n_components > 1 else y_axis
    figure.update_layout(
        template="plotly_dark",
        title="Cluster visualization using principal components",
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return figure
