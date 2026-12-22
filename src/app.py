import streamlit as st
import geopandas as gpd
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from mcda import (
    DEFAULT_VARIABLES_META,
    run_mcda_pipeline,
)

st.set_page_config(
    layout="wide",
    page_title="SWD - Ocena Atrakcyjności Powiatów (MCDA)",
    page_icon="📊",
)


def normalize_powiat_name(name: str) -> str:
    """Ujednolica nazwę powiatu z GUS i GeoJSON do bezpiecznego klucza łączenia."""
    s = str(name).lower().strip()
    for prefix in ["powiat m. st. ", "powiat m. ", "powiat ", "m. st. ", "m. "]:
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s.strip()


@st.cache_data
def load_geodata_and_stats():
    gdf = gpd.read_file("data/processed/powiaty_clean.geojson")

    # Wyciągamy najlepszy dostępny 4-cyfrowy TERYT z GeoJSON
    teryt_col = None
    for candidate in ["JPT_KOD_JE", "id", "teryt", "TERYT"]:
        if candidate in gdf.columns:
            vals = gdf[candidate].astype(str).str.strip().str.zfill(4).str[:4]
            if "1465" in set(vals) or "2478" in set(vals):
                gdf["teryt_geo"] = vals
                teryt_col = "teryt_geo"
                break

    gdf["join_key"] = gdf["nazwa"].apply(normalize_powiat_name)

    csv_path = Path("data/raw/gus_powiaty.csv")
    if not csv_path.exists():
        st.error("Nie znaleziono pliku `data/raw/gus_powiaty.csv`. Uruchom najpierw `python src/api_client.py`.")
        st.stop()

    df_stats = pd.read_csv(csv_path, dtype={"teryt": str})
    df_stats["teryt"] = df_stats["teryt"].str.zfill(4)
    df_stats["join_key"] = df_stats["nazwa_gus"].apply(normalize_powiat_name)

    # Rozróżnienie powiatów ziemskich i grodzkich o tej samej nazwie (np. powiat poznański vs m. Poznań)
    # W GUS miasta na prawach powiatu mają TERYT kończący się na >= 61 (np. 3064 Poznań, 1465 Warszawa)
    is_city_gus = df_stats["teryt"].str[2:4].astype(int) >= 61
    df_stats["join_key"] = df_stats["join_key"] + is_city_gus.map({True: "_miasto", False: "_ziemski"})

    is_city_geo = gdf["nazwa"].str.lower().str.contains(r"^powiat [A-ZĄĆĘŁŃÓŚŹŻ]|^m\.|miasto", regex=True)
    # W GeoJSON miasta na prawach powiatu pisane są wielką literą ("powiat Poznań"), a ziemskie przymiotnikiem ("powiat poznański")
    is_city_geo = gdf["nazwa"].str.replace("powiat ", "", regex=False).str[0].str.isupper()
    gdf["join_key"] = gdf["join_key"] + is_city_geo.map({True: "_miasto", False: "_ziemski"})

    # Przypisanie właściwego TERYT z GUS do geometrii GeoJSON
    key_to_teryt = dict(zip(df_stats["join_key"], df_stats["teryt"]))
    key_to_name = dict(zip(gdf["join_key"], gdf["nazwa"]))

    if teryt_col:
        gdf["teryt"] = gdf[teryt_col]
    else:
        fallback_teryt = pd.Series(gdf.index.astype(str).str.zfill(4), index=gdf.index)
        gdf["teryt"] = gdf["join_key"].map(key_to_teryt).fillna(fallback_teryt)

    df_stats["nazwa"] = df_stats["join_key"].map(key_to_name).fillna(df_stats["nazwa_gus"])
    return gdf, df_stats


gdf, df_all_years = load_geodata_and_stats()

# --- PANEL BOCZNY (KONFIGURACJA DECYDENTA) ---
st.sidebar.header("⚙️ Konfiguracja modelu MCDA")

available_years = sorted(df_all_years["rok"].dropna().unique().astype(int).tolist(), reverse=True)
default_year_idx = available_years.index(2023) if 2023 in available_years else 0
selected_year = st.sidebar.selectbox("Rok analizy (BDL GUS):", available_years, index=default_year_idx)

df_year = df_all_years[df_all_years["rok"] == selected_year].copy()

method_choice = st.sidebar.radio(
    "Metoda porządkowania liniowego:",
    options=["TOPSIS", "Hellwig"],
    help="TOPSIS mierzy bliskość do ideału i antyideału. Hellwig opiera się na odległości od wzorca rozwoju.",
)

norm_choice = st.sidebar.selectbox(
    "Metoda normalizacji zmiennych:",
    options=["unitarization", "vector"],
    format_func=lambda x: "Unitaryzacja zerowana [0, 1]" if x == "unitarization" else "Normalizacja wektorowa",
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚖️ System wag kryteriów")

weight_mode = st.sidebar.radio(
    "Sposób wyznaczania wag:",
    options=["Wagi eksperckie (suwaki)", "Wagi równe", "Entropia Shannona (obiektywne)"],
)

custom_weights = None
if weight_mode == "Wagi eksperckie (suwaki)":
    st.sidebar.caption("Określ ważność poszczególnych wymiarów oceny (0–10):")
    w_praca = st.sidebar.slider("1. Rynek pracy i kapitał ludzki", 0, 10, 5)
    w_gosp = st.sidebar.slider("2. Gospodarka i przedsiębiorczość", 0, 10, 5)
    w_demo = st.sidebar.slider("3. Demografia i mieszkalnictwo", 0, 10, 5)
    w_infra = st.sidebar.slider("4. Infrastruktura i finanse", 0, 10, 5)

    cat_map = {
        "Rynek pracy": w_praca,
        "Gospodarka": w_gosp,
        "Demografia i mieszkania": w_demo,
        "Infrastruktura i finanse": w_infra,
    }
    custom_weights = {m.code: float(cat_map.get(m.category, 5)) for m in DEFAULT_VARIABLES_META}

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Selekcja zmiennych")
auto_screen = st.sidebar.checkbox("Automatyczna redukcja zmiennych", value=True)
corr_thresh = (
    st.sidebar.slider("Próg korelacji Pearsona |r|:", 0.70, 0.99, 0.85, 0.01)
    if auto_screen
    else 0.85
)

# --- OBLICZENIA MCDA ---
mcda_res = run_mcda_pipeline(
    df=df_year,
    custom_weights=custom_weights,
    use_entropy_weights=(weight_mode == "Entropia Shannona (obiektywne)"),
    norm_method=norm_choice,
    auto_screen=auto_screen,
    corr_threshold=corr_thresh,
)

ranking_df = mcda_res.ranking_df

# --- NAGŁÓWEK I METRYKI ---
st.title(f"📊 System Wspomagania Decyzji: Atrakcyjność Powiatów Polski ({selected_year})")

score_col = "TOPSIS_score" if method_choice == "TOPSIS" else "Hellwig_score"
rank_col = "TOPSIS_rank" if method_choice == "TOPSIS" else "Hellwig_rank"

leader_row = ranking_df.sort_values(rank_col).iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lider rankingu", leader_row["nazwa"], f"Wynik: {leader_row[score_col]:.4f}")
c2.metric("Aktywne wskaźniki", f"{len(mcda_res.active_variables)} / 16")
c3.metric("Korelacja Spearmana (ρ)", f"{mcda_res.spearman_rho:.4f}", help="Zgodność między TOPSIS a Hellwigiem")
c4.metric("Korelacja Kendalla (τ)", f"{mcda_res.kendall_tau:.4f}")

# --- ZAKŁADKI GŁÓWNE ---
tab_map, tab_table, tab_profile = st.tabs([
    "🗺️ Mapa przestrzenna",
    "📋 Ranking i porównanie metod",
    "🕸️ Profil powiatu (Radar)",
])

with tab_map:
    map_df = gdf[["teryt", "nazwa", "geometry"]].merge(
        ranking_df.drop(columns=["nazwa"], errors="ignore"),
        on="teryt",
        how="left",
    )
    missing_on_map = map_df[score_col].isna().sum()
    if missing_on_map > 0:
        st.warning(f"Uwaga: {missing_on_map} powiatów nie połączyło się po kodzie TERYT.")

    geojson_data = map_df.__geo_interface__

    fig_map = px.choropleth(
        map_df,
        geojson=geojson_data,
        locations="teryt",
        featureidkey="properties.teryt",
        color=score_col,
        hover_name="nazwa",
        hover_data={
            "teryt": True,
            score_col: ":.4f",
            "TOPSIS_rank": True,
            "Hellwig_rank": True,
        },
        color_continuous_scale="Viridis",
        labels={
            score_col: f"Wskaźnik {method_choice}",
            "TOPSIS_rank": "Miejsce (TOPSIS)",
            "Hellwig_rank": "Miejsce (Hellwig)",
            "teryt": "TERYT",
        },
    )
    fig_map.update_geos(fitbounds="locations", visible=False)
    fig_map.update_layout(
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        height=680,
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
    )
    st.plotly_chart(fig_map, width="stretch", config={"scrollZoom": True})

with tab_table:
    col_search, col_export = st.columns([3, 1])
    search_txt = col_search.text_input("Szukaj powiatu po nazwie lub kodzie TERYT:", "")

    display_df = ranking_df.sort_values(rank_col).copy()
    if search_txt:
        mask = (
            display_df["nazwa"].str.contains(search_txt, case=False, na=False)
            | display_df["teryt"].str.contains(search_txt, case=False, na=False)
        )
        display_df = display_df[mask]

    # Brak duplikatów kolumn w st.dataframe!
    cols_to_show = [
        "teryt",
        "nazwa",
        "TOPSIS_rank",
        "TOPSIS_score",
        "Hellwig_rank",
        "Hellwig_score",
        "Rank_diff",
    ]
    st.dataframe(display_df[cols_to_show], width="stretch", height=500, hide_index=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
    col_export.download_button(
        label="📥 Pobierz ranking (CSV)",
        data=csv_bytes,
        file_name=f"ranking_powiatow_{selected_year}_{method_choice.lower()}.csv",
        mime="text/csv",
    )

    if auto_screen and (mcda_res.dropped_low_cv or mcda_res.dropped_high_corr):
        with st.expander("Szczegóły odrzuconych wskaźników (preprocessing)"):
            if mcda_res.dropped_low_cv:
                st.write("**Niska zmienność (CV ≤ 10%):**", mcda_res.dropped_low_cv)
            if mcda_res.dropped_high_corr:
                st.write("**Silna korelacja (|r| > próg):**", mcda_res.dropped_high_corr)

with tab_profile:
    powiat_names = ranking_df.sort_values("nazwa")["nazwa"].tolist()
    p1_col, p2_col = st.columns(2)
    selected_p1 = p1_col.selectbox("Wybierz powiat główny:", powiat_names, index=0)
    selected_p2 = p2_col.selectbox("Porównaj z powiatem (opcjonalnie):", ["Brak"] + powiat_names, index=0)

    dim_cols = [c for c in ranking_df.columns if c.startswith("Dim_")]
    dim_labels = [c.replace("Dim_", "") for c in dim_cols]

    fig_radar = go.Figure()
    row1 = ranking_df[ranking_df["nazwa"] == selected_p1].iloc[0]
    fig_radar.add_trace(
        go.Scatterpolar(
            r=[row1[c] for c in dim_cols],
            theta=dim_labels,
            fill="toself",
            name=f"{selected_p1} (Miejsce #{row1[rank_col]})",
        )
    )

    if selected_p2 != "Brak":
        row2 = ranking_df[ranking_df["nazwa"] == selected_p2].iloc[0]
        fig_radar.add_trace(
            go.Scatterpolar(
                r=[row2[c] for c in dim_cols],
                theta=dim_labels,
                fill="toself",
                name=f"{selected_p2} (Miejsce #{row2[rank_col]})",
            )
        )

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        height=520,
        paper_bgcolor="#0E1117",
        font_color="#FAFAFA",
    )
    st.plotly_chart(fig_radar, width="stretch")