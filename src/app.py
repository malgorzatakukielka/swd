import streamlit as st
import geopandas as gpd
import plotly.express as px
import numpy as np

st.set_page_config(layout="wide", page_title="SWD - Atrakcyjność Powiatów")

st.markdown(
    """
    <style>
    .stPlotlyChart, .js-plotly-plot, .plot-container {
        width: 100% !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_geodata():
    gdf = gpd.read_file("data/processed/powiaty_clean.geojson")
    np.random.seed(42)
    gdf["test_score"] = np.random.uniform(0.2, 0.9, size=len(gdf))
    return gdf

gdf = load_geodata()

st.title("Test warstwy przestrzennej powiatów (380 jednostek)")

fig = px.choropleth(
    gdf,
    geojson=gdf.set_index("teryt").geometry.__geo_interface__,
    locations="teryt",
    color="test_score",
    hover_name="nazwa",
    hover_data={"teryt": True, "test_score": ":.3f"},
    color_continuous_scale="Viridis",
)

fig.update_geos(
    projection_type="mercator",
    center={"lat": 52.0, "lon": 19.4},
    lonaxis_range=[11.0, 28.0],
    lataxis_range=[48.8, 55.2],
    visible=False,
    bgcolor="rgba(0,0,0,0)",
)

fig.update_traces(
    marker_line_width=0.5,
    marker_line_color="#1E1E1E"
)

fig.update_layout(
    autosize=True,
    height=680,
    margin={"r": 0, "t": 30, "l": 0, "b": 0},
    geo=dict(
        domain={"x": [0, 1], "y": [0, 1]},
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    geo_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA"
)

plotly_config = {
    "scrollZoom": True,
    "displayModeBar": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"],
    "displaylogo": False,
}

st.plotly_chart(fig, use_container_width=True, config=plotly_config)