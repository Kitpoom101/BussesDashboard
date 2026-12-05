"""Bangkok District BI dashboard.

Run from the SillyDataSci folder:
    streamlit run BIDashboard/dashboard.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_prep as dp

st.set_page_config(page_title="Bangkok District BI", page_icon="🚌", layout="wide")


# ------------------------------------------------------------------ theme
def _is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


DARK = _is_dark()
# Validated palette (dataviz reference instance). Livery order is the stack order
# and was run through validate_palette.js in both modes (adjacent CVD ΔE ≥ 10).
if DARK:
    INK, INK2, GRID, AXIS, SURFACE = "#efefef", "#9c9c9c", "#303030", "#474747", "#191919"
    SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
    OTHER_GRAY = "#6b6b6b"
    SEQ = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
    MAP_STYLE = "carto-darkmatter"
else:
    INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    OTHER_GRAY = "#8a8a8a"
    SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    MAP_STYLE = "carto-positron"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES
LIVERY_ORDER = list(dp.LIVERY_LABELS.values()) + [dp.OTHER_VEHICLES]
LIVERY_COLORS = dict(zip(LIVERY_ORDER, [RED, BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, OTHER_GRAY]))
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

METRICS = {
    "Population": ("population", ",.0f"),
    "Tax revenue per resident (฿)": ("tax_per_capita", ",.0f"),
    "Total tax revenue (M฿)": ("tax_total_m", ",.0f"),
    "Bus stops per 10k residents": ("stops_per_10k", ".1f"),
    "Bus routes serving district": ("n_routes", ",.0f"),
    "Buses seen per CCTV camera": ("detections_per_camera", ",.0f"),
    "Median Sansiri start price (M฿)": ("median_price_m", ",.1f"),
}


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=4, r=12, t=36 if legend else 12, b=4),
        font=dict(family=FONT, color=INK2, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend, barcornerradius=4,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None,
                    font=dict(color=INK2)),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, title_font_color=INK2)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, title_font_color=INK2)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None,
                    config={"displaylogo": False})


def fmt(v, spec: str) -> str:
    return "—" if v is None or pd.isna(v) else format(v, spec)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Joining datasets…")
def load() -> dict[str, pd.DataFrame]:
    t = dp.build_all()
    t["districts"]["tax_total_m"] = t["districts"]["tax_total"] / 1e6
    return t


T = load()
ALL_D, STOPS, ROUTE_D = T["districts"], T["stops"], T["route_district"]
DET, CAMS, WEATHER, HOUSING = T["detections"], T["cameras"], T["weather"], T["housing"]
CITY_MEDIAN = ALL_D[[c for c, _ in METRICS.values()]].median()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Filters")
    metric_name = st.selectbox("Map & ranking metric", list(METRICS), index=3)
    labels = ALL_D.sort_values("district_en")["label"].tolist()
    picked = st.multiselect("Districts", labels, placeholder="All 50 districts")
    ptypes = st.multiselect("Property types", list(dp.HOUSING_FILES), default=list(dp.HOUSING_FILES))
    liveries = st.multiselect("Vehicle liveries (CCTV)", LIVERY_ORDER, default=LIVERY_ORDER)
    include_outside = st.toggle("Include Sansiri projects outside Bangkok", value=False)
    st.caption("Leave *Districts* empty to include all 50.")

sel_names = set(ALL_D.loc[ALL_D["label"].isin(picked), "thai_name"]) if picked else set(ALL_D["thai_name"])
D = ALL_D[ALL_D["thai_name"].isin(sel_names)].copy()
det = DET[DET["thai_name"].isin(sel_names) & DET["livery_group"].isin(liveries)]
cams = CAMS[CAMS["thai_name"].isin(sel_names)]
in_scope = HOUSING["thai_name"].isin(sel_names)
if include_outside and not picked:
    in_scope |= HOUSING["thai_name"].eq(dp.OUTSIDE_BKK)
hous = HOUSING[in_scope & HOUSING["type"].isin(ptypes)]
name_to_label = dict(zip(ALL_D["thai_name"], ALL_D["label"]))
name_to_en = dict(zip(ALL_D["thai_name"], ALL_D["district_en"]))

metric_col, metric_fmt = METRICS[metric_name]

# ------------------------------------------------------------------ header + KPIs
st.title("Bangkok District BI")
st.caption("Population, tax, bus network, CCTV bus traffic and Sansiri housing, "
           "rolled up to Bangkok's 50 districts (เขต).")

k = st.columns(6)
k[0].metric("Residents", f"{D['population'].sum():,.0f}", border=True)
k[1].metric("Tax revenue", f"฿{D['tax_total'].sum() / 1e9:,.2f}B", border=True,
            help="Sum of all local tax types, BMA collection data.")
k[2].metric("Bus routes", f"{ROUTE_D[ROUTE_D['thai_name'].isin(sel_names)]['route_id'].nunique():,}",
            border=True, help="Distinct routes with at least one stop in the selection.")
k[3].metric("Bus stops", f"{D['n_stops'].sum():,}", border=True)
k[4].metric("Buses seen on CCTV", f"{len(det):,}", border=True,
            help=f"{len(cams)} cameras, 25–31 Aug 2026, 06:00–21:00.")
med_price = hous["price_m"].median()
k[5].metric("Median Sansiri price", "—" if pd.isna(med_price) else f"{med_price:,.1f} M฿", border=True,
            help=f"Starting price across {len(hous)} projects.")

tab_over, tab_bus, tab_house, tab_drill, tab_data = st.tabs(
    ["Overview", "Bus traffic (CCTV)", "Housing", "District drill-down", "Data"])

# ------------------------------------------------------------------ overview
with tab_over:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader(f"{metric_name} by district")
        t1, t2 = st.columns(2)
        show_cams = t1.toggle("Show CCTV cameras", value=False)
        show_proj = t2.toggle("Show Sansiri projects", value=False)

        fig = go.Figure()
        has = D[D[metric_col].notna()]
        nodata = D[D[metric_col].isna()]
        size = lambda pop: 10 + 34 * np.sqrt(pop / ALL_D["population"].max())
        if len(nodata):
            fig.add_trace(go.Scattermap(
                lat=nodata["latitude"], lon=nodata["longitude"], mode="markers",
                marker=dict(size=size(nodata["population"]), color=OTHER_GRAY, opacity=0.35),
                name="No data", text=nodata["label"],
                hovertemplate="<b>%{text}</b><br>No data for this metric<extra></extra>"))
        fig.add_trace(go.Scattermap(
            lat=has["latitude"], lon=has["longitude"], mode="markers",
            marker=dict(size=size(has["population"]), color=has[metric_col],
                        colorscale=SEQ, opacity=0.85, showscale=True,
                        colorbar=dict(title=dict(text="", side="right"), thickness=10,
                                      len=0.6, tickfont=dict(color=INK2), outlinewidth=0)),
            name=metric_name, text=has["label"], customdata=np.column_stack([has["population"], has[metric_col]]),
            hovertemplate=("<b>%{text}</b><br>" + metric_name + ": %{customdata[1]:" + metric_fmt
                           + "}<br>Population: %{customdata[0]:,.0f}<extra></extra>")))
        if show_cams and len(cams):
            fig.add_trace(go.Scattermap(
                lat=cams["latitude"], lon=cams["longitude"], mode="markers",
                marker=dict(size=7, color=INK), name="CCTV camera", text=cams["label"],
                customdata=cams[["detections"]],
                hovertemplate="<b>%{text}</b><br>Buses seen: %{customdata[0]:,}<extra>CCTV</extra>"))
        if show_proj and len(hous):
            fig.add_trace(go.Scattermap(
                lat=hous["latitude"], lon=hous["longitude"], mode="markers",
                marker=dict(size=9, color=ORANGE), name="Sansiri project", text=hous["title"],
                customdata=hous[["type", "price_m"]],
                hovertemplate="<b>%{text}</b><br>%{customdata[0]} · from %{customdata[1]:.2f} M฿"
                              "<extra>Sansiri</extra>"))
        fig.update_layout(map=dict(style=MAP_STYLE, center=dict(lat=13.76, lon=100.58), zoom=9.4))
        style(fig, 600, legend=show_cams or show_proj)
        show(fig)
        st.caption("Bubble size = population; position = district centroid.")

    with right:
        st.subheader("Ranking")
        mode = st.radio("Show", ["Top 15", "Bottom 15", "All"], horizontal=True,
                        label_visibility="collapsed")
        r = D.dropna(subset=[metric_col]).sort_values(metric_col, ascending=False)
        if mode == "Top 15":
            r = r.head(15)
        elif mode == "Bottom 15":
            r = r.tail(15)
        fig = go.Figure(go.Bar(
            x=r[metric_col], y=r["district_en"], orientation="h", marker_color=BLUE,
            customdata=r[["thai_name"]],
            hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>%{x:" + metric_fmt + "}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
        fig.update_layout(bargap=0.3)
        style(fig, max(320, 22 * len(r) + 60), legend=False)
        show(fig)
        n_missing = D[metric_col].isna().sum()
        if n_missing:
            st.caption(f"{n_missing} of {len(D)} districts have no data for this metric.")

    st.subheader("Who pays the most tax, and who gets the most bus stops?")
    s = D.dropna(subset=["tax_per_capita", "stops_per_10k"])
    if len(s):
        lab = pd.concat([s.nlargest(3, "tax_per_capita"), s.nlargest(3, "stops_per_10k"),
                         s.nsmallest(2, "stops_per_10k")]).drop_duplicates("thai_name")
        fig = go.Figure(go.Scatter(
            x=s["tax_per_capita"], y=s["stops_per_10k"], mode="markers",
            marker=dict(size=10 + 30 * np.sqrt(s["population"] / ALL_D["population"].max()),
                        color=BLUE, opacity=0.75, line=dict(color=SURFACE, width=2)),
            text=s["label"], customdata=s[["population"]],
            hovertemplate=("<b>%{text}</b><br>Tax per resident: ฿%{x:,.0f}"
                           "<br>Stops per 10k: %{y:.1f}<br>Population: %{customdata[0]:,.0f}<extra></extra>")))
        fig.add_trace(go.Scatter(
            x=lab["tax_per_capita"], y=lab["stops_per_10k"], mode="text", text=lab["district_en"],
            textposition="top center", textfont=dict(color=INK2, size=11), hoverinfo="skip"))
        fig.add_hline(y=CITY_MEDIAN["stops_per_10k"], line=dict(color=AXIS, width=1))
        fig.add_vline(x=CITY_MEDIAN["tax_per_capita"], line=dict(color=AXIS, width=1))
        fig.update_xaxes(type="log", title="Tax revenue per resident (฿, log scale)")
        fig.update_yaxes(title="Bus stops per 10k residents")
        style(fig, 440, legend=False)
        show(fig)
        st.caption("Lines mark the city medians. Bubble size = population. Stops are assigned "
                   "to the nearest district centroid, so counts are approximate.")

# ------------------------------------------------------------------ bus traffic
with tab_bus:
    if det.empty:
        st.info("No CCTV detections for the current filters. CCTV cameras cover 20 districts.")
    else:
        st.subheader("Vehicle livery mix by district")
        share = st.toggle("Show as share of district total", value=False)
        mix = det.groupby(["thai_name", "livery_group"]).size().rename("n").reset_index()
        mix["district"] = mix["thai_name"].map(name_to_en)
        order = mix.groupby("district")["n"].sum().sort_values(ascending=False).index.tolist()
        fig = px.bar(mix, y="district", x="n", color="livery_group", orientation="h",
                     category_orders={"livery_group": LIVERY_ORDER, "district": order},
                     color_discrete_map=LIVERY_COLORS,
                     labels={"n": "Vehicles detected", "district": "", "livery_group": ""})
        fig.update_traces(marker_line_color=SURFACE, marker_line_width=1,
                          hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:,}<extra></extra>")
        if share:
            fig.update_layout(barnorm="percent")
            fig.update_xaxes(title="Share of vehicles detected (%)")
            fig.update_traces(hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.1f}%<extra></extra>")
        fig.update_yaxes(showgrid=False, tickfont=dict(color=INK))
        fig.update_layout(bargap=0.3, legend_traceorder="normal")
        style(fig, max(320, 26 * len(order) + 90))
        show(fig)
        st.caption("Liveries come from the YOLO + colour classifier on 25–31 Aug 2026 snapshots. "
                   "'Other vehicles' groups trucks, vans, coaches and unclassified.")

        a, b = st.columns(2, gap="large")
        with a:
            st.subheader("Time of day")
            hrs = det[det["hour"].between(6, 20)]
            hourly = (hrs.groupby("hour").size() / hrs["timestamp"].dt.date.nunique()).reindex(
                range(6, 21), fill_value=0)
            fig = go.Figure(go.Scatter(
                x=hourly.index, y=hourly.values, mode="lines+markers",
                line=dict(color=BLUE, width=2), marker=dict(size=8, color=BLUE,
                                                            line=dict(color=SURFACE, width=2)),
                hovertemplate="%{x}:00 · %{y:,.0f} vehicles/day<extra></extra>"))
            fig.update_xaxes(title="Hour of day", tickmode="array", tickvals=list(range(6, 21, 2)),
                             ticktext=[f"{h:02d}:00" for h in range(6, 21, 2)])
            fig.update_yaxes(title="Vehicles detected per day", rangemode="tozero")
            fig.update_layout(hovermode="x")
            style(fig, 340, legend=False)
            show(fig)
            st.caption("Average per day across the week. Hour 21 is omitted because capture stops at 21:00.")
        with b:
            st.subheader("Day of week")
            dow = det.groupby(det["timestamp"].dt.dayofweek).size().reindex(range(7), fill_value=0)
            fig = go.Figure(go.Bar(x=DAYS, y=dow.values, marker_color=BLUE,
                                   hovertemplate="%{x}: %{y:,} vehicles<extra></extra>"))
            fig.update_yaxes(title="Vehicles detected")
            fig.update_xaxes(showgrid=False)
            fig.update_layout(bargap=0.35)
            style(fig, 340, legend=False)
            show(fig)
            st.caption("One snapshot week (Tue 25 – Mon 31 Aug 2026), so each weekday is a single day.")

        st.subheader("Busiest cameras")
        top = cams.assign(n=cams["camera_id"].map(det["camera_id"].value_counts()).fillna(0)) \
                  .nlargest(15, "n")
        top = top[top["n"] > 0]
        top["name"] = top["label"].str.slice(0, 60) + " · " + top["thai_name"].map(name_to_en)
        fig = go.Figure(go.Bar(
            x=top["n"], y=top["name"], orientation="h", marker_color=BLUE,
            customdata=top[["camera_id", "image_count"]],
            hovertemplate="<b>%{y}</b><br>Camera %{customdata[0]}: %{x:,} vehicles "
                          "in %{customdata[1]:,} snapshots<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
        fig.update_xaxes(title="Vehicles detected")
        fig.update_layout(bargap=0.3)
        style(fig, 22 * len(top) + 80, legend=False)
        show(fig)

# ------------------------------------------------------------------ housing
with tab_house:
    if hous.empty:
        st.info("No Sansiri projects match the current filters.")
    else:
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader("Starting price by property type")
            fig = go.Figure()
            for t in [t for t in dp.HOUSING_FILES if t in set(hous["type"])]:
                h = hous[hous["type"] == t]
                fig.add_trace(go.Box(
                    y=h["price_m"], name=t, boxpoints="all", jitter=0.4, pointpos=0,
                    marker=dict(color=BLUE, size=7, opacity=0.6), line=dict(color=BLUE, width=2),
                    fillcolor="rgba(0,0,0,0)", text=h["title"],
                    hovertemplate="<b>%{text}</b><br>from %{y:.2f} M฿<extra></extra>"))
            fig.update_yaxes(type="log", title="Starting price (M฿, log scale)")
            fig.update_xaxes(showgrid=False, tickfont=dict(color=INK))
            style(fig, 420, legend=False)
            show(fig)
        with b:
            st.subheader("Median price by district")
            m = (hous[hous["thai_name"] != dp.OUTSIDE_BKK].groupby("thai_name")["price_m"]
                 .agg(["median", "size"]).reset_index().sort_values("median", ascending=False))
            m["district"] = m["thai_name"].map(name_to_en)
            fig = go.Figure(go.Bar(
                x=m["median"], y=m["district"], orientation="h", marker_color=BLUE,
                customdata=m[["size"]],
                hovertemplate="<b>%{y}</b><br>Median %{x:.2f} M฿ · %{customdata[0]} projects<extra></extra>"))
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
            fig.update_xaxes(title="Median starting price (M฿)")
            fig.update_layout(bargap=0.3)
            style(fig, max(420, 22 * len(m) + 60), legend=False)
            show(fig)

        st.subheader("Price vs. bus-stop density of the district")
        hb = hous[hous["thai_name"] != dp.OUTSIDE_BKK].merge(
            ALL_D[["thai_name", "district_en", "stops_per_10k"]], on="thai_name")
        if len(hb):
            fig = px.scatter(hb, x="stops_per_10k", y="price_m", facet_col="type",
                             category_orders={"type": list(dp.HOUSING_FILES)},
                             hover_name="title", log_y=True,
                             custom_data=["district_en"],
                             labels={"stops_per_10k": "District stops per 10k residents",
                                     "price_m": "Starting price (M฿)", "type": ""})
            fig.update_traces(marker=dict(color=BLUE, size=9, opacity=0.75,
                                          line=dict(color=SURFACE, width=2)),
                              hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}"
                                            "<br>%{y:.2f} M฿ · %{x:.1f} stops/10k<extra></extra>")
            fig.for_each_annotation(lambda an: an.update(text=an.text.split("=")[-1],
                                                         font=dict(color=INK)))
            style(fig, 360, legend=False)
            show(fig)
            st.caption("Bangkok projects only. Each dot is one project, placed at its district's stop density.")

        st.dataframe(
            hous.sort_values("price_m", ascending=False)[
                ["title", "type", "price_m", "project_area_rai", "thai_name", "url"]],
            hide_index=True, width="stretch",
            column_config={
                "title": "Project", "type": "Type",
                "price_m": st.column_config.NumberColumn("From (M฿)", format="%.2f"),
                "project_area_rai": st.column_config.NumberColumn("Area (rai)", format="%.1f"),
                "thai_name": "District",
                "url": st.column_config.LinkColumn("Link", display_text="sansiri.com"),
            })

# ------------------------------------------------------------------ drill-down
with tab_drill:
    opts = D.sort_values("district_en")["label"].tolist()
    default = D.loc[D["detections"].idxmax(), "label"] if len(D) else None
    choice = st.selectbox("District", opts, index=opts.index(default) if default in opts else 0)
    row = D[D["label"] == choice].iloc[0]
    name = row["thai_name"]

    cards = [
        ("Population", "population", ",.0f", ""),
        ("Tax per resident", "tax_per_capita", ",.0f", "฿"),
        ("Stops per 10k", "stops_per_10k", ".1f", ""),
        ("Bus routes", "n_routes", ",.0f", ""),
        ("Buses per camera", "detections_per_camera", ",.0f", ""),
        ("Median Sansiri price", "median_price_m", ",.1f", " M฿"),
    ]
    cols = st.columns(len(cards))
    for c, (label, col, spec, unit) in zip(cols, cards):
        v, med = row[col], CITY_MEDIAN[col]
        val = "—" if pd.isna(v) else (f"{unit}{v:{spec}}" if unit == "฿" else f"{v:{spec}}{unit}")
        delta = None if pd.isna(v) or pd.isna(med) or med == 0 else f"{v / med - 1:+.0%} vs city median"
        c.metric(label, val, delta, delta_color="off", border=True)

    ddet = DET[(DET["thai_name"] == name) & DET["livery_group"].isin(liveries)]
    dcams = CAMS[CAMS["thai_name"] == name]
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Livery mix")
        if ddet.empty:
            st.caption("No CCTV cameras in this district.")
        else:
            lv = ddet["livery_group"].value_counts().reindex(LIVERY_ORDER).dropna()
            lv = lv.sort_values(ascending=False)
            fig = go.Figure(go.Bar(
                x=lv.values, y=lv.index, orientation="h",
                marker_color=[LIVERY_COLORS[i] for i in lv.index],
                customdata=(100 * lv.values / lv.sum()),
                hovertemplate="<b>%{y}</b><br>%{x:,} vehicles (%{customdata:.1f}%)<extra></extra>"))
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
            fig.update_xaxes(title="Vehicles detected")
            fig.update_layout(bargap=0.3)
            style(fig, 320, legend=False)
            show(fig)
    with b:
        st.subheader("Time of day vs. city")
        if ddet.empty:
            st.caption("No CCTV cameras in this district.")
        else:
            def profile(x: pd.DataFrame) -> pd.Series:
                h = x[x["hour"].between(6, 20)].groupby("hour").size().reindex(range(6, 21), fill_value=0)
                return 100 * h / h.sum()
            city = profile(DET[DET["livery_group"].isin(liveries)])
            here = profile(ddet)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=city.index, y=city.values, name="All CCTV districts",
                                     mode="lines", line=dict(color=OTHER_GRAY, width=2),
                                     hovertemplate="%{y:.1f}%"))
            fig.add_trace(go.Scatter(x=here.index, y=here.values, name=row["district_en"],
                                     mode="lines+markers", line=dict(color=BLUE, width=2),
                                     marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                                     hovertemplate="%{y:.1f}%"))
            fig.update_xaxes(tickvals=list(range(6, 21, 2)),
                             ticktext=[f"{h:02d}:00" for h in range(6, 21, 2)])
            fig.update_yaxes(title="Share of day's vehicles (%)", rangemode="tozero")
            fig.update_layout(hovermode="x unified")
            style(fig, 320)
            show(fig)

    st.subheader("Weather at this district's cameras (25–31 Aug 2026)")
    w = WEATHER[WEATHER["thai_name"] == name]
    if w.empty:
        st.caption("No CCTV cameras, so no camera-level weather for this district.")
    else:
        wc = st.columns(4)
        wc[0].metric("Avg temperature", f"{w['temperature_c'].mean():.1f} °C", border=True)
        wc[1].metric("Max temperature", f"{w['temperature_c'].max():.1f} °C", border=True)
        wc[2].metric("Rain over the week", f"{w.groupby('camera_id')['rain_mm'].sum().mean():.1f} mm",
                     border=True, help="Weekly total, averaged over the district's cameras.")
        wc[3].metric("Max wind gust", f"{w['wind_gust_kmh'].max():.0f} km/h", border=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f"**CCTV cameras ({len(dcams)})**")
        if len(dcams):
            st.dataframe(dcams[["camera_id", "label", "detections", "image_count"]]
                         .sort_values("detections", ascending=False),
                         hide_index=True, width="stretch",
                         column_config={"camera_id": "ID", "label": "Location",
                                        "detections": "Vehicles", "image_count": "Snapshots"})
    with c2:
        dh = HOUSING[(HOUSING["thai_name"] == name) & HOUSING["type"].isin(ptypes)]
        st.markdown(f"**Sansiri projects ({len(dh)})**")
        if len(dh):
            st.dataframe(dh[["title", "type", "price_m", "url"]].sort_values("price_m"),
                         hide_index=True, width="stretch",
                         column_config={"title": "Project", "type": "Type",
                                        "price_m": st.column_config.NumberColumn("From (M฿)", format="%.2f"),
                                        "url": st.column_config.LinkColumn("Link", display_text="sansiri.com")})

# ------------------------------------------------------------------ data
with tab_data:
    cols = ["district_en", "thai_name", "population", "tax_rank", "tax_index", "tax_total",
            "tax_per_capita", "n_stops", "stops_per_10k", "n_routes", "n_cameras", "detections",
            "detections_per_camera", "top_livery", "n_projects", "median_price_m",
            "latitude", "longitude"]
    table = D[cols].sort_values("district_en")
    st.dataframe(table, hide_index=True, width="stretch", height=560,
                 column_config={
                     "district_en": "District", "thai_name": "เขต",
                     "population": st.column_config.NumberColumn("Population", format="localized"),
                     "tax_rank": "Tax rank", "tax_index": "Tax index",
                     "tax_total": st.column_config.NumberColumn("Tax total (฿)", format="localized"),
                     "tax_per_capita": st.column_config.NumberColumn("Tax / resident (฿)", format="localized"),
                     "n_stops": "Bus stops",
                     "stops_per_10k": st.column_config.NumberColumn("Stops / 10k", format="%.1f"),
                     "n_routes": "Routes", "n_cameras": "Cameras", "detections": "Vehicles seen",
                     "detections_per_camera": st.column_config.NumberColumn("Vehicles / camera", format="%.0f"),
                     "top_livery": "Top bus livery", "n_projects": "Sansiri projects",
                     "median_price_m": st.column_config.NumberColumn("Median price (M฿)", format="%.2f"),
                 })
    st.download_button("Download district table (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="bangkok_districts.csv", mime="text/csv")

st.divider()
st.caption(
    "**Sources:** population — Wikipedia list of Bangkok districts · tax — BMA collection by district · "
    "bus routes & stops — transitbangkok.com / GTFS · CCTV snapshots — BMA cameras, vehicle livery from "
    "the project's YOLO + colour classifier · weather — Open-Meteo historical API · housing — sansiri.com.  \n"
    "**Method note:** there are no district boundary polygons in the data, so bus stops and housing "
    "projects are assigned to the nearest district centroid. Stops farther than 1.2× the gap to the "
    "neighbouring centroid are treated as outside Bangkok. District figures for stops and projects are approximate."
)
