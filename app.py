"""Flood Damage and Casualty Pattern Mining: Interactive Risk Dashboard
Bunawan Brook, Agusan del Sur  |  run with:  streamlit run app.py
"""
import io

import pandas as pd
import plotly.express as px
import streamlit as st

import mining as mn
from data import BB_CENTER, REQUIRED_COLUMNS, finalize, generate_sample_data, load_purok_coords

SEV_ORDER = ["Low", "Moderate", "High"]
SEV_COLORS = {"Low": "#4f8f86", "Moderate": "#d6a23a", "High": "#b3392d"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PRIORITY_COLORS = {"High": "#b3392d", "Medium": "#d6a23a", "Low": "#4f8f86"}

st.set_page_config(page_title="Bunawan Brook Flood Risk Dashboard", page_icon="🌊", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem;}
      h1 {font-size: 1.9rem !important; letter-spacing: -0.01em;}
      div[data-testid="stMetric"] {background: #e8eef0; padding: 0.7rem 0.9rem; border-radius: 6px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data loading
@st.cache_data
def load_sample():
    raw = generate_sample_data()
    return raw, finalize(raw)


def load_upload(file):
    raw = pd.read_csv(file)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        st.sidebar.error("Missing columns: " + ", ".join(missing))
        return None, None
    return raw, finalize(raw)


PUROK_XY = load_purok_coords()


def purok_map(table, color, size, title, color_map=None, scale=None):
    """Bubble map of puroks around the Bunawan Brook centre point."""
    m = table.merge(PUROK_XY, left_on="Purok", right_on="purok", how="left")
    m["lat"] = m["lat"].fillna(BB_CENTER[0])
    m["lon"] = m["lon"].fillna(BB_CENTER[1])
    new = hasattr(px, "scatter_map")
    fn = px.scatter_map if new else px.scatter_mapbox
    fig = fn(m, lat="lat", lon="lon", color=color, size=size, size_max=30, hover_name="Purok",
             color_discrete_map=color_map, color_continuous_scale=scale, zoom=14,
             center={"lat": BB_CENTER[0], "lon": BB_CENTER[1]}, title=title)
    fig.update_layout(**({"map_style": "open-street-map"} if new else {"mapbox_style": "open-street-map"}))
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=430)
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Data and filters")
source = st.sidebar.radio("Data source", ["Sample data (simulated)", "Upload CSV"])
raw, full = load_sample()
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with the required columns", type="csv")
    if up is not None:
        r2, f2 = load_upload(up)
        if f2 is not None:
            raw, full = r2, f2
st.sidebar.download_button("Download CSV template (sample rows)", raw[REQUIRED_COLUMNS].to_csv(index=False),
                           file_name="flood_events_template.csv", mime="text/csv")
if source == "Sample data (simulated)":
    st.sidebar.caption("Values are simulated for the proposal. Do not cite them as official statistics.")

y_min, y_max = int(full["year"].min()), int(full["year"].max())
years = st.sidebar.slider("Year range", y_min, y_max, (y_min, y_max)) if y_min < y_max else (y_min, y_max)
causes = st.sidebar.multiselect("Flood cause", sorted(full["cause"].unique()), default=sorted(full["cause"].unique()))
puroks = st.sidebar.multiselect("Purok", sorted(full["purok"].unique()), default=sorted(full["purok"].unique()))
sevs = st.sidebar.multiselect("Severity", SEV_ORDER, default=SEV_ORDER)

st.sidebar.header("Mining settings")
features = st.sidebar.multiselect("Clustering features", mn.DEFAULT_FEATURES + ["damage_index", "persons_affected", "rainfall_mm"],
                                  default=mn.DEFAULT_FEATURES)
k = st.sidebar.slider("Number of clusters (k)", 2, 6, 3)
algos = ["Apriori (built-in)"] + (["FP-Growth (mlxtend)"] if mn.HAS_MLXTEND else [])
algo = st.sidebar.selectbox("Rule algorithm", algos)
min_sup = st.sidebar.slider("Minimum support", 0.05, 0.50, 0.10, 0.01)
min_conf = st.sidebar.slider("Minimum confidence", 0.40, 1.00, 0.60, 0.05)
min_lift = st.sidebar.slider("Minimum lift", 1.0, 3.0, 1.1, 0.1)
max_len = st.sidebar.slider("Maximum conditions + outcome", 2, 4, 3)

df = full[(full["year"].between(*years)) & (full["cause"].isin(causes))
          & (full["purok"].isin(puroks)) & (full["severity"].isin(sevs))].reset_index(drop=True)

# ------------------------------------------------------------------ header
st.title("Flood Risk Dashboard: Bunawan Brook, Agusan del Sur")
st.caption("Clustering and association rule mining of flood damage and casualty records.")

if df.empty:
    st.warning("No events match the current filters. Widen the year range or select more categories.")
    st.stop()

c = st.columns(5)
c[0].metric("Flood events", f"{len(df):,}")
c[1].metric("Persons affected", f"{int(df['persons_affected'].sum()):,}")
c[2].metric("Houses damaged", f"{int(df['houses_damaged'].sum()):,}")
c[3].metric("Damage (PHP M)", f"{df['damage_php_m'].sum():,.1f}")
c[4].metric("Dead / injured / missing",
            f"{int(df['dead'].sum())} / {int(df['injured'].sum())} / {int(df['missing'].sum())}")

# ------------------------------------------------------------------ mining (shared by tabs)
can_mine = len(df) >= max(k + 1, 8) and len(features) >= 2
km = hc = profile = rules = None
labels = None
if can_mine:
    km = mn.run_kmeans(df, features, k)
    hc = mn.run_hierarchical(km["X"], k, km["raw_labels"])
    labels = km["labels"]
    profile = mn.cluster_profile(df, labels, features, km["names"])
    T = mn.to_transactions(df, labels)
    itemsets = mn.mine_itemsets(T, min_sup, algo, max_len)
    outcome_items = [col for col in T.columns if col.startswith(mn.OUTCOME_PREFIXES)]
else:
    outcome_items = []

tabs = st.tabs(["Data Exploration", "Data Mining", "Interactive Visualization",
                "Interpretation and Insights", "Decision Support", "Reporting"])

# ------------------------------------------------------------------ module 1
with tabs[0]:
    st.subheader("Data exploration")
    key_cols = REQUIRED_COLUMNS[1:]
    completeness = 1 - float(df[key_cols].isna().mean().mean())
    st.progress(completeness)
    st.caption(f"Completeness of key fields: {completeness:.1%} across {len(df)} filtered events.")
    left, right = st.columns([3, 2])
    show_cols = ["event_id", "event_date", "cause", "purok", "depth_m", "duration_days", "rainfall_mm",
                 "persons_displaced", "houses_damaged", "damage_php_m", "dead", "injured", "missing",
                 "onset", "damage_index", "severity"]
    left.dataframe(df[show_cols], use_container_width=True, height=380)
    right.markdown("**Summary statistics**")
    right.dataframe(df[["depth_m", "duration_days", "rainfall_mm", "persons_displaced", "houses_damaged",
                        "damage_php_m", "casualties"]].describe().T.round(2)[["mean", "std", "min", "max"]],
                    use_container_width=True)
    sev_counts = df["severity"].value_counts().reindex(SEV_ORDER).fillna(0).astype(int)
    right.markdown("**Events by severity:** " + ", ".join(f"{s} {n}" for s, n in sev_counts.items()))

# ------------------------------------------------------------------ module 2
with tabs[1]:
    st.subheader("Data mining")
    if not can_mine:
        st.info("Mining needs at least 8 events (and more events than k), plus two or more features. "
                "Widen the filters or reduce k.")
    else:
        st.markdown("##### K-Means severity clusters")
        m = st.columns(4)
        m[0].metric("Silhouette (higher is better)", f"{km['silhouette']:.2f}")
        m[1].metric("Davies-Bouldin (lower is better)", f"{km['davies_bouldin']:.2f}")
        m[2].metric("Hierarchical silhouette", f"{hc['silhouette']:.2f}")
        m[3].metric("Agreement with K-Means (ARI)", f"{hc['agreement_ari']:.2f}")

        scan = mn.k_scan(df, features)
        e1, e2 = st.columns(2)
        f1 = px.line(scan, x="k", y="inertia", markers=True, title="Elbow: inertia by k")
        f2 = px.line(scan, x="k", y="silhouette", markers=True, title="Silhouette by k")
        for f in (f1, f2):
            f.update_traces(line_color="#1d5f7a")
        e1.plotly_chart(f1, use_container_width=True)
        e2.plotly_chart(f2, use_container_width=True)

        ax1, ax2 = st.columns(2)
        xcol = ax1.selectbox("X axis", features, index=0)
        ycol = ax2.selectbox("Y axis", features, index=min(4, len(features) - 1))
        plot_df = df.assign(Cluster=labels)
        fig = px.scatter(plot_df, x=xcol, y=ycol, color="Cluster", category_orders={"Cluster": km["names"]},
                         color_discrete_sequence=["#4f8f86", "#d6a23a", "#b3392d", "#6a4c93", "#1d5f7a", "#8c564b"],
                         hover_data=["event_id", "cause", "purok", "severity"], title="Event clusters")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Cluster profiles (mean values)**")
        st.dataframe(profile, use_container_width=True)

        st.markdown("##### Association rules")
        default_targets = [o for o in outcome_items if o in ("Severity=High", "Casualties=Some")]
        targets = st.multiselect("Outcomes to explain", outcome_items, default=default_targets)
        rules = mn.build_rules(itemsets, targets, min_conf, min_lift)
        st.caption(f"{len(itemsets)} frequent itemsets, {len(rules)} rules at support {min_sup:.2f}, "
                   f"confidence {min_conf:.0%}, lift {min_lift:.1f}. Rules show co-occurrence, not cause.")
        if rules.empty:
            st.info("No rules meet these thresholds. Lower the support, confidence, or lift in the sidebar.")
        else:
            st.dataframe(rules, use_container_width=True, height=320)
            fr = px.scatter(rules, x="Support", y="Confidence", color="Lift", size="Lift",
                            color_continuous_scale="Blues", hover_data=["Conditions (if)", "Outcome (then)"],
                            title="Rule quality: support vs confidence")
            st.plotly_chart(fr, use_container_width=True)

# ------------------------------------------------------------------ module 3
with tabs[2]:
    st.subheader("Interactive visualization")
    tl = px.scatter(df, x="event_date", y="damage_index", color="severity", size="persons_displaced",
                    category_orders={"severity": SEV_ORDER}, color_discrete_map=SEV_COLORS,
                    hover_data=["event_id", "cause", "purok", "depth_m", "casualties"],
                    title="Flood timeline (bubble size = persons displaced)")
    st.plotly_chart(tl, use_container_width=True)

    a, b = st.columns(2)
    yearly = df.groupby(["year", "cause"]).size().reset_index(name="Events")
    a.plotly_chart(px.bar(yearly, x="year", y="Events", color="cause", title="Events per year by cause",
                          color_discrete_sequence=["#1d5f7a", "#4f8f86", "#b3392d", "#d6a23a"]),
                   use_container_width=True)
    monthly = df.groupby(["month_name", "severity"]).size().reset_index(name="Events")
    b.plotly_chart(px.bar(monthly, x="month_name", y="Events", color="severity", title="Seasonality: events by month",
                          category_orders={"month_name": MONTHS, "severity": SEV_ORDER},
                          color_discrete_map=SEV_COLORS), use_container_width=True)

    d, e = st.columns(2)
    heat = df.pivot_table(index="purok", columns="cause", values="event_id", aggfunc="count", fill_value=0)
    d.plotly_chart(px.imshow(heat, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                             title="Events by purok and cause"), use_container_width=True)
    e.plotly_chart(px.scatter(df, x="depth_m", y="damage_php_m", color="onset", trendline=None,
                              hover_data=["event_id", "cause"], title="Flood depth vs damage (PHP M)",
                              color_discrete_map={"Day": "#d6a23a", "Night": "#1d5f7a"}),
                   use_container_width=True)

    st.markdown("##### Where floods concentrate")
    pm = (df.groupby("purok").agg(Events=("event_id", "count"), **{"Avg damage index": ("damage_index", "mean")})
          .round(1).reset_index().rename(columns={"purok": "Purok"}))
    st.plotly_chart(purok_map(pm, "Avg damage index", "Events", "Events and average damage by purok",
                              scale="Reds"), use_container_width=True)
    st.caption(f"Map centre: {BB_CENTER[0]}\u00b0 N, {BB_CENTER[1]}\u00b0 E. Purok positions are placeholders "
               "until you edit puroks.csv with real coordinates.")

# ------------------------------------------------------------------ module 4
with tabs[3]:
    st.subheader("Interpretation and insights")
    st.caption("Generated automatically from the filtered events.")
    box = {"info": st.info, "warning": st.warning, "error": st.error, "success": st.success}
    for level, title, text in mn.build_insights(df):
        box[level](f"**{title}.** {text}")
    if rules is not None and len(rules):
        top = rules.head(3)
        st.markdown("**Strongest co-occurrence patterns**")
        for _, r in top.iterrows():
            st.markdown(f"- If **{r['Conditions (if)']}**, then **{r['Outcome (then)']}** "
                        f"(confidence {r['Confidence']:.0%}, lift {r['Lift']}).")

# ------------------------------------------------------------------ module 5
with tabs[4]:
    st.subheader("Decision support: flood risk watchlist")
    w1, w2, w3 = st.columns(3)
    window = w1.slider("Look-back window (years)", 1, 10, 3)
    hi_cut = w2.slider("High priority at score of", 40, 90, 60)
    md_cut = w3.slider("Medium priority at score of", 10, 60, 30)
    watch, window_label = mn.build_watchlist(df, window, hi_cut, min(md_cut, hi_cut - 1))
    st.caption(f"Scored on events in {window_label}: frequency 20%, high-severity events 30%, "
               "casualties 25%, damage index 25%.")

    styler = watch.style.format({"Risk score": "{:.1f}", "Avg damage index": "{:.1f}"})
    paint = lambda v: (f"background-color: {PRIORITY_COLORS[v]}; color: white; font-weight: 600"
                       if v in PRIORITY_COLORS else "")
    styler = (styler.map if hasattr(styler, "map") else styler.applymap)(paint, subset=["Priority"])
    st.dataframe(styler, use_container_width=True, hide_index=True)

    st.plotly_chart(px.bar(watch.sort_values("Risk score"), x="Risk score", y="Purok", color="Priority",
                           orientation="h", color_discrete_map=PRIORITY_COLORS, title="Risk score by purok"),
                    use_container_width=True)
    wm = watch.assign(Size=watch["Events"] + 1)
    st.plotly_chart(purok_map(wm, "Priority", "Size", "Watchlist priority by purok",
                              color_map=PRIORITY_COLORS), use_container_width=True)
    if rules is not None and len(rules):
        sev_rules = rules[rules["Outcome (then)"] == "Severity=High"].head(3)
        if len(sev_rules):
            st.markdown("**Warning conditions to watch for** (from high-severity rules)")
            for _, r in sev_rules.iterrows():
                st.markdown(f"- {r['Conditions (if)']} (confidence {r['Confidence']:.0%}, lift {r['Lift']})")
    st.caption("Flags are decision aids. Validate with MDRRMO field assessment before acting.")

# ------------------------------------------------------------------ module 6
with tabs[5]:
    st.subheader("Reporting")
    cluster_counts = labels.value_counts().reindex(km["names"]).dropna().astype(int).to_dict() if can_mine else None
    brief = mn.executive_brief(df, watch, window_label, rules, cluster_counts)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Events", index=False)
        mn.annual_summary(df).to_excel(xw, sheet_name="Annual summary", index=False)
        watch.to_excel(xw, sheet_name="Watchlist", index=False)
        if profile is not None:
            profile.to_excel(xw, sheet_name="Clusters")
        if rules is not None and len(rules):
            rules.replace(float("inf"), "inf").to_excel(xw, sheet_name="Rules", index=False)

    d1, d2, d3 = st.columns(3)
    d1.download_button("Download filtered events (CSV)", df.to_csv(index=False),
                       file_name="flood_events_filtered.csv", mime="text/csv")
    d2.download_button("Download full workbook (Excel)", buf.getvalue(), file_name="flood_risk_workbook.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d3.download_button("Download executive brief (Markdown)", brief, file_name="executive_risk_brief.md",
                       mime="text/markdown")
    st.markdown("---")
    st.markdown(brief)
