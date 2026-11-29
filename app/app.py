import os, sys
from pathlib import Path
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import networkx as nx
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report import build_report, supplier_matrix, shares_hhi

st.set_page_config(page_title="Defence Intelligence and Analytics", layout="wide")


def find_data():
    cands = []
    if os.environ.get("DEFENCE_DATA"):
        cands.append(Path(os.environ["DEFENCE_DATA"]))
    cands += [HERE.parent / "data" / "processed", HERE / "data" / "processed", HERE / "data"]
    for p in cands:
        if (p / "fact_milex.csv").exists():
            return p
    st.error("Data folder not found. Put the processed CSVs in data/processed next to the app folder.")
    st.stop()


DATA = find_data()


@st.cache_data
def load(name):
    p = DATA / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def make_pdf(path):
    return build_report(path)


def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


milex, dim = load("fact_milex.csv"), load("dim_country.csv")
arms, fc = load("fact_arms_transfers.csv"), load("fact_forecast.csv")
peers, cl = load("fact_forecast_peers.csv"), load("fact_clusters.csv")
an, imp_fc = load("fact_anomalies.csv"), load("fact_forecast_imports.csv")

NAME = dim.set_index("iso3").name.to_dict()
HIST = set(dim[dim.is_historical == 1].iso3)
milex["country"] = milex.iso3.map(NAME)
V = "milex_constant_2024_usd_m"
UNK = "unknown supplier(s)"
REC = {"IND": "India", "PAK": "Pakistan", "CHN": "China"}
RCOL = {"IND": "#e8590c", "PAK": "#2b8a3e", "CHN": "#c92a2a"}

st.title("India Defence Intelligence and Strategic Analytics")
st.caption("Public data: SIPRI Military Expenditure and Arms Transfers databases, World Bank. The latest year is provisional. "
           "Forecasts and anomaly flags are statistical, not predictions or proof of events.")

with st.sidebar:
    st.header("Report")
    try:
        st.download_button("Download India summary (PDF)", data=make_pdf(str(DATA)),
                           file_name="india_defence_summary.pdf", mime="application/pdf")
    except Exception as e:
        st.warning(f"PDF unavailable: {e}")
    st.markdown("---")
    st.caption("SIPRI data is for non-commercial use with attribution (see SIPRI terms).")

t1, t2, t3, t4, t5 = st.tabs(["Spending", "Arms imports", "Arms-transfer network", "Forecasts", "Clusters and anomalies"])

# ------------------------------------------------------------------ 1. Spending
with t1:
    ind = milex[milex.iso3 == "IND"].set_index("year")
    lastv = int(ind[V].dropna().index.max())
    cur = milex[(milex.year == lastv) & ~milex.iso3.isin(HIST)].dropna(subset=[V])
    rank = int((cur[V] > ind.loc[lastv, V]).sum() + 1)
    cagr = ((ind.loc[lastv, V] / ind.loc[1990, V]) ** (1 / (lastv - 1990)) - 1) * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"India spending {lastv} (US$ bn, constant 2024)", f"{ind.loc[lastv, V] / 1000:,.1f}")
    c2.metric("Share of GDP", f"{ind.loc[lastv, 'milex_pct_gdp']:.2f}%")
    c3.metric("Global rank", f"#{rank}")
    c4.metric(f"Real CAGR 1990-{lastv}", f"{cagr:.2f}%")

    options = sorted(milex.country.dropna().unique())
    default = [c for c in ["India", "China", "Pakistan", "United States"] if c in options]
    pick = st.multiselect("Countries", options, default=default)
    metric = st.radio("Measure", ["Constant 2024 US$ bn", "Share of GDP (%)", "Share of government spending (%)",
                                  "Indexed (first year = 100)"], horizontal=True)
    yr = st.slider("Years", 1960, lastv, (1990, lastv), key="sp_years")
    sel = milex[milex.country.isin(pick) & milex.year.between(*yr)].copy()
    if metric == "Constant 2024 US$ bn":
        sel["y"] = sel[V] / 1000; ylab = "US$ bn (constant 2024)"
    elif metric == "Share of GDP (%)":
        sel["y"] = sel.milex_pct_gdp; ylab = "% of GDP"
    elif metric == "Share of government spending (%)":
        sel["y"] = sel.milex_pct_govt; ylab = "% of government spending"
    else:
        sel["y"] = sel[V]
        sel = sel.dropna(subset=["y"]).sort_values("year")
        sel["y"] = sel.y / sel.groupby("country").y.transform("first") * 100
        ylab = "Index (first year = 100)"
    sel = sel.dropna(subset=["y"]).sort_values(["country", "year"])
    fig = px.line(sel, x="year", y="y", color="country", template="plotly_white")
    fig.update_layout(yaxis_title=ylab, hovermode="x unified", legend=dict(orientation="h", y=-0.2))
    show(fig)

# ------------------------------------------------------------------ 2. Arms imports
with t2:
    st.subheader("Supplier concentration (HHI, 5-year windows)")
    H = pd.DataFrame({n: shares_hhi(supplier_matrix(arms, i))[0] for i, n in REC.items()})
    H = H[H.index >= 1965]
    fig = go.Figure()
    for i, n in REC.items():
        fig.add_scatter(x=H.index, y=H[n], mode="lines", name=n, line=dict(color=RCOL[i], width=3))
    fig.add_hline(y=2500, line_dash="dot", line_color="grey", annotation_text="HHI 2,500")
    fig.update_layout(template="plotly_white", yaxis_title="HHI (10,000 = one supplier)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    show(fig)
    st.caption("HHI above 2,500 is usually called highly concentrated. China's imports are small, so its shares swing with single deliveries.")

    st.subheader("Who supplies each country")
    pick_r = st.selectbox("Recipient", list(REC.values()), key="rec_pick")
    iso = [k for k, v in REC.items() if v == pick_r][0]
    m = supplier_matrix(arms, iso)
    hh, sh = shares_hhi(m)
    yl = int(hh.dropna().index.max())
    k1, k2, k3 = st.columns(3)
    k1.metric(f"HHI, window {yl - 4}-{yl}", f"{hh.loc[yl]:,.0f}")
    k2.metric("Largest supplier", sh.loc[yl].idxmax())
    k3.metric("Its share of imports", f"{sh.loc[yl].max():.1f}%")
    top = m.sum().nlargest(6).index.tolist()
    s2 = sh[top].copy()
    s2["Other"] = sh.drop(columns=top).sum(axis=1)
    s2 = s2[s2.index >= 1965]
    long = s2.reset_index().melt(id_vars="year", var_name="Supplier", value_name="Share (%)")
    fig = px.area(long, x="year", y="Share (%)", color="Supplier", template="plotly_white")
    fig.update_layout(title=f"{pick_r}: supplier share of arms imports (5-year windows, SIPRI TIV)",
                      legend=dict(orientation="h", y=-0.25))
    show(fig)

# ------------------------------------------------------------------ 3. Network
with t3:
    st.subheader("Arms-transfer network (recipients: India, Pakistan, China)")
    st.caption("Only deliveries to these three recipients are in the data. Line width is total SIPRI TIV delivered in the chosen years. "
               "China appears twice: as a supplier (left) and as a recipient (right).")
    ymax = int(arms.year.max())
    yr0, yr1 = st.slider("Delivery years", 1950, ymax, (2016, ymax), key="net_years")
    min_tiv = st.slider("Hide links below (total TIV m in window)", 0, 500, 50, step=10)
    a = arms[arms.year.between(yr0, yr1) & (arms.supplier_name != UNK)]
    e = a.groupby(["supplier_name", "recipient_iso3"], as_index=False).tiv_m.sum()
    e = e[(e.tiv_m > 0) & (e.tiv_m >= min_tiv)]
    if e.empty:
        st.warning("No links in this window. Lower the threshold or widen the years.")
    else:
        G = nx.DiGraph()
        for r in e.itertuples():
            G.add_edge("S:" + r.supplier_name, "R:" + r.recipient_iso3, weight=float(r.tiv_m))
        sup = sorted([n for n in G if n.startswith("S:")], key=lambda n: -G.out_degree(n, weight="weight"))
        rec = [f"R:{i}" for i in REC if f"R:{i}" in G]
        pos = {n: (0.0, 1 - i / max(len(sup) - 1, 1)) for i, n in enumerate(sup)}
        pos.update({n: (1.0, 0.8 - 0.6 * i / max(len(rec) - 1, 1)) for i, n in enumerate(rec)})
        wmax = float(e.tiv_m.max())
        fig = go.Figure()
        for u, v, d in G.edges(data=True):
            (x0, y0), (x1, y1) = pos[u], pos[v]
            w = d["weight"]
            tip = f"{u[2:]} to {REC[v[2:]]}: {w:,.0f} TIV m"
            fig.add_trace(go.Scatter(x=[x0, (x0 + x1) / 2, x1], y=[y0, (y0 + y1) / 2, y1], mode="lines+markers",
                                     line=dict(width=1 + 14 * w / wmax, color=RCOL[v[2:]]), opacity=0.45,
                                     marker=dict(size=[0, 9, 0]), hoverinfo="text", text=[tip] * 3, showlegend=False))
        out_w = [G.out_degree(n, weight="weight") for n in sup]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in sup], y=[pos[n][1] for n in sup], mode="markers+text",
                                 text=[n[2:] for n in sup], textposition="middle left",
                                 marker=dict(size=[8 + 22 * w / max(out_w) for w in out_w], color="#495057"),
                                 hovertext=[f"{n[2:]}: {w:,.0f} TIV m delivered" for n, w in zip(sup, out_w)],
                                 hoverinfo="text", showlegend=False))
        in_w = [G.in_degree(n, weight="weight") for n in rec]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in rec], y=[pos[n][1] for n in rec], mode="markers+text",
                                 text=[REC[n[2:]] for n in rec], textposition="middle right",
                                 marker=dict(size=[18 + 22 * w / max(in_w) for w in in_w], color=[RCOL[n[2:]] for n in rec]),
                                 hovertext=[f"{REC[n[2:]]}: {w:,.0f} TIV m received" for n, w in zip(rec, in_w)],
                                 hoverinfo="text", showlegend=False))
        fig.update_xaxes(visible=False, range=[-0.55, 1.5]); fig.update_yaxes(visible=False)
        fig.update_layout(template="plotly_white", height=max(520, 26 * len(sup)), margin=dict(l=10, r=10, t=10, b=10))
        show(fig)

        cols = st.columns(len(REC))
        for c, (i, n) in zip(cols, REC.items()):
            s = a[a.recipient_iso3 == i].groupby("supplier_name").tiv_m.sum()
            s = s[s > 0]
            if s.empty:
                c.metric(n, "no deliveries")
                continue
            c.metric(f"{n}: total TIV m", f"{s.sum():,.0f}",
                     f"HHI {((s / s.sum() * 100) ** 2).sum():,.0f} | top: {s.idxmax()} {s.max() / s.sum() * 100:.0f}%",
                     delta_color="off")
        t = e.assign(recipient=e.recipient_iso3.map(REC)).sort_values("tiv_m", ascending=False).head(15)
        st.dataframe(t[["supplier_name", "recipient", "tiv_m"]].rename(
            columns={"supplier_name": "Supplier", "recipient": "Recipient", "tiv_m": "TIV m"}).round(0), hide_index=True)

# ------------------------------------------------------------------ 4. Forecasts
with t4:
    st.subheader("India: military spending to 2030")
    f = fc.pivot(index="year", columns="series", values="value_usd_m") / 1000
    h = milex[milex.iso3 == "IND"].set_index("year")[V].dropna() / 1000
    h = h[h.index >= 1990]
    show_s = st.multiselect("Scenarios", ["low", "base", "high"], default=["low", "base", "high"])
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h.values, mode="lines", name="History (SIPRI)", line=dict(color="black", width=3))
    fig.add_scatter(x=f.index, y=f.stat_p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f.index, y=f.stat_p10, mode="lines", fill="tonexty", fillcolor="rgba(232,89,12,0.18)",
                    line=dict(width=0), name="Statistical 80% range")
    fig.add_scatter(x=f.index, y=f.stat_base, mode="lines", name="Statistical base", line=dict(color="#e8590c", width=3))
    for s_, c_ in (("low", "#2b8a3e"), ("base", "#1971c2"), ("high", "#c92a2a")):
        if s_ in show_s:
            fig.add_scatter(x=f.index, y=f["scen_" + s_], mode="lines", name="Scenario: " + s_, line=dict(color=c_, dash="dash"))
    fig.add_vline(x=int(h.index.max()), line_dash="dot", line_color="grey", annotation_text="forecast start (provisional)")
    fig.update_layout(template="plotly_white", yaxis_title="US$ bn (constant 2024)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    show(fig)
    st.caption("The statistical range continues past patterns, and its starting point is the provisional latest year. "
               "Scenarios are illustrative assumptions typed into the forecast step (GDP growth and a military share of GDP in 2030), "
               "not official projections.")
    st.dataframe(f.round(1).reset_index(), hide_index=True)

    st.subheader("Peers: best backtested model per country")
    pc = st.selectbox("Country", list(peers.country.unique()), key="peer_pick")
    pf = peers[peers.country == pc].pivot(index="year", columns="series", values="value_usd_m") / 1000
    iso_p = peers[peers.country == pc].iso3.iloc[0]
    hp = milex[milex.iso3 == iso_p].set_index("year")[V].dropna() / 1000
    hp = hp[hp.index >= 2000]
    fig = go.Figure()
    fig.add_scatter(x=hp.index, y=hp.values, mode="lines", name="History", line=dict(color="black", width=3))
    fig.add_scatter(x=pf.index, y=pf.p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=pf.index, y=pf.p10, mode="lines", fill="tonexty", fillcolor="rgba(25,113,194,0.18)",
                    line=dict(width=0), name="80% range")
    fig.add_scatter(x=pf.index, y=pf.base, mode="lines", name="Forecast", line=dict(color="#1971c2", width=3, dash="dash"))
    fig.update_layout(template="plotly_white", yaxis_title="US$ bn (constant 2024)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2))
    show(fig)
    last_y = int(peers.year.max())
    summ = peers[peers.year == last_y].pivot_table(index="country", columns="series", values="value_usd_m") / 1000
    if "model" in peers.columns:
        summ["model"] = peers.drop_duplicates("country").set_index("country").model
    st.dataframe(summ.round(1).reset_index().rename(columns={"p10": f"{last_y} P10", "base": f"{last_y} base", "p90": f"{last_y} P90"}),
                 hide_index=True)

    if imp_fc is not None:
        st.subheader("India: arms imports, next five years (total SIPRI TIV)")
        r = imp_fc.iloc[0]
        ai = arms[arms.recipient_iso3 == "IND"]
        ly = int(ai.year.max())
        prev5 = ai[ai.year > ly - 5].tiv_m.sum()
        i1, i2, i3, i4 = st.columns(4)
        i1.metric(f"P10, {r.window}", f"{r.p10_total_tiv_m:,.0f}")
        i2.metric("Base", f"{r.base_total_tiv_m:,.0f}")
        i3.metric("P90", f"{r.p90_total_tiv_m:,.0f}")
        i4.metric(f"Previous 5 years ({ly - 4}-{ly})", f"{prev5:,.0f}")
        st.caption("Deliveries are lumpy and the backtest error for this series was about 36%, so read it as a wide range. "
                   "It cannot see contracts signed but not yet delivered.")

# ------------------------------------------------------------------ 5. Clusters and anomalies
with t5:
    st.subheader("Country clusters (2021-2025 defence profile)")
    F = pd.DataFrame({"log_milex": np.log(cl.milex_bn), "log_pct_gdp": np.log1p(cl.pct_gdp),
                      "log_imports": np.log1p(cl.imports_tiv_m), "log_exports": np.log1p(cl.exports_tiv_m),
                      "growth": cl["growth_%/yr"] / 100})
    F = F.clip(F.quantile(0.025), F.quantile(0.975), axis=1)
    P = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(F))
    pl = cl.assign(PC1=P[:, 0], PC2=P[:, 1], cluster_label="Cluster " + cl.cluster.astype(str))
    pl["label"] = pl.iso3.map({"IND": "India", "CHN": "China", "PAK": "Pakistan", "USA": "United States"}).fillna("")
    fig = px.scatter(pl, x="PC1", y="PC2", color="cluster_label", text="label", hover_name="name",
                     hover_data={"milex_bn": ":.1f", "pct_gdp": ":.2f", "PC1": False, "PC2": False, "label": False, "cluster_label": False},
                     template="plotly_white", category_orders={"cluster_label": sorted(pl.cluster_label.unique())})
    fig.update_traces(textposition="top center", marker=dict(size=9))
    show(fig)
    st.caption("The cluster structure is weak (silhouette about 0.25): the map shows a spending-scale gradient with a few recognisable groups. "
               "Missing import and export figures were treated as zero.")
    prof = cl.groupby("cluster").agg(countries=("name", "size"), median_milex_bn=("milex_bn", "median"),
                                     median_pct_gdp=("pct_gdp", "median"), median_imports_tiv_m=("imports_tiv_m", "median"),
                                     median_exports_tiv_m=("exports_tiv_m", "median"),
                                     median_growth_pct=("growth_%/yr", "median")).round(2)
    st.dataframe(prof.reset_index(), hide_index=True)
    cc = st.selectbox("Show members of cluster", sorted(cl.cluster.unique()), key="cl_pick")
    st.write(", ".join(cl[cl.cluster == cc].sort_values("milex_bn", ascending=False).name))

    st.subheader("Spending anomalies")
    st.caption("Flags mark unusual year-on-year moves for investigation. They do not say why, and they can reflect data breaks or redenominations.")
    an["growth_pct"] = (np.exp(an.growth) - 1) * 100
    mode = st.radio("Flags from", ["Both methods", "Isolation Forest", "Robust z-score"], horizontal=True)
    flag = {"Both methods": an.both == 1, "Isolation Forest": an.flag_if == 1, "Robust z-score": an.flag_z == 1}[mode]
    ya, yb = int(an.year.min()), int(an.year.max())
    yr_a = st.slider("Years", ya, yb, (ya, yb), key="an_years")
    cs = st.multiselect("Countries (blank = all)", sorted(an.name.unique()))
    sel = an[flag & an.year.between(*yr_a)]
    if cs:
        sel = sel[sel.name.isin(cs)]
    ind_fl = an[(an.iso3 == "IND") & ((an.flag_if == 1) | (an.flag_z == 1))].year.tolist()
    st.caption("India flagged years (either method): " + (", ".join(map(str, ind_fl)) if ind_fl else "none"))
    c1, c2 = st.columns([2, 1])
    with c1:
        tb = sel.sort_values("if_score", ascending=False)[["name", "year", "growth_pct", "d_pct", "robust_z", "if_score"]]
        st.dataframe(tb.rename(columns={"name": "Country", "year": "Year", "growth_pct": "Real growth %",
                                        "d_pct": "Change in % of GDP (pp)", "robust_z": "Robust z", "if_score": "IF score"}).round(2),
                     hide_index=True)
    with c2:
        by = sel.groupby("year").size().reset_index(name="flags")
        fig = px.bar(by, x="year", y="flags", template="plotly_white", title="Flags per year")
        show(fig)
