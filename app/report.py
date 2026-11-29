"""PDF summary for India, built from the processed CSVs. Also importable by the Streamlit app."""
from pathlib import Path
from io import BytesIO
import datetime as dt
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle

PEERS = {"IND": "India", "CHN": "China", "PAK": "Pakistan", "USA": "United States"}
COL = {"IND": "#e8590c", "CHN": "#c92a2a", "PAK": "#2b8a3e", "USA": "#1971c2"}
UNK = "unknown supplier(s)"
V = "milex_constant_2024_usd_m"


def supplier_matrix(arms, iso):
    k = arms[(arms.recipient_iso3 == iso) & (arms.supplier_name != UNK)]
    return k.pivot_table(index="year", columns="supplier_name", values="tiv_m", aggfunc="sum").fillna(0)


def shares_hhi(m):
    r = m.rolling(5, min_periods=5).sum().dropna(how="all")
    tot = r.sum(axis=1).replace(0, np.nan)
    sh = r.div(tot, axis=0) * 100
    return (sh ** 2).sum(axis=1).where(tot.notna()), sh


def _img(fig, width_cm):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    w, h = ImageReader(buf).getSize()
    buf.seek(0)
    return Image(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def build_report(data_dir):
    d = Path(data_dir)
    milex = pd.read_csv(d / "fact_milex.csv")
    dim = pd.read_csv(d / "dim_country.csv")
    arms = pd.read_csv(d / "fact_arms_transfers.csv")
    fc = pd.read_csv(d / "fact_forecast.csv")
    hist = set(dim[dim.is_historical == 1].iso3)

    ind = milex[milex.iso3 == "IND"].set_index("year")
    last = int(ind[V].dropna().index.max())
    v_last = float(ind.loc[last, V]); pct = float(ind.loc[last, "milex_pct_gdp"])
    cur = milex[(milex.year == last) & ~milex.iso3.isin(hist)].dropna(subset=[V])
    rank = int((cur[V] > v_last).sum() + 1)
    cagr = ((v_last / float(ind.loc[1990, V])) ** (1 / (last - 1990)) - 1) * 100

    # chart 1: peers indexed to 1990 = 100 (log scale)
    p = milex[milex.iso3.isin(PEERS) & (milex.year >= 1990)].pivot(index="year", columns="iso3", values=V)
    idx = p / p.loc[1990] * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k in PEERS:
        ax.plot(idx.index, idx[k], color=COL[k], lw=2.2, label=PEERS[k])
    ax.set_yscale("log"); ax.set_ylabel("Index, 1990 = 100 (log scale)")
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8); ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    img1 = _img(fig, 16.5)

    # chart 2: India forecast
    f = fc.pivot(index="year", columns="series", values="value_usd_m") / 1000
    h = ind[V].loc[1990:] / 1000
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(h.index, h.values, color="black", lw=2.2, label="History (SIPRI)")
    ax.fill_between(f.index, f["stat_p10"], f["stat_p90"], color="#e8590c", alpha=0.18, label="Statistical 80% range")
    ax.plot(f.index, f["stat_base"], color="#e8590c", lw=2.2, label="Statistical base")
    for s, c in (("scen_low", "#2b8a3e"), ("scen_base", "#1971c2"), ("scen_high", "#c92a2a")):
        if s in f.columns:
            ax.plot(f.index, f[s], color=c, ls="--", lw=1.6, label=s.replace("scen_", "Scenario: "))
    ax.set_ylabel("US$ bn, constant 2024"); ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    img2 = _img(fig, 16.5)

    # chart 3: India supplier shares + HHI comparison
    m = supplier_matrix(arms, "IND"); hh, sh = shares_hhi(m)
    top = m.sum().nlargest(5).index.tolist()
    s2 = sh[top].copy(); s2["Other"] = sh.drop(columns=top).sum(axis=1); s2 = s2[s2.index >= 1965]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
    a1.stackplot(s2.index, s2.T.values, labels=list(s2.columns))
    a1.set_title("India: supplier share of imports (%)", fontsize=8)
    a1.legend(fontsize=6, loc="lower left", frameon=False)
    for iso, nm in (("IND", "India"), ("PAK", "Pakistan"), ("CHN", "China")):
        hx = shares_hhi(supplier_matrix(arms, iso))[0].dropna()
        hx = hx[hx.index >= 1965]
        a2.plot(hx.index, hx.values, color=COL[iso], lw=2, label=nm)
    a2.axhline(2500, ls=":", color="grey"); a2.set_title("Supplier concentration (HHI, 5-yr)", fontsize=8)
    a2.legend(fontsize=7, frameon=False); a2.grid(alpha=0.25)
    for a in (a1, a2):
        a.tick_params(labelsize=7); a.spines[["top", "right"]].set_visible(False)
    img3 = _img(fig, 16.5)

    hh_valid = hh.dropna(); yr = int(hh_valid.index[-1])
    top_name, top_share, latest_hhi = sh.loc[yr].idxmax(), float(sh.loc[yr].max()), float(hh_valid.iloc[-1])

    fy = int(f.index.max())
    lab = {"stat_p10": "Statistical P10", "stat_base": "Statistical base", "stat_p90": "Statistical P90",
           "scen_low": "Scenario: low", "scen_base": "Scenario: base", "scen_high": "Scenario: high"}
    rows = [["Series", f"{fy} (US$ bn)", f"CAGR {last}-{fy}"]]
    for k, nm in lab.items():
        if k in f.columns:
            val = float(f.loc[fy, k])
            g = ((val / (v_last / 1000)) ** (1 / (fy - last)) - 1) * 100
            rows.append([nm, f"{val:,.1f}", f"{g:.1f}%"])

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=18, spaceAfter=2)
    H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=3)
    B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    S = ParagraphStyle("s", parent=B, fontSize=7.5, textColor=colors.grey, leading=10)

    kpi = Table([["Military spending", "Share of GDP", "Global rank", f"Real CAGR 1990-{last}"],
                 [f"US$ {v_last / 1000:,.1f} bn", f"{pct:.2f}%", f"#{rank}", f"{cagr:.2f}%"]], colWidths=[4.2 * cm] * 4)
    kpi.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, 0), 8), ("TEXTCOLOR", (0, 0), (-1, 0), colors.grey),
                             ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("FONTSIZE", (0, 1), (-1, 1), 13),
                             ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#ced4da")),
                             ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8f9fa"))]))
    tbl = Table(rows, colWidths=[6 * cm, 4 * cm, 4 * cm])
    tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f3f5")), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                             ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#ced4da")), ("ALIGN", (1, 0), (-1, -1), "RIGHT")]))

    story = [
        Paragraph("India Defence Intelligence Summary", H1),
        Paragraph(f"Generated {dt.date.today():%d %b %Y} | Sources: SIPRI Military Expenditure and Arms Transfers databases, World Bank", S),
        Spacer(1, 6), kpi,
        Paragraph("Spending in context", H2),
        Paragraph(f"India's military expenditure was <b>US$ {v_last / 1000:,.1f} bn</b> in {last} (constant 2024 prices), "
                  f"<b>{pct:.2f}%</b> of GDP, ranking <b>#{rank}</b> among countries with SIPRI data. Real spending has grown "
                  f"{cagr:.1f}% a year since 1990.", B),
        img1,
        Paragraph("Forecast, 2026-2030", H2),
        Paragraph("The statistical range continues past patterns (ensemble of ARIMA and a log-linear trend, with an 80% range taken "
                  "from backtest errors). The scenarios are illustrative assumptions, not official projections.", B),
        img2, Spacer(1, 4), tbl,
        Paragraph("Arms-import supplier dependency", H2),
        Paragraph(f"Over {yr - 4}-{yr}, India's largest supplier was <b>{top_name}</b> ({top_share:.0f}% of imports by SIPRI TIV). "
                  f"The five-year Herfindahl-Hirschman Index was <b>{latest_hhi:,.0f}</b> (10,000 = a single supplier; "
                  f"above 2,500 is usually called highly concentrated).", B),
        img3,
        Paragraph("Notes and limitations", H2),
        Paragraph(f"{last} values are provisional and SIPRI revises recent years. Forecasts are statistical extrapolations and do not "
                  "know about budgets, conflicts or policy changes. SIPRI TIV measures military capability transferred, not price paid. "
                  "SIPRI data is for non-commercial use with attribution.", S),
    ]
    buf = BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                      title="India Defence Intelligence Summary").build(story)
    return buf.getvalue()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "reports" / "india_defence_summary.pdf"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(build_report(root / "data" / "processed"))
    print("Saved", out)
