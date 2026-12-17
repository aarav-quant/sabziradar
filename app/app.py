"""
SabziRadar: early warning for tomato price spikes
Data Science & Visualization mini project, Aarav Jain (ENG24CT0025)

Run:  pip install -r requirements.txt
      streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
RED, BLUE, GREY, INK = "#C2410C", "#1D5FA8", "#8C959F", "#1F2328"
st.set_page_config(page_title="SabziRadar", page_icon="🍅", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1300px;}
    h1, h2, h3 {letter-spacing: -0.01em;}
    [data-testid="stMetricValue"] {font-size: 1.9rem;}
    .small {color:#59636E; font-size:0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    daily = pd.read_csv(DATA / "daily_prices.csv", parse_dates=["date"])
    weekly = pd.read_csv(DATA / "weekly_prices.csv", parse_dates=["date"])
    rs = pd.read_csv(DATA / "rain_south.csv", parse_dates=[0], index_col=0)
    rw = pd.read_csv(DATA / "rain_west.csv", parse_dates=[0], index_col=0)
    ll = pd.read_csv(DATA / "leadlag_pairs.csv")
    ep = pd.read_csv(DATA / "episodes.csv", parse_dates=["onset"])
    gr = pd.read_csv(DATA / "granger.csv")
    mr = pd.read_csv(DATA / "model_results.csv")
    lt = pd.read_csv(DATA / "lead_times.csv")
    risk = pd.read_csv(DATA / "risk_all_weeks.csv", parse_dates=["date"])
    med = pd.read_csv(DATA / "allmarket_median_weekly.csv", parse_dates=["date"])
    coef = pd.read_csv(DATA / "model_coefs.csv", index_col=0).iloc[:, 0]
    coords = json.load(open(DATA / "coords.json"))
    geo = json.load(open(DATA / "india_states.geojson"))
    meta = json.load(open(DATA / "model.json"))
    return daily, weekly, rs, rw, ll, ep, gr, mr, lt, risk, med, coef, coords, geo, meta


daily, weekly, rain_s, rain_w, leadlag, episodes, granger, model_res, lead_times, risk, med, coef, COORD, GEO, META = load()
ROLE = daily.drop_duplicates("city").set_index("city")["role"].to_dict()
PRODUCERS = sorted([c for c, r in ROLE.items() if r == "producer"])
CONSUMERS = sorted([c for c, r in ROLE.items() if r == "consumer"])
EPISODES = {"Oct 2024": ("2024-09-12", "2024-11-30"), "Aug 2025": ("2025-05-01", "2025-09-15"),
            "Dec 2025": ("2025-10-01", "2026-01-31"), "May 2026": ("2026-03-15", "2026-07-15")}
THRESH = META["threshold"]
LAST = weekly["date"].max()


def style(fig, h=420):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Source Sans 3, Arial", size=13, color=INK),
                      legend=dict(orientation="h", y=1.08, x=0), hoverlabel=dict(bgcolor="white"))
    return fig


def india_base(fig):
    """Draw state outlines from the bundled geojson (works offline)."""
    for f in GEO["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = np.array(poly[0])
            fig.add_trace(go.Scattergeo(lon=ring[:, 0], lat=ring[:, 1], mode="lines",
                                        line=dict(width=0.6, color="#C9C0AE"), hoverinfo="skip", showlegend=False))
    for name, lat, lon in [("Kolar–Chittoor<br>tomato belt", 14.25, 80.2), ("Nashik–Pune<br>tomato belt", 20.9, 75.6)]:
        fig.add_trace(go.Scattergeo(lon=[lon], lat=[lat], mode="text", text=[name], hoverinfo="skip", showlegend=False,
                                    textfont=dict(size=12, color=RED)))
    fig.update_geos(visible=False, fitbounds=False, lataxis_range=[7.5, 23.5], lonaxis_range=[71.5, 82.5],
                    projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    return fig


# ---------------------------------------------------------------- sidebar
PAGES = ["Overview", "Spike map", "Who leads whom", "Rain → price", "Early warning", "About the data"]
qp = st.query_params.get("page")
default = PAGES.index(qp) if qp in PAGES else 0
with st.sidebar:
    st.markdown("## 🍅 SabziRadar")
    st.caption("Where will the next tomato price spike hit?")
    page = st.radio("Section", PAGES, index=default, label_visibility="collapsed")
    st.divider()
    st.caption(f"Real AGMARKNET mandi prices, 18 markets, {daily.date.min():%d %b %Y} to {daily.date.max():%d %b %Y}. "
               "Rainfall: IMD gridded data.")
    st.caption("Aarav Jain · ENG24CT0025\nDSV Mini Project · Prof. Sayed Faizan Qaser")

# ---------------------------------------------------------------- pages
if page == "Overview":
    st.title("Tomato prices across India's key mandis")
    st.markdown("Weekly wholesale prices (₹/kg) from 9 producing hubs and 9 consumer cities, "
                "with the four real price-spike episodes in the data shaded.")

    latest = risk[risk.date == risk.date.max()].set_index("city")
    hot = latest[latest.p >= THRESH]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Markets tracked", f"{daily.city.nunique()}", "9 hubs · 9 cities", delta_color="off")
    c2.metric("Price records", f"{len(daily):,}", "daily, Aug 2024 to Sep 2026", delta_color="off")
    c3.metric("Spike episodes found", "4", "Oct 24 · Aug 25 · Dec 25 · May 26", delta_color="off")
    c4.metric(f"Cities on alert (week of {risk.date.max():%d %b})", f"{len(hot)} / {len(latest)}",
              ", ".join(hot.index) if len(hot) else "none", delta_color="off")

    fig = go.Figure()
    for name, (a, b) in EPISODES.items():
        fig.add_vrect(x0=a, x1=b, fillcolor=RED, opacity=0.07, line_width=0,
                      annotation_text=name, annotation_position="top left", annotation_font_color=RED)
    sel = st.multiselect("Show markets", PRODUCERS + CONSUMERS, default=["Madanapalli", "Kolar", "Bengaluru", "Mumbai", "Kochi"])
    for c in sel:
        g = weekly[weekly.city == c]
        fig.add_trace(go.Scatter(x=g.date, y=g.price, name=c, mode="lines",
                                 line=dict(width=2.2, dash="solid" if ROLE[c] == "consumer" else "dot"),
                                 hovertemplate="%{x|%d %b %Y}<br>₹%{y:.1f}/kg<extra>" + c + "</extra>"))
    fig.add_trace(go.Scatter(x=med.date, y=med.price_kg, name="All-mandi median", mode="lines",
                             line=dict(color=GREY, width=1.5), hovertemplate="₹%{y:.1f}/kg<extra>All-market median</extra>"))
    fig.update_yaxes(title="₹ per kg (weekly mean of modal price)")
    st.plotly_chart(style(fig, 460), use_container_width=True)
    st.markdown('<p class="small">Dotted lines are producing hubs, solid lines are consumer cities.</p>', unsafe_allow_html=True)

    st.subheader("Spike risk this week")
    t = latest[["price", "p"]].rename(columns={"price": "Price (₹/kg)", "p": "Spike risk"}).sort_values("Spike risk", ascending=False)
    t["Alert"] = np.where(t["Spike risk"] >= THRESH, "⚠️ Likely ≥30% jump within 4 weeks", "—")
    st.dataframe(t.style.format({"Price (₹/kg)": "{:.1f}", "Spike risk": "{:.0%}"})
                 .background_gradient(subset=["Spike risk"], cmap="Oranges", vmin=0, vmax=0.8),
                 use_container_width=True)

elif page == "Spike map":
    st.title("Watch a spike spread across the map")
    ep = st.selectbox("Episode", list(EPISODES), index=0)
    a, b = map(pd.Timestamp, EPISODES[ep])
    base = weekly[(weekly.date < a) & (weekly.date >= a - pd.Timedelta(weeks=8))].groupby("city").price.median()
    win = weekly[(weekly.date >= a - pd.Timedelta(weeks=1)) & (weekly.date <= b)].copy()
    win["ratio"] = win.price / win.city.map(base)
    weeks = sorted(win.date.unique())
    wk = st.select_slider("Week ending", options=weeks, value=weeks[min(4, len(weeks) - 1)],
                          format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
    snap = win[win.date == wk].copy()
    snap["lat"] = snap.city.map(lambda c: COORD[c][0]); snap["lon"] = snap.city.map(lambda c: COORD[c][1])
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = india_base(go.Figure())
        for role, sym in [("producer", "diamond"), ("consumer", "circle")]:
            s = snap[snap.role == role]
            fig.add_trace(go.Scattergeo(
                lon=s.lon, lat=s.lat, text=s.city, mode="markers+text" if role == "consumer" else "markers", textposition="top center",
                textfont=dict(size=11, color=INK), name="Producing hub" if role == "producer" else "Consumer city",
                marker=dict(size=10 + 6 * s.ratio.clip(0.5, 4), symbol=sym, color=s.ratio, cmin=0.8, cmax=3,
                            colorscale=[[0, "#DCE7F3"], [0.25, "#F6D6C2"], [1, RED]], line=dict(width=1, color="white"),
                            colorbar=dict(title="× normal", x=1.0) if role == "consumer" else None,
                            showscale=role == "consumer"),
                customdata=np.stack([s.price, s.ratio], axis=-1),
                hovertemplate="<b>%{text}</b><br>₹%{customdata[0]:.1f}/kg<br>%{customdata[1]:.2f}× its normal<extra></extra>"))
        style(fig, 560).update_layout(legend=dict(y=0.02, x=0.02, orientation="v", bgcolor="rgba(255,255,255,0.8)"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        e = episodes[episodes.episode == ep].dropna(subset=["onset"]).sort_values("onset")
        st.markdown(f"**Order in which markets crossed 1.5× their normal price ({ep})**")
        st.dataframe(e[["city", "role", "onset", "days_after_first", "peak_ratio"]]
                     .rename(columns={"days_after_first": "days after first", "peak_ratio": "peak (× normal)"})
                     .assign(onset=lambda x: x.onset.dt.strftime("%d %b %Y")),
                     hide_index=True, use_container_width=True, height=500)
    st.markdown('<p class="small">Normal = median price in the 8 weeks before the episode. Bubble size and colour show how far '
                'above normal each market is in the selected week.</p>', unsafe_allow_html=True)

    roles = episodes.groupby("role").days_after_first.median()
    st.info(f"Across the four episodes, producing hubs crossed the spike line a median of **{roles['producer']:.1f} days** "
            f"after the first market, consumer cities after **{roles['consumer']:.1f} days**. "
            "Thiruvananthapuram was last or second-last in every episode where its price crossed the line (it never crossed in Dec 2025).")

elif page == "Who leads whom":
    st.title("Who follows whom: the mandi network")
    st.markdown("For every hub → city pair we correlated 7-day price changes at lags of 0 to 21 days. "
                "The arrow goes to each city from the hub it tracks most closely, labelled with the lag.")
    best = leadlag.sort_values("corr_at_best", ascending=False).groupby("consumer").head(1)
    fig = india_base(go.Figure())
    for _, r in best.iterrows():
        (la1, lo1), (la2, lo2) = COORD[r.producer], COORD[r.consumer]
        fig.add_trace(go.Scattergeo(lon=[lo1, lo2], lat=[la1, la2], mode="lines",
                                    line=dict(width=1 + 5 * r.corr_at_best, color=RED), opacity=0.7, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattergeo(lon=[(lo1 + lo2) / 2], lat=[(la1 + la2) / 2], mode="text",
                                    text=[f"{r.best_lag_days}d"], textfont=dict(size=12, color=RED), hoverinfo="skip", showlegend=False))
    for role, col, sym in [("producer", RED, "diamond"), ("consumer", BLUE, "circle")]:
        cs = [c for c in COORD if ROLE.get(c) == role]
        fig.add_trace(go.Scattergeo(lon=[COORD[c][1] for c in cs], lat=[COORD[c][0] for c in cs], text=cs,
                                    mode="markers+text" if role == "consumer" else "markers", textposition="bottom center", textfont=dict(size=11),
                                    marker=dict(size=11, color=col, symbol=sym, line=dict(width=1, color="white")),
                                    name="Producing hub" if role == "producer" else "Consumer city"))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(style(fig, 560).update_layout(legend=dict(y=0.02, x=0.02, orientation="v")), use_container_width=True)
    with c2:
        st.markdown("**Strongest hub for each city**")
        st.dataframe(best[["consumer", "producer", "best_lag_days", "corr_at_best"]]
                     .rename(columns={"consumer": "city", "producer": "follows hub", "best_lag_days": "lag (days)", "corr_at_best": "correlation"})
                     .sort_values("lag (days)"), hide_index=True, use_container_width=True)
        g = granger.copy()
        g["hub → city"] = g.p_hub_to_city.map(lambda p: "significant" if p < 0.01 else f"p={p:.2f}")
        g["city → hub"] = g.p_city_to_hub.map(lambda p: "significant" if p < 0.01 else (f"weak (p={p:.2f})" if p < 0.05 else f"not (p={p:.2f})"))
        st.markdown("**Granger test** (daily price changes, lags 1–7 days)")
        st.dataframe(g[["city", "hub", "hub → city", "city → hub"]], hide_index=True, use_container_width=True)

    piv = leadlag.pivot(index="producer", columns="consumer", values="corr_at_best")
    lag = leadlag.pivot(index="producer", columns="consumer", values="best_lag_days")
    hm = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale="Oranges", zmin=0, zmax=0.8,
                              text=lag.values, texttemplate="%{text}d", hovertemplate="%{y} → %{x}<br>corr %{z:.2f}<br>lag %{text} days<extra></extra>",
                              colorbar=dict(title="corr")))
    st.markdown("**All pairs:** colour = correlation at the best lag, label = lag in days")
    st.plotly_chart(style(hm, 380), use_container_width=True)

elif page == "Rain → price":
    st.title("Does rain in the growing belt move prices later?")
    hub = st.radio("Growing belt", ["South: Kolar, Chikkaballapura, Annamayya, Chittoor", "West: Nashik, Pune"], horizontal=True)
    south = hub.startswith("South")
    rr = rain_s if south else rain_w
    mk = ["Kolar", "Chintamani", "Madanapalli", "Punganur", "Palamaner"] if south else ["Pimpalgaon Baswant", "Narayangaon", "Nashik"]
    P = weekly[weekly.city.isin(mk)].pivot(index="date", columns="city", values="price")
    hubp = np.exp(np.log(P).mean(axis=1))
    rr = rr.reindex(hubp.index)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=rr.index, y=rr.excess_mm, name="Rain vs normal (mm, weekly)",
                         marker_color=np.where(rr.excess_mm >= 0, BLUE, "#9BB7D4"), yaxis="y2", opacity=0.6,
                         hovertemplate="%{x|%d %b %Y}<br>%{y:+.0f} mm vs normal<extra></extra>"))
    fig.add_trace(go.Scatter(x=hubp.index, y=hubp, name="Hub tomato price (₹/kg)", line=dict(color=RED, width=2.5),
                             hovertemplate="₹%{y:.1f}/kg<extra></extra>"))
    fig.update_layout(yaxis=dict(title="₹ per kg"), yaxis2=dict(title="mm vs normal", overlaying="y", side="right", showgrid=False, tickformat=".0f"), legend=dict(y=1.12))
    st.plotly_chart(style(fig, 430), use_container_width=True)

    lp = np.log(hubp); ex4 = rr.act.rolling(4).sum() - rr.norm.rolling(4).sum()
    ks = list(range(1, 11)); cs = []
    for k in ks:
        fut = lp.shift(-k) - lp; m = ex4.notna() & fut.notna()
        cs.append(np.corrcoef(ex4[m], fut[m])[0, 1])
    bar = go.Figure(go.Bar(x=ks, y=cs, marker_color=[RED if c > 0 else GREY for c in cs], text=[f"{c:+.2f}" for c in cs],
                           textposition="outside", hovertemplate="%{x} weeks later: r = %{y:.2f}<extra></extra>"))
    bar.update_xaxes(title="Weeks after the 4-week rain window", dtick=1); bar.update_yaxes(title="correlation", range=[-0.35, 0.45])
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(style(bar, 340).update_layout(title="Correlation: 4-week excess rain vs later price change"), use_container_width=True)
    with c2:
        peak = int(np.argmax(cs)) + 1
        st.markdown(f"**Reading it:** in the {'south' if south else 'west'} belt, a wetter-than-normal month is followed by price rises that "
                    f"are strongest about **{peak} weeks later** (r = {max(cs):.2f}). That is roughly one tomato crop cycle: rain damages "
                    "flowering plants, and the gap shows up at harvest.")
        st.caption("Correlation is moderate and based on ~110 weeks, so rain is used as one signal among several, not on its own.")

elif page == "Early warning":
    st.title("Early warning: will a city's price jump 30% in the next 4 weeks?")
    st.markdown("A logistic regression uses this week's signals (hub price moves, hub arrivals, hub rainfall 6–10 weeks ago, the city's own "
                "momentum). **Trained only on data up to Sep 2025, tested on Oct 2025 to Sep 2026**, which it never saw.")
    mr = model_res.set_index("model")
    sab = mr.loc["SabziRadar (logistic, + hubs + rain)"]; bas = mr.loc["Baseline: own price momentum only"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC on unseen year", f"{sab.AUC:.2f}", f"baseline {bas.AUC:.2f}")
    c2.metric("Real jumps caught", f"{sab.recall:.0%}", "recall", delta_color="off")
    c3.metric("Alerts that were right", f"{sab.precision:.0%}", f"vs {risk[risk.date > '2025-09-30'].y.mean():.0%} by chance", delta_color="off")
    c4.metric("Median warning before onset", f"{lead_times.warn_weeks_model.median():.1f} weeks",
              f"{(lead_times.warn_weeks_model >= 1).sum()}/{len(lead_times)} city-episodes", delta_color="off")

    city = st.selectbox("City", CONSUMERS, index=CONSUMERS.index("Kochi"))
    g = risk[risk.city == city]
    fig = go.Figure()
    fig.add_vrect(x0=g.date.min(), x1=pd.Timestamp("2025-09-30"), fillcolor=GREY, opacity=0.07, line_width=0,
                  annotation_text="training period", annotation_position="top left")
    fig.add_trace(go.Scatter(x=g.date, y=g.price, name=f"{city} price (₹/kg)", line=dict(color=INK, width=2)))
    fig.add_trace(go.Scatter(x=g.date, y=g.p * 100, name="Spike risk (%)", yaxis="y2", line=dict(color=RED, width=2),
                             fill="tozeroy", fillcolor="rgba(194,65,12,0.08)"))
    fig.add_hline(y=THRESH * 100, line_dash="dot", line_color=RED, yref="y2", annotation_text="alert line", annotation_position="right")
    fig.update_layout(yaxis=dict(title="₹ per kg"), yaxis2=dict(title="risk %", overlaying="y", side="right", range=[0, 100], tickvals=[0, 25, 50, 75, 100], showgrid=False))
    st.plotly_chart(style(fig, 430), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Test-year results**")
        st.dataframe(model_res.rename(columns={"share_flagged": "weeks flagged", "false_alarm_rate": "false alarms"})
                     [["model", "AUC", "precision", "recall", "F1", "weeks flagged"]], hide_index=True, use_container_width=True)
        st.caption("The momentum-only baseline raises an alert in ~89% of weeks, so its warnings carry little information. "
                   "Gradient boosting overfit the short training set.")
    with c2:
        names = {"hub_chg1": "Hub price up this week", "hub_arr_chg": "Hub arrivals vs 4-wk avg", "hub_vs_med": "Hub price vs its normal",
                 "rain_lag6_4": "Hub rain excess 6–10 wks ago", "rain_recent4": "Hub rain excess last 4 wks", "hub_chg2": "Hub price up 2 wks",
                 "own_chg1": "City price up this week", "own_vs_med": "City price vs its normal", "own_chg2": "City price up 2 wks"}
        cf = coef.rename(index=names).sort_values()
        f2 = go.Figure(go.Bar(x=cf.values, y=cf.index, orientation="h", marker_color=[RED if v > 0 else GREY for v in cf.values]))
        f2.update_xaxes(title="weight (standardised)"); f2.update_yaxes(automargin=True)
        st.plotly_chart(style(f2, 340).update_layout(title="What drives the alert"), use_container_width=True)

    st.markdown("**Warning time for each city in the two test-year episodes**")
    st.dataframe(lead_times.drop(columns=["warn_weeks_baseline"]).rename(columns={"warn_weeks_model": "weeks of warning before onset"}),
                 hide_index=True, use_container_width=True)
    st.caption("Weeks between the first alert (within the 8 weeks before onset) and the day the city crossed 1.5× its normal price. 0 = no early alert.")

else:
    st.title("About the data and method")
    st.markdown(f"""
**Prices:** official AGMARKNET daily wholesale reports for tomato (modal price, arrivals in tonnes), as compiled in the open
MandiLens dataset (github.com/heybadrinath/MandiLens). {len(daily):,} daily records for 18 markets, {daily.date.min():%d %b %Y} to {daily.date.max():%d %b %Y}.
Prices converted from ₹/quintal to ₹/kg.

**Rainfall:** IMD 0.25° daily gridded rainfall aggregated to weekly district totals with the long-term normal, as published in
the open Climate Change at a Glance atlas (github.com/santa1309/climate_change_at_glance). Districts used: Kolar,
Chikkaballapura, Annamayya, Chittoor (south belt); Nashik, Pune (west belt).

**Method**
1. Clean and join: merge renamed markets, average daily prices to weeks, spread rain weeks to days and re-sum by week.
2. Spike: a market's 7-day average crossing 1.5× its median of the previous 8 weeks.
3. Network: correlation of 7-day log price changes, hub vs city, lags 0–21 days; Granger causality on daily changes.
4. Rain link: correlation of 4-week excess rainfall with hub price change 1–10 weeks later.
5. Early warning: logistic regression, target = city price rises ≥30% within 4 weeks. Train to Sep 2025, test Oct 2025 to Sep 2026.

**Limits:** two years of data, some markets miss reporting days, correlations show timing not proof of cause, and Chennai is not in the
dataset. Not trading or procurement advice.
""")
