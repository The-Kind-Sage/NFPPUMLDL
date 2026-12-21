"""Nepal food price forecasts: pick a market and a commodity to see recorded WFP prices
and the Temporal Fusion Transformer's three-month forecast with its likely price range.

Runs on Streamlit Community Cloud with no GPU: the forecasts were made by the trained model
(tft_results/d3_seed42) and are read from CSV, so the app only needs pandas and Altair.
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "tft_results" / "d3_seed42"
HIST, SIGNAL = "#5B9BD5", "#E8553A"

st.set_page_config(page_title="Nepal food price forecasts", page_icon="🌾", layout="wide")


@st.cache_data
def load():
    prices = pd.read_csv(ROOT / "Dataset" / "wfp_food_prices_npl.csv", parse_dates=["date"], low_memory=False)
    prices = prices[prices["pricetype"] == "Retail"].copy()
    prices["price"] = pd.to_numeric(prices["price"], errors="coerce")
    forecast = pd.read_csv(RUN / "future_forecast.csv", parse_dates=["date"])
    return prices, forecast


prices, forecast = load()

st.title("Nepal food price forecasts")
st.caption(
    "Temporal Fusion Transformer trained on World Food Programme market prices for Nepal. "
    "Three months ahead, with a likely price range, for every market and commodity. "
    "In testing, that range held the real price 66% of the time."
)

markets = sorted(forecast["market"].unique())
c1, c2, c3 = st.columns([1, 1.4, 1])
market = c1.selectbox("Market", markets, index=markets.index("Kathmandu") if "Kathmandu" in markets else 0)
rows = forecast[forecast["market"] == market][["commodity", "unit"]].drop_duplicates()
options = sorted(f"{c} ({u})" for c, u in rows.itertuples(index=False))
default = next((i for i, o in enumerate(options) if o.startswith("Rice (coarse)")), 0)
choice = c2.selectbox("Commodity", options, index=default)
years = c3.slider("Years of history", 1, 25, 6)

commodity, unit = choice.rsplit(" (", 1)
unit = unit.rstrip(")")
hist = prices[(prices["market"] == market) & (prices["commodity"] == commodity) & (prices["unit"] == unit)]
hist = hist.groupby("date", as_index=False)["price"].mean().sort_values("date")
fc = forecast[(forecast["market"] == market) & (forecast["commodity"] == commodity) & (forecast["unit"] == unit)]
fc = fc.sort_values("date")
if not hist.empty:
    hist = hist[hist["date"] >= hist["date"].max() - pd.DateOffset(years=years)]

# Metrics row
m1, m2, m3, m4 = st.columns(4)
if not hist.empty:
    last = hist.iloc[-1]
    m1.metric(f"Last recorded ({last['date']:%b %Y})", f"{last['price']:,.0f} NPR")
if not fc.empty:
    end = fc.iloc[-1]
    change = (end["pred_median"] / hist.iloc[-1]["price"] - 1) * 100 if not hist.empty else None
    m2.metric(f"Forecast {end['date']:%b %Y}", f"{end['pred_median']:,.0f} NPR",
              f"{change:+.1f}% vs last" if change is not None else None, delta_color="inverse")
    m3.metric("Likely range", f"{end['pred_q10']:,.0f} – {end['pred_q90']:,.0f}")
m4.metric("Unit", f"NPR per {unit}")

# Chart: history line, forecast band and median
# Pin the time axis to the data shown (history start to last forecast month), so it never stretches into empty years.
dates = pd.concat([hist["date"], fc["date"]])
x_scale = alt.Scale(domain=[dates.min().isoformat(), dates.max().isoformat()], nice=False) if not dates.empty else alt.Scale()
hist_c = alt.Chart(hist).mark_line(color=HIST, strokeWidth=1.8).encode(
    x=alt.X("date:T", title=None, scale=x_scale, axis=alt.Axis(format="%Y", tickCount="year")),
    y=alt.Y("price:Q", title=f"NPR per {unit}", scale=alt.Scale(zero=False)),
    tooltip=[alt.Tooltip("date:T", format="%b %Y"), alt.Tooltip("price:Q", format=",.0f", title="Price")],
)
layers = [hist_c]
if not fc.empty:
    bridge = fc.iloc[:1][["date", "pred_median"]]
    if not hist.empty:
        bridge = pd.concat([pd.DataFrame({"date": [hist["date"].iloc[-1]], "pred_median": [hist["price"].iloc[-1]]}), bridge])
    layers += [
        alt.Chart(fc).mark_area(color=SIGNAL, opacity=0.18).encode(x="date:T", y="pred_q10:Q", y2="pred_q90:Q"),
        alt.Chart(bridge).mark_line(color=SIGNAL, strokeDash=[3, 3]).encode(x="date:T", y="pred_median:Q"),
        alt.Chart(fc).mark_line(color=SIGNAL, strokeWidth=2.4, point=True).encode(
            x="date:T", y="pred_median:Q",
            tooltip=[alt.Tooltip("date:T", format="%b %Y"),
                     alt.Tooltip("pred_q10:Q", format=",.0f", title="Low (10%)"),
                     alt.Tooltip("pred_median:Q", format=",.0f", title="Median"),
                     alt.Tooltip("pred_q90:Q", format=",.0f", title="High (90%)")]),
    ]
st.subheader(f"{commodity}, {market}")
st.altair_chart(alt.layer(*layers).properties(height=420).interactive(bind_y=False), use_container_width=True)
st.caption("Blue: recorded retail price (WFP). Red: forecast median, shaded band: likely price range.")

if not fc.empty:
    table = fc[["date", "pred_q10", "pred_median", "pred_q90"]].rename(columns={
        "date": "Month", "pred_q10": "Low (10%)", "pred_median": "Median", "pred_q90": "High (90%)"})
    table["Month"] = table["Month"].dt.strftime("%b %Y")
    st.dataframe(table.style.format({c: "{:,.0f}" for c in ["Low (10%)", "Median", "High (90%)"]}),
                 hide_index=True, use_container_width=True)
else:
    st.info("No forecast for this series.")

with st.expander("How good is it? Model diagnostics"):
    st.markdown(
        "On the 2025–2026 holdout the simple **persistence** baseline (next month = this month) still has "
        "lower pooled error than the transformer. This is a beta; the gap narrows at longer horizons. "
        "Every experiment is in the repository."
    )
    d1, d2 = st.columns(2)
    d1.image(str(RUN / "per_commodity_mae.png"), caption="Error per commodity")
    d2.image(str(RUN / "interval_calibration.png"), caption="How often the range held the real price")

st.caption(
    "Data: WFP Nepal food prices via the Humanitarian Data Exchange (CC BY-IGO). "
    "Built by [Rohit Chand](https://www.linkedin.com/in/royal-rohit-chand/) · "
    "[Code on GitHub](https://github.com/The-Kind-Sage/NFPPUMLDL). "
    "Research demo, not financial or policy advice."
)
