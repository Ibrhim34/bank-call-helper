from pathlib import Path
import joblib, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from explain import contributions
from features import add_features

st.set_page_config(page_title="Bank Call Helper")
@st.cache_resource
def load(name):
    return joblib.load(Path(__file__).parent / name)


saved = load("model.joblib")

st.markdown("""
<style>
.stApp {background: #F1F0ED;}
.block-container, [data-testid="stMainBlockContainer"] {max-width: 860px; background: #FAFAF8; margin: 1.5rem auto;
  padding: 0 2rem 2rem; border-radius: 6px; box-shadow: 0 1px 8px rgba(0,0,0,.08);}
h2, h3 {font-family: Georgia, "Times New Roman", serif; font-weight: 600; color: #25272B;}
.banner {display: flex; align-items: center; gap: 1rem; background: #26282C; margin: 0 -2rem 1.4rem;
  padding: 1.1rem 2rem; border-radius: 6px 6px 0 0;}
.banner .title {font: 500 1.6rem Georgia, serif; color: #fff;}
.banner .sub {font-size: .85rem; color: #B9BBC0;}
[data-baseweb="input"], [data-baseweb="select"] > div {background: #fff !important; border: 1px solid #D3D1CC !important;
  border-radius: 4px;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #EFEDE9; border: none; border-radius: 4px;}
[data-testid="stMetricValue"] {font-family: Georgia, serif; font-size: 2.2rem; color: #25272B;}
.stButton > button[kind="primary"] {background: #7A2E3B; border: none; color: #fff; border-radius: 4px; padding: .6rem;}
.stButton > button[kind="primary"]:hover {background: #62242F; color: #fff;}
</style>
<div class="banner">
<svg width="44" height="44" viewBox="0 0 44 44" fill="none" stroke="#fff" stroke-width="2">
<path d="M5 17 22 6l17 11zM9 38h26M6 41h32"/><path d="M11 20v15M18 20v15M26 20v15M33 20v15" stroke-width="3"/></svg>
<div><div class="title">Bank Call Helper</div><div class="sub">Know who to call first.</div></div></div>
""", unsafe_allow_html=True)
# rates per 1 EUR, end of December 2026. The model itself always works in euros.
RATES = {"EGP": 56.8, "USD": 1.06, "EUR": 1.0, "SAR": 3.98, "AED": 3.89}
first, second = st.columns(2)
money = first.selectbox("Currency (applies to the whole app)", list(RATES))
rate = 1.0 if money == "EUR" else second.number_input(f"1 EUR = how many {money}?", 0.01, 1000.0,
                                                      RATES[money], key=f"rate_{money}")

cost = st.number_input(f"Cost of one call ({money})", 0.01, 1000 * rate, round(5 * rate, 2), key=f"cost_{money}")
value = st.number_input(f"Value of one subscriber ({money})", 0.01, 100000 * rate, round(80 * rate, 2), key=f"value_{money}")
breakeven = cost / value
one, many, groups, check = st.tabs(["One client", "Rank a call list", "Segments", "Model check"])

months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
jobs = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]

with one:
    st.write("Fill in what you know **before** the call, then press Check client.")

    st.subheader("Client profile")
    a, b = st.columns(2)
    age = a.number_input("Age", 18, 95, 40)
    job = b.selectbox("Job", jobs)
    marital = a.selectbox("Marital status", ["married", "single", "divorced"])
    education = b.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])

    st.subheader("Money and loans")
    a, b = st.columns(2)
    balance = a.number_input(f"Average yearly balance ({money})", -10000 * rate, 200000 * rate,
                             float(round(500 * rate)), key=f"bal_{money}")
    default = b.selectbox("Credit in default?", ["no", "yes"])
    housing = a.selectbox("Housing loan?", ["no", "yes"])
    loan = b.selectbox("Personal loan?", ["no", "yes"])

    st.subheader("Campaign and contact")
    a, b = st.columns(2)
    contact = a.selectbox("Contact type", ["cellular", "telephone", "unknown"])
    campaign = b.number_input("Call number in this campaign", 1, 60, 1)
    day = a.number_input("Planned day of month", 1, 31, 15)
    month = b.selectbox("Planned month", months, index=4)

    before = st.checkbox("Contacted in an earlier campaign")
    off, tag = not before, "on" if before else "off"
    a, b, c = st.columns(3)
    pdays = a.number_input("Days since that contact", 0, 900, None if off else 180, disabled=off, key=f"pdays_{tag}")
    previous = b.number_input("Earlier contacts", 1, 300, None if off else 1, disabled=off, key=f"previous_{tag}")
    poutcome = c.selectbox("Earlier result", ["failure", "success", "other", "unknown"],
                           index=None if off else 0, placeholder="-", disabled=off, key=f"poutcome_{tag}")
    if off:
        st.caption("Not applicable: the client was not contacted in an earlier campaign.")

    if st.button("Check client", type="primary", use_container_width=True):
        if off:
            pdays, previous, poutcome = -1, 0, "unknown"
        if pdays is None or previous is None or poutcome is None:
            st.error("Fill in the three earlier campaign fields.")
            st.stop()
        row = pd.DataFrame([dict(age=age, job=job, marital=marital, education=education, default=default,
                                 balance=round(balance / rate), housing=housing, loan=loan, contact=contact,
                                 day=day, month=month, campaign=campaign, pdays=pdays, previous=previous,
                                 poutcome=poutcome)])
        p = saved["model"].predict_proba(row)[0, 1]
        high = p >= saved["threshold"]

        with st.container(border=True):
            left, right = st.columns([1, 2])
            left.metric("Chance of subscribing", f"{p:.0%}", f"{(p - saved['base_rate']) * 100:+.0f} points vs average")
            if p <= breakeven:
                label, colour = "Skip: costs more than it returns", "#6B6F77"
            elif high:
                label, colour = "Call first", "#7A2E3B"
            else:
                label, colour = "Worth calling if time allows", "#8A6D3B"
            right.markdown(f'<span style="background:{colour};color:white;padding:.25rem .8rem;border-radius:3px;'
                           f'font-weight:700">{label}</span>', unsafe_allow_html=True)
            right.progress(float(p))
            right.caption(f"Break-even chance: {breakeven:.1%} (call cost / subscriber value). "
                          f"Call-first level: {saved['threshold']:.0%}, chosen to miss fewer subscribers.")

        st.subheader("Why this client?")
        part = contributions(saved["model"], row) * 100
        part = part[part.abs().sort_values(ascending=False).index[:7]][::-1]
        friendly = {"age": "Age", "job": "Job", "marital": "Marital status", "education": "Education",
                    "default": "Credit in default", "balance": "Balance", "housing": "Housing loan",
                    "loan": "Personal loan", "contact": "Contact type", "day": "Day of month", "month": "Month",
                    "campaign": "Call number", "previous": "Earlier contacts", "poutcome": "Previous outcome",
                    "time since last contact": "Time since last contact"}
        shown = row.iloc[0].astype(object).to_dict()
        shown["balance"] = f"{balance:,.0f} {money}"
        if off:
            shown.update(previous="none", poutcome="no earlier campaign")
        names = [f"{friendly[c]}: {shown[c]}" if c in shown else friendly[c] for c in part.index]
        fig, ax = plt.subplots(figsize=(7, 2.7))
        ax.barh(names, part, color=["#7A2E3B" if v > 0 else "#9A9DA3" for v in part])
        ax.axvline(0, color="black", lw=.8)
        ax.set_xlabel("effect in points: burgundy raises, grey lowers", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

        segmenter = load("segments.joblib")
        group = segmenter.predict(add_features(row)[list(segmenter.feature_names_in_)])[0]
        st.write(f"Client segment: **{group}** (see the Segments tab)")
        st.caption("An estimate from old campaign data. The chart explains the model, not the cause. "
                   "Use it to order calls, not to judge people.")

with many:
    st.write("Upload a CSV of clients. You get them back sorted, with the best leads first.")
    sample = Path(__file__).parent / "data" / "sample_clients.csv"
    st.download_button("Download an example file", sample.read_bytes(), "sample_clients.csv")
    file = st.file_uploader("Client list (CSV)", type="csv")
    file_money = "EUR"
    if money != "EUR":
        file_money = st.radio("Balances in your file are in", ["EUR", money], horizontal=True,
                              help="The example file is in EUR.")
    hours = st.number_input("How many calls can the team make?", 1, 100000, 100)
    budget = st.number_input(f"Campaign budget ({money})", 0.0, 10000000 * rate, float(round(1000 * rate)),
                             step=float(round(100 * rate)), key=f"budget_{money}")

    if file:
        needed = list(saved["model"].feature_names_in_)
        try:
            clients = pd.read_csv(file, sep=None, engine="python")
            missing = [c for c in needed if c not in clients.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
                st.stop()
            if clients.empty or clients[needed].isna().any().any():
                st.error("The file is empty or has blank cells.")
                st.stop()
            allowed = {"job": jobs, "month": months, "marital": ["married", "single", "divorced"],
                       "education": ["primary", "secondary", "tertiary", "unknown"],
                       "default": ["yes", "no"], "housing": ["yes", "no"], "loan": ["yes", "no"],
                       "contact": ["cellular", "telephone", "unknown"],
                       "poutcome": ["failure", "success", "other", "unknown"]}
            bad = [c for c, ok in allowed.items() if not clients[c].isin(ok).all()]
            ranges = {"age": (18, 95), "day": (1, 31), "campaign": (1, 100), "pdays": (-1, 1000), "previous": (0, 300)}
            bad += [c for c, (lo, hi) in ranges.items() if not pd.to_numeric(clients[c], errors="coerce").between(lo, hi).all()]
            if bad:
                st.error("Invalid values in: " + ", ".join(bad) + ". Compare with the example file.")
                st.stop()
            inputs = clients[needed].copy()
            if file_money != "EUR":
                inputs["balance"] = inputs["balance"] / rate
            clients["chance"] = saved["model"].predict_proba(inputs)[:, 1]
            if money != "EUR":
                clients[f"balance_in_{money}"] = (inputs["balance"] * rate).round()
        except (ValueError, TypeError, pd.errors.ParserError):
            st.error("Could not read the file. Compare it with the example file.")
            st.stop()

        clients = clients.sort_values("chance", ascending=False).reset_index(drop=True)
        clients["expected_profit"] = clients.chance * value - cost
        worth = int((clients.expected_profit > 0).sum())
        n = min(worth, int(hours), int(budget // cost))
        chosen = clients.head(n)

        a, b, c = st.columns(3)
        a.metric("Calls to make", n)
        b.metric("Expected subscribers", f"{chosen.chance.sum():.0f}")
        c.metric(f"Expected profit ({money})", f"{chosen.expected_profit.sum():,.0f}")
        st.caption(f"{worth} clients are worth more than the cost of calling them. "
                   "These are estimates from old data, and the money values are your own assumptions.")
        st.line_chart(clients.expected_profit.cumsum().rename("total expected profit"),
                      color="#7A2E3B",
                      x_label="clients called (best first)", y_label=money)
        st.subheader("Compare strategies")
        plans = {"Call everyone": len(clients), "Top 20%": round(len(clients) * .2),
                 "Top 10%": round(len(clients) * .1), "Suggested": n}
        rows = [{"strategy": k, "calls": m, "expected subscribers": round(clients.chance.head(m).sum(), 1),
                 "cost": m * cost, "revenue": round(clients.chance.head(m).sum() * value),
                 "net profit": round(clients.expected_profit.head(m).sum()),
                 "within limits": "yes" if m <= hours and m * cost <= budget else "no"} for k, m in plans.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.subheader("Call list")
        st.dataframe(chosen)
        st.download_button("Download call list", chosen.to_csv(index=False), "call_list.csv")

with groups:
    st.write("Four groups found by K-Means **without** using the answer. Subscription rate was checked afterwards.")
    t = pd.read_csv(Path(__file__).parent / "data" / "segments.csv", index_col="segment")
    st.bar_chart(t.subscribed * 100, color="#7A2E3B", x_label="segment", y_label="subscribed %")
    t["median_balance"] = (t.median_balance * rate).round()
    st.dataframe(t.rename(columns={"median_balance": f"median_balance ({money})"}).T)
    st.markdown("""
- **0:** low or negative balance, more loans. Lowest subscription.
- **1:** younger, mostly new contacts.
- **2:** older, fewer housing loans.
- **3:** contacted before. Highest subscription.
""")
    st.caption("The groups overlap a lot (silhouette 0.17), so read them as descriptions, not strict types.")

with check:
    st.write("Results on 9,043 clients the model never trained on.")
    a, b, c = st.columns(3)
    a.metric("ROC-AUC", f"{saved['metrics']['auc']:.2f}")
    b.metric("Recall", f"{saved['metrics']['recall']:.2f}")
    c.metric("Precision", f"{saved['metrics']['precision']:.2f}")
    for name in ["gains", "calibration"]:
        st.image(str(Path(__file__).parent / "images" / f"{name}.png"))
    st.warning("On the most recent 20% of records ROC-AUC fell to 0.68. Check the model on new data before using it.")

st.markdown("""
<style>
.card {background:#26282C; border-radius:4px; text-align:center; padding:1.6rem 1rem; margin-top:2.5rem;
  font-family:Georgia,serif; color:#D6D7DA;}
.card .name {color:#fff; font-size:1.3rem;}
.card a {display:inline-block; margin:.9rem .3rem .6rem; padding:.35rem 1.1rem; border:1px solid #6B6F77;
  color:#fff !important; text-decoration:none; border-radius:3px; font-family:sans-serif; font-size:.9rem;}
.card a:hover {background:#7A2E3B; border-color:#7A2E3B;}
</style>
<div class="card">
<div class="name">Ibrahim Zakaria Rayan</div>
<div>Data Science student · Let’s get in touch</div>
<a href="mailto:iprahimrayan553@gmail.com">Email</a>
<a href="https://github.com/Ibrhim34" target="_blank">GitHub</a>
<a href="https://www.linkedin.com/in/ibrahim-zakaria-92a761315" target="_blank">LinkedIn</a>
<div style="font-size:.8rem; color:#9A9DA3">Entries are not saved by this app. © 2026 Ibrahim Zakaria Rayan. All rights reserved.</div>
</div>
""", unsafe_allow_html=True)
