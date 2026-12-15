import os, subprocess, sys
import joblib, pandas as pd, plotly.express as px, streamlit as st

st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")

@st.cache_resource
def load():
    if not os.path.exists("outputs/model.joblib"):
        os.makedirs("outputs", exist_ok=True)
        subprocess.run([sys.executable, "pipeline.py"], check=True)
    b = joblib.load("outputs/model.joblib")

b, df, S = load()
names = b["item"].set_index("AttractionId").Attraction
st.title("Tourism Experience Analytics")
tab1, tab2 = st.tabs(["Plan a visit", "Insights"])

with tab1:
    uid = st.number_input("User ID (optional, 0 = new visitor)", 0, step=1)
    past = df[df.UserId == uid]
    if uid and past.empty:
        st.warning("User ID not found, treating as a new visitor.")
    loc, sub = {}, df
    if past.empty:
        for col, label in [("Continent", "Continent"), ("Region", "Region"), ("Country", "Country"), ("CityName", "City")]:
            pick = st.selectbox(label, sorted(sub[col].dropna().unique()))
            sub = sub[sub[col] == pick]
        loc = sub.iloc[0]
        visited = st.multiselect("Attractions already visited", names.index, format_func=names.get)
    else:
        loc = past.iloc[-1]
        visited = list(past.AttractionId.unique())
        st.write("Visited:", ", ".join(names[visited]))
    c1, c2, c3 = st.columns(3)
    year = c1.number_input("Visit year", 2013, 2030, 2022)
    month = c2.selectbox("Visit month", range(1, 13))
    pref = c3.selectbox("Preferred visit mode", ["Predict for me"] + [v for k, v in b["modes"].items() if k])
    types = st.multiselect("Attraction types (optional)", sorted(df.AttractionType.unique()))

    if st.button("Get predictions", type="primary"):
        n = len(past) if len(past) else len(visited)
        base = dict(ContinentId=loc.ContinentId, RegionId=loc.RegionId, CountryId=loc.CountryId, CityId=loc.CityId,
                    VisitYear=year, VisitMonth=month, user_n=n,
                    user_avg=past.Rating.mean() if len(past) else b["global_avg"],
                    **{f"user_share{m}": (past.VisitMode == m).mean() if len(past) else 0 for m in range(1, 6)})
        def feats(a):
            i, s = b["item"].set_index("AttractionId").loc[a], b["attr"].loc[a]
            return dict(base, AttractionId=a, AttractionTypeId=i.AttractionTypeId,
                        AttractionCityId=i.AttractionCityId, attr_n=s["count"], attr_avg=s["mean"])

        ranked = S.rank(visited, b["rec"])
        if types:
            ok = b["item"].merge(df[["AttractionTypeId", "AttractionType"]].drop_duplicates())
            ranked = ranked[ranked.index.isin(ok[ok.AttractionType.isin(types)].AttractionId)]
        top = list(ranked.index[:5])
        if not top:
            st.info("No unvisited attractions match those types.")
        else:
            X = pd.DataFrame([feats(a) for a in top])
            prob = b["clf"].predict_proba(X[b["CLF"]]).mean(0)
            labels = [b["modes"][c] for c in b["clf"].classes_]
            guess = labels[prob.argmax()]
            st.subheader(f"Likely visit mode: {guess}")
            st.bar_chart(pd.Series(prob, index=labels))
            mode = guess if pref == "Predict for me" else pref
            X["VisitMode"] = next(k for k, v in b["modes"].items() if v == mode)
            st.subheader("Recommended attractions")
            st.dataframe(pd.DataFrame({"Attraction": names[top].values,
                         "Predicted rating": b["reg"].predict(X[b["REG"]]).round(2)}), hide_index=True)

with tab2:
    def bar(col, title, n=10):
        g = df.groupby(col).Rating.agg(visits="count", avg_rating="mean").nlargest(n, "visits").reset_index()
        st.plotly_chart(px.bar(g, x="visits", y=col, color="avg_rating", orientation="h", title=title)
                        .update_yaxes(autorange="reversed"))
    bar("Attraction", "Popular attractions")
    bar("Region", "Top visitor regions")
    bar("AttractionType", "Attraction types")
    bar("VisitModeName", "User segments by visit mode")
    share = pd.crosstab(df.Continent, df.VisitModeName, normalize="index").round(2)
    st.plotly_chart(px.imshow(share, text_auto=True, title="Visit mode share by continent"))
    st.plotly_chart(px.line(df.groupby("VisitYear").size().rename("visits").reset_index(),
                            x="VisitYear", y="visits", title="Visits per year"))
