from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).resolve().parent / "outputs" / "bi_exports"
st.set_page_config(page_title="Claims Intelligence", page_icon="📊", layout="wide")
st.markdown("""
<style>
.stApp{background:#0B1220;color:#E8EEF7}
section[data-testid="stSidebar"]{background:#101B2B}
.block-container{padding-top:1.5rem;max-width:1500px}
[data-testid="stMetric"]{background:#121D2E;border:1px solid #26364B;padding:16px;border-radius:12px}
[data-testid="stMetricLabel"]{color:#9AA9BC}
[data-testid="stMetricValue"]{color:#F4F7FB}
h1,h2,h3{color:#F4F7FB}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load(name):
    p=DATA/name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

def num(df,col):
    return pd.to_numeric(df[col],errors="coerce").fillna(0) if col in df else pd.Series(0,index=df.index)

def flag(s):
    return s.astype(str).str.lower().isin(["true","1","yes"])

claims=load("claims_scored.csv")
monthly=load("monthly_trend.csv")
reasons=load("rejection_by_reason.csv")
anomalies=load("anomalies.csv")
providers=load("provider_billing_vs_peers.csv")
tiers=load("risk_tiers.csv")
importance=load("feature_importance.csv")
dq=load("dq_report.csv")
variants=load("process_variants.csv")
bottlenecks=load("bottlenecks.csv")
nlp=load("nlp_extraction_eval.csv")
outside=load("claims_outside_coverage.csv")
auth=load("high_cost_without_auth.csv")

st.sidebar.markdown("## ◈ CLAIMS INTELLIGENCE")
st.sidebar.caption("Healthcare claims • AI analytics")
page=st.sidebar.radio("WORKSPACE",["Executive Overview","Fraud & Provider Monitoring","AI Model Performance","Operations & Data Quality"])
st.sidebar.divider()
st.sidebar.caption("Synthetic project dataset • outputs/bi_exports")
st.title("Claims Intelligence Dashboard")
st.caption("Claims analytics • Rejection prediction • Provider anomaly monitoring")

if claims.empty:
    st.error("CSV exports not found. Run python run_pipeline.py from the project root.")
    st.stop()

filtered=claims.copy()
if "risk_tier" in filtered:
    opts=sorted(filtered.risk_tier.dropna().astype(str).unique())
    chosen=st.sidebar.multiselect("Risk tier",opts,default=opts)
    filtered=filtered[filtered.risk_tier.astype(str).isin(chosen)]
if "status" in filtered:
    opts=sorted(filtered.status.dropna().astype(str).unique())
    chosen=st.sidebar.multiselect("Claim status",opts,default=opts)
    filtered=filtered[filtered.status.astype(str).isin(chosen)]

if page=="Executive Overview":
    st.subheader("Executive overview")
    total=len(filtered)
    rejected=int(filtered.status.astype(str).str.lower().str.contains("reject").sum()) if "status" in filtered else 0
    risk=num(filtered,"rejection_risk").mean()
    billed=num(filtered,"billed_amount").sum()
    k=st.columns(4)
    k[0].metric("Claims",f"{total:,}")
    k[1].metric("Rejected claims",f"{rejected:,}")
    k[2].metric("Rejection rate",f"{(rejected/total*100 if total else 0):.1f}%")
    k[3].metric("Total billed",f"₹{billed:,.0f}")
    a,b=st.columns([1.5,1])
    with a:
        st.markdown("### Monthly claims trend")
        if not monthly.empty and "month" in monthly:
            cols=[x for x in ["n_claims","rejection_rate_pct"] if x in monthly]
            if cols:
                m=monthly.melt(id_vars="month",value_vars=cols,var_name="Metric",value_name="Value")
                f=px.line(m,x="month",y="Value",color="Metric",markers=True,template="plotly_dark",color_discrete_sequence=["#22C7B8","#8B9CF6"])
                f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(f,use_container_width=True)
        else: st.info("Monthly trend export is unavailable.")
    with b:
        st.markdown("### Rejections by reason")
        if not reasons.empty and {"rejection_reason","n_claims"}.issubset(reasons.columns):
            f=px.bar(reasons.sort_values("n_claims"),x="n_claims",y="rejection_reason",orientation="h",template="plotly_dark",color="n_claims",color_continuous_scale=["#245B69","#22C7B8"])
            f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",coloraxis_showscale=False)
            st.plotly_chart(f,use_container_width=True)
    st.markdown("### Claims sample")
    st.dataframe(filtered.head(25),use_container_width=True,hide_index=True)

elif page=="Fraud & Provider Monitoring":
    st.subheader("Fraud & provider monitoring")
    if not anomalies.empty:
        a=anomalies.copy()
        a["Flagged"]=flag(a.is_anomaly) if "is_anomaly" in a else False
        seeded=int(flag(a.is_seeded_fwa).sum()) if "is_seeded_fwa" in a else 0
        k=st.columns(3)
        k[0].metric("Providers analysed",f"{len(a):,}")
        k[1].metric("Flagged providers",f"{int(a.Flagged.sum()):,}")
        k[2].metric("Seeded FWA providers flagged",f"{seeded:,}")
        if "anomaly_score" in a:
            st.markdown("### Provider anomaly scores")
            f=px.bar(a.sort_values("anomaly_score",ascending=False).head(15),x="provider_id",y="anomaly_score",color="Flagged",template="plotly_dark",color_discrete_sequence=["#22C7B8","#F0A35E"])
            f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(f,use_container_width=True)
        st.dataframe(a.sort_values("anomaly_score",ascending=False) if "anomaly_score" in a else a,use_container_width=True,hide_index=True)
    if not providers.empty and "ratio_to_specialty_avg" in providers:
        st.markdown("### Billing compared with specialty peers")
        f=px.bar(providers.sort_values("ratio_to_specialty_avg",ascending=False),x="provider_id",y="ratio_to_specialty_avg",color="specialty" if "specialty" in providers else None,template="plotly_dark")
        f.add_hline(y=1,line_dash="dash",line_color="#22C7B8",annotation_text="Specialty average")
        f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(f,use_container_width=True)
        st.dataframe(providers,use_container_width=True,hide_index=True)
    st.warning("Anomaly flags are investigation signals, not proof of fraud. The dataset is synthetic.")

elif page=="AI Model Performance":
    st.subheader("AI model performance")
    if not tiers.empty and {"risk_tier","n_claims"}.issubset(tiers.columns):
        st.markdown("### Claim distribution by predicted risk tier")
        f=px.bar(tiers,x="risk_tier",y="n_claims",color="risk_tier",template="plotly_dark",color_discrete_sequence=["#22C7B8","#8B9CF6","#F0A35E"])
        f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",showlegend=False)
        st.plotly_chart(f,use_container_width=True)
        if "actual_rejection_rate" in tiers:
            f=px.bar(tiers,x="risk_tier",y="actual_rejection_rate",template="plotly_dark",color="actual_rejection_rate",color_continuous_scale=["#245B69","#22C7B8"])
            f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",coloraxis_showscale=False)
            st.plotly_chart(f,use_container_width=True)
    if not importance.empty and {"feature","importance"}.issubset(importance.columns):
        st.markdown("### Feature importance")
        f=px.bar(importance.sort_values("importance"),x="importance",y="feature",orientation="h",template="plotly_dark",color="importance",color_continuous_scale=["#245B69","#22C7B8"])
        f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",coloraxis_showscale=False)
        st.plotly_chart(f,use_container_width=True)
    st.info("Gradient Boosting benchmark: ROC-AUC ≈ 0.77 and PR-AUC ≈ 0.49 on the held-out synthetic test set. ROC-AUC is not accuracy.")
    st.caption("Experimental results on synthetic data; not validated real-world performance.")

else:
    st.subheader("Claims operations & data quality")
    if not variants.empty and {"variant","cases"}.issubset(variants.columns):
        st.markdown("### Process variants")
        f=px.bar(variants.sort_values("cases"),x="cases",y="variant",orientation="h",template="plotly_dark",color="cases",color_continuous_scale=["#245B69","#22C7B8"])
        f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",coloraxis_showscale=False)
        st.plotly_chart(f,use_container_width=True)
    if not bottlenecks.empty:
        st.markdown("### Workflow bottlenecks")
        col="mean" if "mean" in bottlenecks else "count"
        f=px.bar(bottlenecks.sort_values(col),x=col,y="activity",orientation="h",template="plotly_dark",color=col,color_continuous_scale=["#245B69","#22C7B8"])
        f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",coloraxis_showscale=False)
        st.plotly_chart(f,use_container_width=True)
        st.dataframe(bottlenecks,use_container_width=True,hide_index=True)
    if not dq.empty:
        st.markdown("### Data quality checks")
        if {"check","pass_rate"}.issubset(dq.columns):
            f=px.bar(dq,x="pass_rate",y="check",color="severity" if "severity" in dq else None,orientation="h",template="plotly_dark")
            f.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(f,use_container_width=True)
        st.dataframe(dq,use_container_width=True,hide_index=True)
    if not nlp.empty:
        st.markdown("### NLP extraction evaluation")
        st.dataframe(nlp,use_container_width=True,hide_index=True)
    x,y=st.columns(2)
    with x:
        st.markdown("### Claims outside coverage")
        st.dataframe(outside.head(15),use_container_width=True,hide_index=True) if not outside.empty else st.caption("No export available.")
    with y:
        st.markdown("### High-cost claims without authorization")
        st.dataframe(auth.head(15),use_container_width=True,hide_index=True) if not auth.empty else st.caption("No export available.")

st.divider()
st.caption("Claims Intelligence • Local interactive dashboard • Synthetic demonstration data")
