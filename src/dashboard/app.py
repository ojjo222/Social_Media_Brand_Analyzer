from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = "http://localhost:8000"


def extract_api_error(response: requests.Response) -> str:
    """Extract a readable backend error message from a FastAPI HTTP error response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return f"HTTP {response.status_code}: {payload['detail']}"
    except Exception:
        pass
    return f"HTTP {response.status_code}: {response.text or response.reason}"


def build_batch_payload(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build API batch payload from a DataFrame while safely handling missing values."""
    comments: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_text = row["text"] if "text" in df.columns else row.get("comment", "")
        if pd.isna(raw_text) or not str(raw_text).strip():
            continue
        item: Dict[str, Any] = {"text": str(raw_text)}
        if "platform" in df.columns and pd.notna(row["platform"]):
            plat = str(row["platform"]).strip()
            if plat:
                item["platform"] = plat
        if "brand" in df.columns and pd.notna(row["brand"]):
            brand = str(row["brand"]).strip()
            if brand:
                item["brand"] = brand
        comments.append(item)
    return comments


def normalize_results_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize cluster/sentiment columns so API responses and exported CSVs work uniformly."""
    out = df.copy()
    if "original_text" not in out.columns and "comment" in out.columns:
        out["original_text"] = out["comment"]
    if "sentiment" in out.columns:
        out["sentiment"] = out["sentiment"].astype(str).str.lower()
        out["is_negative"] = out["sentiment"] == "negative"
        if "is_out_of_domain" not in out.columns:
            out["is_out_of_domain"] = out["sentiment"] == "out_of_domain"
    if "is_out_of_domain" in out.columns:
        out["is_out_of_domain"] = out["is_out_of_domain"].fillna(False).astype(bool)
    else:
        out["is_out_of_domain"] = False
    if "needs_review" in out.columns:
        out["needs_review"] = out["needs_review"].fillna(False).astype(bool)
    else:
        out["needs_review"] = out["is_out_of_domain"]
    if "input_status" not in out.columns:
        out["input_status"] = out.apply(
            lambda r: "out_of_domain"
            if r["is_out_of_domain"]
            else ("needs_review" if r["needs_review"] else "valid"),
            axis=1,
        )
    if "complaint_cluster" not in out.columns:
        if "cluster_id" in out.columns:
            out["complaint_cluster"] = out["cluster_id"]
        elif "cluster" in out.columns:
            out["complaint_cluster"] = out["cluster"]
    if "complaint_category" not in out.columns and "cluster" in out.columns:
        out["complaint_category"] = out["cluster"]
    return out


def filter_negative_complaints(df: pd.DataFrame) -> pd.DataFrame:
    """Return only genuinely negative, in-domain rows that have a non-empty complaint category."""
    if df.empty or "sentiment" not in df.columns or "complaint_category" not in df.columns:
        return df.iloc[0:0]
    norm = normalize_results_df(df)
    neg_mask = (norm["sentiment"] == "negative") & (~norm["is_out_of_domain"])
    cat_series = norm["complaint_category"]
    valid_cat = cat_series.notna() & (~cat_series.astype(str).isin(["None", "nan", ""]))
    return norm[neg_mask & valid_cat]


def check_api_status() -> bool:
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def analyze_single(text: str, platform: Optional[str] = None, brand: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    payload: Dict[str, Any] = {"text": text}
    if platform and platform.strip():
        payload["platform"] = platform.strip()
    if brand and brand.strip():
        payload["brand"] = brand.strip()
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        if response.status_code >= 400:
            return None, extract_api_error(response)
        return response.json(), None
    except requests.exceptions.RequestException as exc:
        return None, f"Backend connection error: {exc}"


def analyze_batch(df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    comments = build_batch_payload(df)
    if not comments:
        return [], "No valid non-empty comments found in the selected dataset."
    try:
        response = requests.post(f"{API_URL}/predict/batch", json={"comments": comments}, timeout=120)
        if response.status_code >= 400:
            return [], extract_api_error(response)
        payload = response.json()
        results = payload.get("results", [])
        if not results:
            return [], "Backend returned an empty result list."
        return results, None
    except requests.exceptions.RequestException as exc:
        return [], f"Backend connection error: {exc}"


def fetch_clusters() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        response = requests.get(f"{API_URL}/clusters", timeout=5)
        if response.status_code >= 400:
            return [], extract_api_error(response)
        return response.json().get("clusters", []), None
    except requests.exceptions.RequestException as exc:
        return [], f"Backend connection error: {exc}"


def fetch_model_info() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        response = requests.get(f"{API_URL}/model/info", timeout=2)
        if response.status_code >= 400:
            return None, extract_api_error(response)
        return response.json(), None
    except requests.exceptions.RequestException as exc:
        return None, f"Backend connection error: {exc}"


def render_app():
    st.set_page_config(page_title="Brand Sentiment Analyzer", layout="wide")

    if "batch_results" not in st.session_state:
        st.session_state.batch_results = pd.DataFrame()

    with st.sidebar:
        st.title("Brand Sentiment Analyzer")
        api_online = check_api_status()
        if api_online:
            st.success("API: Connected")
            model_info, info_err = fetch_model_info()
            if info_err:
                st.error(f"Model Info Error: {info_err}")
            elif model_info:
                sent_loaded = model_info.get("sentiment_model_loaded", False)
                clust_loaded = model_info.get("clustering_model_loaded", False)
                sent_type = model_info.get("sentiment_model_type", "Unknown")
                sent_ver = model_info.get("sentiment_model_version")
                clust_method = model_info.get("clustering_method") or "ComplaintClusterer"
                demo_only = model_info.get("sentiment_demo_only", False)
                ml_ready = model_info.get("ml_ready", sent_loaded and clust_loaded)

                if ml_ready:
                    st.success("ML Pipeline: Ready")
                else:
                    st.warning("ML Pipeline: Not Ready")

                if sent_loaded:
                    ver_suffix = f" ({sent_ver})" if sent_ver else ""
                    st.caption(f"Sentiment Model: **{sent_type}{ver_suffix}** (Loaded)")
                    if demo_only:
                        st.warning("DEMO_ONLY baseline active (trained on synthetic data).")
                else:
                    st.error(f"Sentiment Model ({sent_type}): **Not Loaded** (artifacts missing)")

                if clust_loaded:
                    st.caption(f"Clustering Model: **{clust_method}** (Loaded)")
                else:
                    st.error("Clustering Model: **Not Loaded** (artifacts missing)")
        else:
            st.error("API: Disconnected")

        st.markdown("### Data Loading")
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded_file is not None:
            if st.button("Process Uploaded CSV"):
                df = pd.read_csv(uploaded_file)
                with st.spinner("Analyzing comments..."):
                    results, err = analyze_batch(df)
                    if err:
                        st.error(f"Batch analysis failed: {err}")
                    else:
                        st.session_state.batch_results = normalize_results_df(pd.DataFrame(results))
                        st.success(f"Processed {len(results)} comments!")

        if st.button("Load Sample Data"):
            sample_path = Path("data/synthetic/comments.csv")
            if sample_path.exists():
                df = pd.read_csv(sample_path)
                with st.spinner("Analyzing sample data..."):
                    results, err = analyze_batch(df)
                    if err:
                        st.error(f"Sample analysis failed: {err}")
                    else:
                        st.session_state.batch_results = normalize_results_df(pd.DataFrame(results))
                        st.success(f"Processed {len(results)} comments!")
            else:
                st.error("Sample data not found.")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview",
        "Complaint Analysis",
        "Platform & Brand",
        "Single Analysis",
        "Batch Results",
    ])

    results_df = normalize_results_df(st.session_state.batch_results)

    with tab1:
        st.header("Overview")
        if not results_df.empty and "sentiment" in results_df.columns:
            total = len(results_df)
            ood = int(results_df["is_out_of_domain"].sum())
            review = int(results_df["needs_review"].sum())
            pos = int((results_df["sentiment"] == "positive").sum())
            neg = int((results_df["sentiment"] == "negative").sum())
            neu = int((results_df["sentiment"] == "neutral").sum())
            avg_conf = (
                float(results_df["sentiment_confidence"].mean())
                if "sentiment_confidence" in results_df.columns
                else None
            )

            col1, col2, col3, col4, col5, col6, col7, col8 = st.columns(8)
            col1.metric("Total Comments", total)
            col2.metric("Positive %", f"{(pos / total * 100):.1f}%")
            col3.metric("Negative %", f"{(neg / total * 100):.1f}%")
            col4.metric("Valid Neutral %", f"{(neu / total * 100):.1f}%")
            col5.metric("Out-of-Domain", ood)
            col6.metric("Needs Review", review)
            col7.metric("Negative Complaints", neg)
            col8.metric("Avg Confidence", f"{avg_conf:.3f}" if avg_conf is not None else "N/A")

            pie_names = ["Positive", "Negative", "Valid Neutral"]
            pie_vals = [pos, neg, neu]
            pie_colors = ["#2ca02c", "#d62728", "#1f77b4"]
            if ood > 0:
                pie_names.append("Out of Domain")
                pie_vals.append(ood)
                pie_colors.append("#7f7f7f")

            fig = px.pie(
                values=pie_vals,
                names=pie_names,
                title="Sentiment & Domain Validity Distribution",
                color_discrete_sequence=pie_colors,
            )
            st.plotly_chart(fig, use_container_width=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=(neg / total) * 100,
                title={"text": "Negative Feedback % (Verified In-Domain)"},
                gauge={"axis": {"range": [None, 100]}, "bar": {"color": "red"}},
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)
        else:
            st.info("No data available. Please load data from the sidebar.")

    with tab2:
        st.header("Complaint Analysis")
        complaints = filter_negative_complaints(results_df)
        if not complaints.empty:
            if "clustering_status" in complaints.columns:
                uncertain_cnt = int((complaints["clustering_status"] == "uncertain").sum())
                if uncertain_cnt > 0:
                    st.warning(
                        f"{uncertain_cnt} negative complaint(s) had low centroid similarity or ambiguous category margin "
                        "and were routed to `Uncategorized / Low Confidence` (`needs_review`)."
                    )
            cat_counts = complaints["complaint_category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            fig_bar = px.bar(cat_counts, x="Category", y="Count", title="Complaint Categories")
            st.plotly_chart(fig_bar, use_container_width=True)

            st.subheader("Cluster Details")
            clusters, cluster_err = fetch_clusters()
            if cluster_err:
                st.warning(f"Could not load cluster metadata from backend: {cluster_err}")
            if clusters and "complaint_cluster" in complaints.columns:
                for c in clusters:
                    cid = c.get("cluster_id")
                    c_name = c.get("name", f"Cluster {cid}")
                    keywords = c.get("keywords", "")
                    c_complaints = complaints[complaints["complaint_cluster"] == cid]
                    c_size = len(c_complaints)
                    st.markdown(f"##### Cluster {cid}: {c_name} ({c_size} complaints)")
                    if keywords:
                        st.caption(f"Top terms: {keywords}")
                    if not c_complaints.empty:
                        for ex in c_complaints["original_text"].head(3):
                            st.markdown(f"- {ex}")
            else:
                for cat in cat_counts["Category"]:
                    st.markdown(f"##### {cat}")
                    examples = complaints[complaints["complaint_category"] == cat]["original_text"].head(3)
                    for ex in examples:
                        st.markdown(f"- {ex}")
        else:
            st.info("No negative complaints found in the dataset.")

    with tab3:
        st.header("Platform & Brand")
        if not results_df.empty:
            col1, col2 = st.columns(2)
            with col1:
                if "platform" in results_df.columns:
                    plat_series = results_df["platform"].fillna("Unknown")
                    plat_counts = plat_series.value_counts().reset_index()
                    plat_counts.columns = ["Platform", "Count"]
                    fig_plat = px.pie(plat_counts, values="Count", names="Platform", title="Platform Distribution")
                    st.plotly_chart(fig_plat, use_container_width=True)
            with col2:
                if "brand" in results_df.columns and "sentiment" in results_df.columns:
                    brand_df = results_df.copy()
                    brand_df["brand"] = brand_df["brand"].fillna("Unknown")
                    brand_sent = brand_df.groupby(["brand", "sentiment"]).size().reset_index(name="Count")
                    fig_brand = px.bar(
                        brand_sent, x="brand", y="Count", color="sentiment",
                        title="Brand-wise Sentiment", barmode="group",
                    )
                    st.plotly_chart(fig_brand, use_container_width=True)

            neg_complaints = filter_negative_complaints(results_df)
            if not neg_complaints.empty and "brand" in neg_complaints.columns:
                bc_df = neg_complaints.copy()
                bc_df["brand"] = bc_df["brand"].fillna("Unknown")
                brand_cat = bc_df.groupby(["brand", "complaint_category"]).size().reset_index(name="Count")
                fig_brand_comp = px.bar(
                    brand_cat, x="brand", y="Count", color="complaint_category",
                    title="Brand-wise Negative Complaint Categories", barmode="stack",
                )
                st.plotly_chart(fig_brand_comp, use_container_width=True)
        else:
            st.info("No data available.")

    with tab4:
        st.header("Single Analysis")
        with st.form("single_analysis"):
            text_input = st.text_area("Enter comment:")
            platform_input = st.text_input("Platform (optional):")
            brand_input = st.text_input("Brand (optional):")
            submitted = st.form_submit_button("Analyze")

            if submitted:
                if not text_input or not text_input.strip():
                    st.warning("Please enter a non-empty comment.")
                else:
                    with st.spinner("Analyzing..."):
                        res, err = analyze_single(text_input, platform_input, brand_input)
                        if err:
                            st.error(f"Backend/Model Error: {err}")
                        elif res:
                            is_ood = bool(res.get("is_out_of_domain", False))
                            needs_review = bool(res.get("needs_review", False))
                            reasons = res.get("review_reasons") or []
                            clust_status = res.get("clustering_status") or "unknown"

                            if is_ood:
                                st.error(
                                    f"Out-of-Domain Input (`{', '.join(reasons) or 'invalid domain'}`). "
                                    "Excluded from sentiment counts and complaint clustering."
                                )
                            elif needs_review:
                                st.warning(
                                    f"Needs Human Review (`{', '.join(reasons) or 'low_confidence'}`). "
                                    "Note: sarcasm/ambiguity cues are triage hints only."
                                )
                            else:
                                st.success("Valid In-Domain Prediction")

                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Final Sentiment", str(res.get("sentiment", "N/A")).upper())
                            m2.metric("Confidence", f"{float(res.get('sentiment_confidence', 0.0)):.4f}")
                            m3.metric("Input Status", str(res.get("input_status", "valid")))
                            m4.metric("Clustering Status", str(clust_status))

                            if is_ood:
                                st.info(
                                    f"Diagnostic Raw Model Output: `{res.get('raw_sentiment')}` "
                                    f"(confidence={res.get('raw_confidence')}, domain_similarity={res.get('domain_similarity')})"
                                )
                            elif res.get("is_negative"):
                                st.info(
                                    f"Complaint Category: **{res.get('complaint_category')}** "
                                    f"(cluster={res.get('complaint_cluster')}, similarity={res.get('cluster_similarity')})"
                                )

                            with st.expander("Full JSON Response"):
                                st.json(res)

    with tab5:
        st.header("Batch Results")
        if not results_df.empty:
            col_f1, col_f2, col_f3, col_f4 = st.columns(4)
            filtered_df = results_df.copy()
            with col_f1:
                if "input_status" in results_df.columns:
                    statuses = ["All"] + sorted([str(s) for s in results_df["input_status"].dropna().unique()])
                    selected_status = st.selectbox("Filter by Input Status", statuses)
                    if selected_status != "All":
                        filtered_df = filtered_df[filtered_df["input_status"] == selected_status]
            with col_f2:
                if "sentiment" in results_df.columns:
                    sentiments = ["All"] + sorted([str(s) for s in results_df["sentiment"].dropna().unique()])
                    selected_sentiment = st.selectbox("Filter by Sentiment", sentiments)
                    if selected_sentiment != "All":
                        filtered_df = filtered_df[filtered_df["sentiment"] == selected_sentiment]
            with col_f3:
                if "platform" in results_df.columns:
                    platforms = ["All"] + sorted([str(p) for p in results_df["platform"].dropna().unique()])
                    selected_platform = st.selectbox("Filter by Platform", platforms)
                    if selected_platform != "All":
                        filtered_df = filtered_df[filtered_df["platform"] == selected_platform]
            with col_f4:
                if "brand" in results_df.columns:
                    brands = ["All"] + sorted([str(b) for b in results_df["brand"].dropna().unique()])
                    selected_brand = st.selectbox("Filter by Brand", brands)
                    if selected_brand != "All":
                        filtered_df = filtered_df[filtered_df["brand"] == selected_brand]

            st.dataframe(filtered_df, use_container_width=True)
            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results as CSV",
                data=csv_data,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv",
            )
        else:
            st.info("No data available.")


if __name__ == "__main__":
    render_app()
