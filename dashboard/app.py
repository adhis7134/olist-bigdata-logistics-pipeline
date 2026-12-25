from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Olist Big Data Logistics Analytics",
    layout="wide",
)

GOLD_DIR = Path("data/gold")


@st.cache_data
def load_gold_data() -> dict[str, pd.DataFrame]:
    files = {
        "state": "gold_state_logistics_kpi.csv",
        "monthly": "gold_monthly_trend_kpi.csv",
        "delay_review": "gold_delay_vs_review_impact.csv",
        "corridor": "gold_route_corridor_kpi.csv",
        "category": "gold_category_logistics_kpi.csv",
        "ml_comp": "ml_model_comparison.csv",
        "ml_cm": "ml_confusion_matrices.csv",
        "ml_fi": "ml_feature_importance_top15.csv",
    }
    return {k: pd.read_csv(GOLD_DIR / fname) for k, fname in files.items()}


def main() -> None:
    data = load_gold_data()
    df_state = data["state"]
    df_monthly = data["monthly"]
    df_delay = data["delay_review"]
    df_corridor = data["corridor"]
    df_cat = data["category"]
    df_ml = data["ml_comp"]
    df_cm = data["ml_cm"]
    df_fi = data["ml_fi"]

    with st.sidebar:
        st.title("Arsitektur Pipeline")
        st.markdown(
            """
            **Data Sources (120.4 MB)**
            - 8 CSV Transaksi & Geo -> **Hadoop HDFS** (`/olist/raw`)
            - 99,224 Ulasan JSON -> **MongoDB** (`order_reviews`)

            **Processing & Storage**
            - ETL + Haversine -> **PySpark 3.5.8**
            - Silver Layer -> **HDFS Parquet** (`12.0 MB`, kompresi ~90%)
            - Analytics -> **Spark SQL** (5 Tabel Gold)
            - Predictive ML -> **Spark MLlib** (`GBTClassifier`)
            """
        )
        st.divider()
        state_filter = st.multiselect(
            "Filter Negara Bagian (Tab Geografis):",
            options=sorted(df_state["customer_state"].unique()),
            default=[],
            help="Kosongkan untuk menampilkan semua 27 negara bagian.",
        )

    st.title("Olist E-Commerce Big Data Logistics & Delay Risk Dashboard")
    st.caption(
        "End-to-end Big Data Pipeline: Hadoop HDFS + MongoDB + Apache Spark (ETL, Spark SQL, Spark MLlib)"
    )

    total_orders = int(df_state["total_orders"].sum())
    total_late = int(df_state["late_orders"].sum())
    overall_late_rate = (total_late / total_orders) * 100
    weighted_review = (df_delay["order_count"] * df_delay["avg_review_score"]).sum() / df_delay["order_count"].sum()
    best_model = df_ml.iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pesanan Bersih (Silver)", f"{total_orders:,}")
    c2.metric("Tingkat Keterlambatan", f"{overall_late_rate:.2f}%", f"{total_late:,} pesanan", delta_color="inverse")
    c3.metric("Rata-rata Rating (MongoDB)", f"{weighted_review:.2f} / 5.00")
    c4.metric("Model Terbaik (MLlib)", best_model["model"], f"ROC-AUC {best_model['roc_auc']:.4f}")
    c5.metric("Recall Risiko Telat", f"{best_model['recall_late']*100:.1f}%", f"PR-AUC {best_model['pr_auc']:.4f}")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Tren Bulanan",
            "Dampak Ulasan (HDFS + MongoDB)",
            "Geografis & Bottleneck Rute",
            "Evaluasi Spark MLlib",
        ]
    )

    with tab1:
        st.subheader("Tren Volume Pesanan & Tingkat Keterlambatan Bulanan")
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Bar(
                x=df_monthly["purchase_year_month"],
                y=df_monthly["total_orders"],
                name="Total Pesanan",
                marker_color="#3B82F6",
                opacity=0.8,
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=df_monthly["purchase_year_month"],
                y=df_monthly["late_rate_pct"],
                name="Tingkat Keterlambatan (%)",
                mode="lines+markers",
                line=dict(color="#EF4444", width=3),
            ),
            secondary_y=True,
        )
        fig_trend.update_layout(
            height=430,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_trend.update_yaxes(title_text="Jumlah Pesanan", secondary_y=False)
        fig_trend.update_yaxes(title_text="Late Rate (%)", secondary_y=True)
        st.plotly_chart(fig_trend, width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            fig_gmv = px.area(
                df_monthly,
                x="purchase_year_month",
                y="total_gmv_brl",
                title="Total GMV Bulanan (BRL)",
                markers=True,
                color_discrete_sequence=["#10B981"],
            )
            fig_gmv.update_layout(height=340, xaxis_title="Bulan", yaxis_title="GMV (BRL)")
            st.plotly_chart(fig_gmv, width="stretch")

        with col_b:
            fig_dur = px.line(
                df_monthly,
                x="purchase_year_month",
                y="avg_delivery_days",
                title="Rata-rata Durasi Pengiriman (Hari)",
                markers=True,
                color_discrete_sequence=["#F59E0B"],
            )
            fig_dur.update_layout(height=340, xaxis_title="Bulan", yaxis_title="Hari")
            st.plotly_chart(fig_dur, width="stretch")

    with tab2:
        st.subheader("Korelasi Ketepatan Pengiriman (HDFS) vs Kepuasan & Komentar (MongoDB)")

        col1, col2 = st.columns(2)
        with col1:
            fig_score = px.bar(
                df_delay,
                x="delivery_timeliness_bucket",
                y="avg_review_score",
                text="avg_review_score",
                color="avg_review_score",
                color_continuous_scale="RdYlGn",
                range_color=[1.5, 4.5],
                title="Rata-rata Skor Ulasan berdasarkan Ketepatan Pengiriman",
            )
            fig_score.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_score.update_layout(height=400, xaxis_title="", yaxis_title="Rata-rata Skor (1-5)", yaxis_range=[0, 5.2])
            st.plotly_chart(fig_score, width="stretch")

        with col2:
            fig_comp = go.Figure()
            fig_comp.add_trace(
                go.Bar(
                    x=df_delay["delivery_timeliness_bucket"],
                    y=df_delay["low_rating_1_2_pct"],
                    name="Rating Rendah 1-2 Bintang (%)",
                    marker_color="#EF4444",
                    text=df_delay["low_rating_1_2_pct"].map(lambda x: f"{x:.1f}%"),
                    textposition="outside",
                )
            )
            fig_comp.add_trace(
                go.Scatter(
                    x=df_delay["delivery_timeliness_bucket"],
                    y=df_delay["comment_rate_pct"],
                    name="Tingkat Penulisan Komentar MongoDB (%)",
                    mode="lines+markers+text",
                    text=df_delay["comment_rate_pct"].map(lambda x: f"{x:.1f}%"),
                    textposition="top center",
                    line=dict(color="#1D4ED8", width=3),
                )
            )
            fig_comp.update_layout(
                title="Lonjakan Rating Rendah & Komentar Pelanggan saat Paket Terlambat",
                height=400,
                yaxis_title="Persentase (%)",
                yaxis_range=[0, 95],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_comp, width="stretch")

        st.dataframe(df_delay, width="stretch", hide_index=True)

    with tab3:
        state_view = df_state[df_state["customer_state"].isin(state_filter)] if state_filter else df_state

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_state = px.bar(
                state_view.head(15).sort_values("late_rate_pct"),
                x="late_rate_pct",
                y="customer_state",
                orientation="h",
                color="avg_distance_km",
                color_continuous_scale="YlOrRd",
                text="late_rate_pct",
                title="Top 15 Negara Bagian dengan Tingkat Keterlambatan Tertinggi",
                hover_data=["total_orders", "avg_delivery_days", "avg_review_score"],
            )
            fig_state.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_state.update_layout(height=450, xaxis_title="Late Rate (%)", yaxis_title="Negara Bagian")
            st.plotly_chart(fig_state, width="stretch")

        with col_s2:
            fig_corr = px.scatter(
                df_corridor,
                x="avg_distance_km",
                y="late_rate_pct",
                size="total_orders",
                color="avg_review_score",
                text="route_corridor",
                color_continuous_scale="RdYlGn",
                title="Peta Bottleneck Koridor Rute (>=200 Pesanan) - Ukuran = Volume",
                hover_data=["total_orders", "avg_delivery_days"],
            )
            fig_corr.update_traces(textposition="top center", textfont_size=10)
            fig_corr.update_layout(
                height=450,
                xaxis_title="Rata-rata Jarak Haversine (km)",
                yaxis_title="Late Rate (%)",
            )
            st.plotly_chart(fig_corr, width="stretch")

        st.subheader("Top 15 Kategori Produk & Karakteristik Logistik")
        fig_cat = px.bar(
            df_cat.sort_values("late_rate_pct", ascending=False),
            x="primary_category",
            y="late_rate_pct",
            color="avg_weight_g",
            text="late_rate_pct",
            color_continuous_scale="Blues",
            hover_data=["total_orders", "avg_freight_to_price_pct", "avg_delivery_days"],
        )
        fig_cat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_cat.update_layout(height=380, xaxis_title="Kategori Produk", yaxis_title="Late Rate (%)")
        st.plotly_chart(fig_cat, width="stretch")

    with tab4:
        st.subheader("Benchmark 3 Algoritma Klasifikasi Spark MLlib (Balanced Class Weighting)")

        ml_melt = df_ml.melt(
            id_vars="model",
            value_vars=["roc_auc", "pr_auc", "f1_late", "recall_late", "precision_late"],
            var_name="metric",
            value_name="score",
        )
        fig_ml = px.bar(
            ml_melt,
            x="metric",
            y="score",
            color="model",
            barmode="group",
            text="score",
            title="Perbandingan Metrik Evaluasi pada Data Uji (19,114 Pesanan)",
            color_discrete_sequence=["#2563EB", "#10B981", "#F59E0B"],
        )
        fig_ml.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_ml.update_layout(height=400, xaxis_title="Metrik", yaxis_title="Skor", yaxis_range=[0, 1.0])
        st.plotly_chart(fig_ml, width="stretch")

        col_m1, col_m2 = st.columns([3, 2])
        with col_m1:
            fig_fi = px.bar(
                df_fi.sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                text="importance",
                title="Top 15 Fitur Paling Berpengaruh (GBTClassifier)",
                color="importance",
                color_continuous_scale="Viridis",
            )
            fig_fi.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_fi.update_layout(height=460, xaxis_title="Feature Importance", yaxis_title="")
            st.plotly_chart(fig_fi, width="stretch")

        with col_m2:
            st.markdown("#### Confusion Matrix - GBTClassifier")
            gbt_cm = df_cm[df_cm["model"] == best_model["model"]].iloc[0]
            cm_matrix = [[int(gbt_cm["tn"]), int(gbt_cm["fp"])], [int(gbt_cm["fn"]), int(gbt_cm["tp"])]]
            fig_cm = px.imshow(
                cm_matrix,
                text_auto=True,
                x=["Pred: On-Time (0)", "Pred: Late (1)"],
                y=["Actual: On-Time (0)", "Actual: Late (1)"],
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_cm.update_layout(height=300, coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")

            st.markdown("#### Ringkasan Metrik Lengkap")
            st.dataframe(df_ml, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
