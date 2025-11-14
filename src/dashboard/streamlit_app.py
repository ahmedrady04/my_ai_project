# src/dashboard/streamlit_app.py

from __future__ import annotations

import datetime
import html
import json
from typing import List, Optional

import pandas as pd
import requests
import streamlit as st
from sqlalchemy.orm import Session

from src.config.settings import settings
from src.db.session import SessionLocal
from src.db.models import PredictionLog


def get_db_session() -> Session:
    return SessionLocal()


def fetch_predictions(
    db: Session,
    labels: Optional[List[str]] = None,
    sources: Optional[List[str]] = None,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    min_risk: float = 0.0,
    limit: int = 100,
) -> pd.DataFrame:
    query = db.query(PredictionLog)

    if labels:
        query = query.filter(PredictionLog.predicted_label.in_(labels))

    if sources:
        query = query.filter(PredictionLog.source.in_(sources))

    if start_date:
        start_dt = datetime.datetime.combine(start_date, datetime.time.min)
        query = query.filter(PredictionLog.created_at >= start_dt)

    if end_date:
        end_dt = datetime.datetime.combine(end_date, datetime.time.max)
        query = query.filter(PredictionLog.created_at <= end_dt)

    query = query.filter(PredictionLog.risk_score >= min_risk)
    query = query.order_by(PredictionLog.created_at.desc()).limit(limit)

    rows = query.all()
    if not rows:
        return pd.DataFrame()

    data = []
    for r in rows:
        data.append(
            {
                "id": r.id,
                "created_at": r.created_at,
                "source": r.source,
                "predicted_label": r.predicted_label,
                "risk_score": r.risk_score,
                "model_version": r.model_version,
                "input_text": r.input_text,
                "probabilities": r.probabilities or {},
                "spans": r.spans or [],
            }
        )
    return pd.DataFrame(data)


def call_predict_api(api_url: str, text: str, timeout: int = 15) -> dict:
    endpoint = api_url.rstrip("/") + "/predict"
    payload = {"text": text}
    resp = requests.post(endpoint, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def highlight_spans_html(text: str, spans: List[dict]) -> str:
    if not spans:
        return html.escape(text)

    spans_sorted = sorted(spans, key=lambda s: s.get("start_char", 0))
    result_parts = []
    cursor = 0
    text_len = len(text)

    for sp in spans_sorted:
        start = int(sp.get("start_char", 0))
        end = int(sp.get("end_char", 0))
        label = sp.get("label", "span")
        risk = float(sp.get("risk_score", 0.0))

        start = max(0, min(start, text_len))
        end = max(start, min(end, text_len))

        if end <= start:
            continue
        if start < cursor:
            continue

        if cursor < start:
            plain = html.escape(text[cursor:start])
            result_parts.append(plain)

        span_text = html.escape(text[start:end])

        bg_color = "#ffe082"
        if risk >= 0.8:
            bg_color = "#ff8a80"
        elif risk >= 0.6:
            bg_color = "#ffcc80"

        tooltip = f"{label} (risk={risk:.2f})"
        span_html = (
            f'<mark style="background-color:{bg_color}; padding:1px 3px;" '
            f'title="{html.escape(tooltip)}">{span_text}</mark>'
        )
        result_parts.append(span_html)
        cursor = end

    if cursor < text_len:
        result_parts.append(html.escape(text[cursor:]))

    return "".join(result_parts)


def main():
    st.set_page_config(
        page_title="Arabic Misinfo & Propaganda Detector",
        layout="wide",
    )

    st.title("📰 نظام كشف الأخبار المضلِّلة والدعاية - العربية")
    st.markdown(
        """
        يقوم هذا النظام بتحليل الأخبار والنصوص العربية وتصنيفها إلى:
        **حقيقي، مضلِّل، كاذب، دعائي** مع درجة خطورة *(Risk Score)*.
        """
    )

    st.sidebar.header("⚙️ الإعدادات")

    default_api_url = "http://localhost:8000"
    api_url = st.sidebar.text_input(
        "FastAPI URL",
        value=default_api_url,
        help="عنوان خدمة FastAPI (مثلاً http://localhost:8000)",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 فلاتر الاستكشاف")

    db = get_db_session()
    try:
        labels_df = (
            pd.read_sql(
                db.query(PredictionLog.predicted_label).distinct().statement,
                db.bind,
            )
            if db.bind is not None
            else pd.DataFrame()
        )
        sources_df = (
            pd.read_sql(
                db.query(PredictionLog.source).distinct().statement,
                db.bind,
            )
            if db.bind is not None
            else pd.DataFrame()
        )
    except Exception:
        labels_df = pd.DataFrame()
        sources_df = pd.DataFrame()

    label_options = (
        labels_df["predicted_label"].dropna().sort_values().tolist()
        if "predicted_label" in labels_df.columns
        else []
    )
    source_options = (
        sources_df["source"].dropna().sort_values().tolist()
        if "source" in sources_df.columns
        else []
    )

    selected_labels = st.sidebar.multiselect(
        "التصنيفات",
        options=label_options,
        default=label_options,
    )

    selected_sources = st.sidebar.multiselect(
        "المصادر",
        options=source_options,
        default=source_options,
    )

    today = datetime.date.today()
    default_start = today - datetime.timedelta(days=7)

    start_date = st.sidebar.date_input("من تاريخ", value=default_start)
    end_date = st.sidebar.date_input("إلى تاريخ", value=today)

    min_risk = st.sidebar.slider(
        "الحد الأدنى لدرجة الخطورة",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
    )

    limit_rows = st.sidebar.number_input(
        "الحد الأقصى لعدد السجلات",
        min_value=10,
        max_value=1000,
        value=200,
        step=10,
    )

    st.sidebar.markdown("---")
    st.sidebar.write(f"📦 قاعدة البيانات: `{settings.DATABASE_URL}`")

    tab_manual, tab_explore = st.tabs(
        ["🧪 تحليل نص يدويًا", "📚 استكشاف الأخبار المصنَّفة"]
    )

    with tab_manual:
        st.subheader("🧪 تحليل نص يدويًا")

        manual_text = st.text_area(
            "أدخل نصًا عربيًا (خبر، مقال، منشور...):",
            height=200,
            placeholder="اكتب أو الصق الخبر هنا...",
        )

        if st.button("تحليل النص", type="primary"):
            if not manual_text.strip():
                st.warning("يرجى إدخال نص أولاً.")
            else:
                with st.spinner("جاري الاتصال بنموذج التنبؤ..."):
                    try:
                        result = call_predict_api(api_url, manual_text)
                    except Exception as e:
                        st.error(f"حدث خطأ أثناء الاتصال بالـ API: {e}")
                    else:
                        st.success("تم التحليل بنجاح ✅")

                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("### النتيجة")
                            st.write(f"**التصنيف:** `{result.get('label', 'N/A')}`")
                            st.write(
                                f"**درجة الخطورة (Risk Score):** "
                                f"{result.get('risk_score', 0.0):.3f}"
                            )
                            st.write(
                                f"**إصدار النموذج:** `{result.get('model_version', 'unknown')}`"
                            )

                        with col2:
                            st.markdown("### احتمالات التصنيفات")
                            probs = result.get("probabilities", {})
                            if probs:
                                prob_df = (
                                    pd.DataFrame(
                                        {
                                            "التصنيف": list(probs.keys()),
                                            "الاحتمال": list(probs.values()),
                                        }
                                    )
                                    .sort_values("الاحتمال", ascending=False)
                                )
                                st.bar_chart(
                                    prob_df.set_index("التصنيف")["الاحتمال"]
                                )
                            else:
                                st.info("لا توجد احتمالات متاحة.")

                        with st.expander("النص الأصلي"):
                            st.write(manual_text)

    with tab_explore:
        st.subheader("📚 استكشاف الأخبار المصنَّفة")

        with st.spinner("جاري تحميل البيانات من قاعدة البيانات..."):
            try:
                df = fetch_predictions(
                    db=db,
                    labels=selected_labels or None,
                    sources=selected_sources or None,
                    start_date=start_date,
                    end_date=end_date,
                    min_risk=min_risk,
                    limit=int(limit_rows),
                )
            except Exception as e:
                st.error(f"تعذر تحميل البيانات من قاعدة البيانات: {e}")
                df = pd.DataFrame()

        if df.empty:
            st.info("لا توجد سجلات مطابقة للفلاتر الحالية.")
        else:
            st.markdown(f"**عدد السجلات المعروضة:** {len(df)}")

            display_cols = [
                "id",
                "created_at",
                "source",
                "predicted_label",
                "risk_score",
            ]
            st.dataframe(
                df[display_cols].sort_values("created_at", ascending=False),
                use_container_width=True,
            )

            st.markdown("---")
            st.markdown("### 🔍 تفاصيل سجل معيَّن")

            ids = df["id"].tolist()
            selected_id = st.selectbox("اختر ID من الجدول:", options=ids)

            selected_row = df[df["id"] == selected_id].iloc[0]

            st.write(
                f"**ID:** `{selected_row['id']}` | "
                f"**التاريخ:** `{selected_row['created_at']}` | "
                f"**المصدر:** `{selected_row['source']}`"
            )
            st.write(
                f"**التصنيف:** `{selected_row['predicted_label']}` | "
                f"**درجة الخطورة:** `{selected_row['risk_score']:.3f}`"
            )
            st.write(f"**إصدار النموذج:** `{selected_row['model_version']}`")

            with st.expander("النص الكامل"):
                st.write(selected_row["input_text"])

            probs = selected_row.get("probabilities", {})
            if isinstance(probs, str):
                try:
                    probs = json.loads(probs)
                except Exception:
                    probs = {}

            if probs:
                st.markdown("#### احتمالات التصنيفات")
                prob_df = (
                    pd.DataFrame(
                        {
                            "التصنيف": list(probs.keys()),
                            "الاحتمال": list(probs.values()),
                        }
                    )
                    .sort_values("الاحتمال", ascending=False)
                )
                st.bar_chart(prob_df.set_index("التصنيف")["الاحتمال"])

            raw_spans = selected_row.get("spans", [])
            if isinstance(raw_spans, str):
                try:
                    raw_spans = json.loads(raw_spans)
                except Exception:
                    raw_spans = []

            if raw_spans:
                st.markdown("#### 🧯 الجمل المشبوهة (تقنيات الدعاية)")

                spans_df = pd.DataFrame(raw_spans)
                if not spans_df.empty:
                    st.dataframe(
                        spans_df[["label", "risk_score", "sentence", "start_char", "end_char"]],
                        use_container_width=True,
                    )

                st.markdown("#### 🖍 النص مع إبراز الجمل المشبوهة")
                highlighted_html = highlight_spans_html(
                    selected_row["input_text"], raw_spans
                )
                st.markdown(
                    f"<div style='direction:rtl; text-align:right; font-size:1.05em;'>{highlighted_html}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info("لا توجد جمل دعائية محفوظة لهذا السجل.")


if __name__ == "__main__":
    main()