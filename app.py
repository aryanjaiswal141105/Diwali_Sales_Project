import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Diwali Sales Analytics & ML",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Diwali Sales Data Analytics Dashboard")
st.caption(
    "Sales analytics, purchase amount prediction, product category "
    "prediction and customer segmentation using the 25,000-record dataset."
)


# ============================================================
# DATA LOADING AND CLEANING
# ============================================================
DATA_FILE = "Diwali_Sales_Data_25000.csv"


@st.cache_data
def load_csv(file_bytes=None):
    """Load the new CSV without removing valid transaction rows."""
    if file_bytes is not None:
        data = pd.read_csv(BytesIO(file_bytes), encoding="utf-8-sig")
    else:
        path = Path(__file__).resolve().parent / DATA_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"'{DATA_FILE}' was not found. Keep the CSV file in the "
                "same folder as app.py or upload it from the sidebar."
            )
        data = pd.read_csv(path, encoding="utf-8-sig")

    # Remove spaces and fix the UTF-8 BOM in the first column name.
    data.columns = [
        str(column).replace("\ufeff", "").strip()
        for column in data.columns
    ]

    # Standardize the first column name if it contains a BOM artifact.
    for column in list(data.columns):
        if column.lower().replace("ï»¿", "") == "user_id":
            data = data.rename(columns={column: "User_ID"})

    # Remove columns that contain no information.
    empty_columns = [
        column for column in data.columns
        if data[column].isna().all()
    ]
    if empty_columns:
        data = data.drop(columns=empty_columns)

    # Clean text values but preserve all dataset rows.
    for column in data.select_dtypes(include=["object"]).columns:
        data[column] = data[column].map(
            lambda value: (
                value.replace("\u00a0", " ").replace("Â", "").strip()
                if isinstance(value, str) else value
            )
        )

    # Convert numeric-looking text columns when appropriate.
    for column in data.select_dtypes(include=["object"]).columns:
        cleaned = data[column].astype("string").str.replace(",", "", regex=False)
        numeric = pd.to_numeric(cleaned, errors="coerce")
        non_missing = data[column].notna().sum()

        if non_missing > 0 and numeric.notna().sum() / non_missing >= 0.90:
            data[column] = numeric

    for column in ["Amount", "Orders", "Age", "Marital_Status"]:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    # Important: do not drop duplicates; preserve the dataset's row count.
    return data.reset_index(drop=True)


def make_preprocessor(X):
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_columns = [
        column for column in X.columns
        if column not in categorical_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No usable input features were selected.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def safe_feature_columns(data, target, excluded_keywords):
    excluded = {target}

    for column in data.columns:
        normalized = str(column).lower().replace(" ", "_")
        if any(word in normalized for word in excluded_keywords):
            excluded.add(column)

    return [
        column for column in data.columns
        if column not in excluded
        and data[column].nunique(dropna=True) > 1
    ]


def render_input_form(data, feature_columns, key_prefix):
    values = {}

    with st.form(f"{key_prefix}_input_form"):
        st.markdown("Enter a customer profile:")
        columns = st.columns(2)

        for index, column in enumerate(feature_columns):
            series = data[column]

            with columns[index % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    default_value = (
                        float(series.median()) if series.notna().any() else 0.0
                    )
                    values[column] = st.number_input(
                        str(column),
                        value=default_value,
                        key=f"{key_prefix}_{column}"
                    )
                else:
                    options = (
                        series.dropna().astype(str)
                        .value_counts().index.tolist()
                    )
                    options = options[:200] if options else ["Unknown"]
                    values[column] = st.selectbox(
                        str(column),
                        options,
                        key=f"{key_prefix}_{column}"
                    )

        submitted = st.form_submit_button("Predict")

    return values, submitted


# ============================================================
# SIDEBAR AND DATASET
# ============================================================
with st.sidebar:
    st.header("⚙️ Dashboard Options")
    uploaded_file = st.file_uploader(
        "Upload Diwali CSV (optional)",
        type=["csv"]
    )

try:
    uploaded_bytes = uploaded_file.getvalue() if uploaded_file else None
    df = load_csv(uploaded_bytes)
except Exception as error:
    st.error(str(error))
    st.stop()

if df.empty:
    st.error("The CSV file contains no records.")
    st.stop()

if "Amount" not in df.columns:
    st.error("The dataset must contain an 'Amount' column.")
    st.write("Columns detected:", df.columns.tolist())
    st.stop()

with st.sidebar:
    st.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

    filter_columns = ["Zone", "Gender", "Age Group"]
    selections = {}

    st.subheader("Analytics Filters")
    for column in filter_columns:
        if column in df.columns:
            options = sorted(df[column].dropna().astype(str).unique().tolist())
            selections[column] = st.multiselect(
                f"Select {column}",
                options,
                default=options,
                key=f"filter_{column}"
            )

filtered = df.copy()

for column, selected_values in selections.items():
    if selected_values:
        filtered = filtered[
            filtered[column].astype(str).isin(selected_values)
        ]
    else:
        filtered = filtered.iloc[0:0]


# ============================================================
# NAVIGATION
# ============================================================
tab_analytics, tab_data, tab_amount, tab_category, tab_segments = st.tabs([
    "📊 Sales Analytics",
    "📁 Complete Dataset (25,000 Rows)",
    "💰 Purchase Amount Prediction",
    "🛍️ Product Category Prediction",
    "👥 Customer Segmentation"
])


# ============================================================
# 1. SALES ANALYTICS
# ============================================================
with tab_analytics:
    st.subheader("Sales Overview")
    st.caption("Analytics below use the selected sidebar filters.")

    total_revenue = pd.to_numeric(
        filtered["Amount"], errors="coerce"
    ).sum()

    total_orders = (
        pd.to_numeric(filtered["Orders"], errors="coerce").sum()
        if "Orders" in filtered.columns else len(filtered)
    )

    unique_customers = (
        filtered["User_ID"].nunique()
        if "User_ID" in filtered.columns else 0
    )

    average_order = (
        total_revenue / total_orders
        if pd.notna(total_orders) and total_orders > 0 else 0
    )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Total Revenue", f"₹{total_revenue:,.0f}")
    metric2.metric("Total Orders", f"{total_orders:,.0f}")
    metric3.metric("Unique Customers", f"{unique_customers:,}")
    metric4.metric("Average Spend per Order", f"₹{average_order:,.2f}")

    st.divider()
    left, right = st.columns(2)

    with left:
        if "Gender" in filtered.columns:
            gender_sales = (
                filtered.groupby("Gender", dropna=False)["Amount"]
                .sum().reset_index()
            )
            st.plotly_chart(
                px.bar(
                    gender_sales,
                    x="Gender",
                    y="Amount",
                    color="Gender",
                    title="Sales Amount by Gender",
                    text_auto=".2s"
                ),
                use_container_width=True
            )

        if "State" in filtered.columns:
            state_sales = (
                filtered.groupby("State")["Amount"]
                .sum().sort_values(ascending=False)
                .head(10).reset_index()
            )
            st.plotly_chart(
                px.bar(
                    state_sales,
                    x="Amount",
                    y="State",
                    orientation="h",
                    color="Amount",
                    title="Top 10 States by Total Sales"
                ),
                use_container_width=True
            )

    with right:
        if {"Age Group", "Gender"}.issubset(filtered.columns):
            age_gender = (
                filtered.groupby(["Age Group", "Gender"])["Amount"]
                .sum().reset_index()
            )
            st.plotly_chart(
                px.bar(
                    age_gender,
                    x="Age Group",
                    y="Amount",
                    color="Gender",
                    barmode="group",
                    title="Sales by Age Group and Gender"
                ),
                use_container_width=True
            )

        if "Product_Category" in filtered.columns:
            category_sales = (
                filtered.groupby("Product_Category")["Amount"]
                .sum().sort_values(ascending=False)
                .head(10).reset_index()
            )
            st.plotly_chart(
                px.bar(
                    category_sales,
                    x="Product_Category",
                    y="Amount",
                    color="Amount",
                    title="Sales by Product Category"
                ),
                use_container_width=True
            )

    if "Occupation" in filtered.columns:
        occupation_sales = (
            filtered.groupby("Occupation")["Amount"]
            .sum().sort_values(ascending=False).reset_index()
        )
        st.plotly_chart(
            px.bar(
                occupation_sales,
                x="Occupation",
                y="Amount",
                color="Occupation",
                title="Sales Distribution by Occupation"
            ),
            use_container_width=True
        )

    with st.expander("View filtered analytics data"):
        st.dataframe(
            filtered,
            use_container_width=True,
            height=450
        )


# ============================================================
# 2. COMPLETE DATASET DISPLAY
# ============================================================
with tab_data:
    st.subheader("Complete Diwali Sales Dataset")
    st.write(
        "This table displays the complete dataset loaded from "
        f"`{DATA_FILE}`. Sidebar analytics filters do not limit this table."
    )

    data_col1, data_col2 = st.columns(2)
    data_col1.metric("Total Dataset Rows", f"{len(df):,}")
    data_col2.metric("Total Dataset Columns", f"{len(df.columns):,}")

    st.dataframe(
        df,
        use_container_width=True,
        height=650,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Complete Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Diwali_Sales_Data_25000.csv",
        mime="text/csv"
    )


# ============================================================
# 3. PURCHASE AMOUNT REGRESSION
# ============================================================
with tab_amount:
    st.subheader("💰 Predict Customer Purchase Amount")
    st.write(
        "Random Forest Regression estimates a customer's purchase amount "
        "using available customer and product information."
    )

    amount_target = "Amount"
    amount_exclude = [
        "user_id", "customer_id", "cust_name", "customer_name",
        "product_id", "transaction_id", "order_id", "status", "orders"
    ]

    amount_features = safe_feature_columns(
        df, amount_target, amount_exclude
    )

    st.caption(
        "Target: Amount | Algorithm: Random Forest Regressor"
    )
    st.write(
        "Selected input features:",
        ", ".join(amount_features) if amount_features else "None"
    )

    if st.button("🚀 Train Purchase Amount Model", key="train_amount"):
        train_data = df[amount_features + [amount_target]].copy()
        train_data[amount_target] = pd.to_numeric(
            train_data[amount_target], errors="coerce"
        )
        train_data = train_data.dropna(subset=[amount_target])

        if len(train_data) < 30 or not amount_features:
            st.error("Not enough usable records or input features.")
        else:
            X = train_data[amount_features]
            y = train_data[amount_target]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42
            )

            model_pipeline = Pipeline([
                ("preprocessor", make_preprocessor(X_train)),
                ("model", RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                ))
            ])

            model_pipeline.fit(X_train, y_train)
            predictions = model_pipeline.predict(X_test)

            scores = {
                "mae": mean_absolute_error(y_test, predictions),
                "rmse": float(np.sqrt(
                    mean_squared_error(y_test, predictions)
                )),
                "r2": r2_score(y_test, predictions)
            }

            st.session_state["amount_model"] = model_pipeline
            st.session_state["amount_features"] = amount_features
            st.session_state["amount_metrics"] = scores
            st.success("Purchase amount model trained successfully.")

    if "amount_model" in st.session_state:
        st.markdown("#### Model Performance")
        scores = st.session_state["amount_metrics"]

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("MAE", f"₹{scores['mae']:,.2f}")
        metric2.metric("RMSE", f"₹{scores['rmse']:,.2f}")
        metric3.metric("R² Score", f"{scores['r2']:.3f}")

        st.caption("Evaluation uses a held-out 20% test dataset.")

        values, submitted = render_input_form(
            df,
            st.session_state["amount_features"],
            "amount_profile"
        )

        if submitted:
            new_record = pd.DataFrame(
                [values],
                columns=st.session_state["amount_features"]
            )
            predicted_amount = float(
                st.session_state["amount_model"].predict(new_record)[0]
            )
            st.success(
                f"Estimated Purchase Amount: ₹{max(0, predicted_amount):,.2f}"
            )


# ============================================================
# 4. PRODUCT CATEGORY CLASSIFICATION
# ============================================================
with tab_category:
    st.subheader("🛍️ Predict Product Category")
    st.write(
        "Random Forest Classification predicts the product category "
        "from customer profile and location information."
    )

    category_target = "Product_Category"

    if category_target not in df.columns:
        st.warning("The dataset does not contain Product_Category.")
    else:
        category_exclude = [
            "product_category", "product_id", "user_id", "cust_name",
            "customer_name", "amount", "orders", "transaction_id",
            "order_id", "status"
        ]

        category_features = safe_feature_columns(
            df, category_target, category_exclude
        )

        st.caption(
            "Target: Product_Category | Algorithm: Random Forest Classifier"
        )
        st.write(
            "Selected input features:",
            ", ".join(category_features) if category_features else "None"
        )

        if st.button("🚀 Train Product Category Model", key="train_category"):
            train_data = df[category_features + [category_target]].copy()
            train_data[category_target] = (
                train_data[category_target].astype("string").str.strip()
            )
            train_data = train_data.dropna(subset=[category_target])

            class_counts = train_data[category_target].value_counts()
            valid_classes = class_counts[class_counts >= 2].index
            train_data = train_data[
                train_data[category_target].isin(valid_classes)
            ]

            if (
                len(train_data) < 30
                or train_data[category_target].nunique() < 2
                or not category_features
            ):
                st.error("Not enough records or classes to train the model.")
            else:
                X = train_data[category_features]
                y = train_data[category_target].astype(str)

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.20,
                    random_state=42,
                    stratify=y
                )

                classifier = Pipeline([
                    ("preprocessor", make_preprocessor(X_train)),
                    ("model", RandomForestClassifier(
                        n_estimators=250,
                        class_weight="balanced_subsample",
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1
                    ))
                ])

                classifier.fit(X_train, y_train)
                predicted = classifier.predict(X_test)

                scores = {
                    "accuracy": accuracy_score(y_test, predicted),
                    "precision": precision_score(
                        y_test, predicted,
                        average="weighted",
                        zero_division=0
                    ),
                    "recall": recall_score(
                        y_test, predicted,
                        average="weighted",
                        zero_division=0
                    ),
                    "f1": f1_score(
                        y_test, predicted,
                        average="weighted",
                        zero_division=0
                    )
                }

                st.session_state["category_model"] = classifier
                st.session_state["category_features"] = category_features
                st.session_state["category_metrics"] = scores
                st.success("Product category model trained successfully.")

        if "category_model" in st.session_state:
            scores = st.session_state["category_metrics"]

            st.markdown("#### Classification Performance")
            metric1, metric2, metric3, metric4 = st.columns(4)
            metric1.metric("Accuracy", f"{scores['accuracy']:.1%}")
            metric2.metric("Precision", f"{scores['precision']:.3f}")
            metric3.metric("Recall", f"{scores['recall']:.3f}")
            metric4.metric("Weighted F1", f"{scores['f1']:.3f}")

            values, submitted = render_input_form(
                df,
                st.session_state["category_features"],
                "category_profile"
            )

            if submitted:
                new_record = pd.DataFrame(
                    [values],
                    columns=st.session_state["category_features"]
                )
                model = st.session_state["category_model"]
                prediction = model.predict(new_record)[0]

                st.success(f"Predicted Product Category: {prediction}")

                probabilities = model.predict_proba(new_record)[0]
                classes = model.named_steps["model"].classes_

                probability_data = pd.DataFrame({
                    "Category": classes,
                    "Probability": probabilities
                }).sort_values(
                    "Probability", ascending=False
                ).head(8)

                st.plotly_chart(
                    px.bar(
                        probability_data,
                        x="Category",
                        y="Probability",
                        title="Top Product Category Probabilities"
                    ),
                    use_container_width=True
                )


# ============================================================
# 5. CUSTOMER SEGMENTATION USING K-MEANS
# ============================================================
with tab_segments:
    st.subheader("👥 Customer Segmentation")
    st.write(
        "K-Means groups customers according to their purchase behaviour. "
        "This is an unsupervised machine learning technique."
    )

    if "User_ID" not in df.columns or "Amount" not in df.columns:
        st.warning("Customer segmentation requires User_ID and Amount.")
    else:
        segment_data = df.copy()
        segment_data["Amount"] = pd.to_numeric(
            segment_data["Amount"], errors="coerce"
        )

        if "Orders" in segment_data.columns:
            segment_data["Orders"] = pd.to_numeric(
                segment_data["Orders"], errors="coerce"
            )

        segment_data = segment_data.dropna(
            subset=["User_ID", "Amount"]
        )

        aggregation = {
            "Total_Spend": ("Amount", "sum"),
            "Average_Purchase": ("Amount", "mean"),
            "Transaction_Rows": ("Amount", "count")
        }

        if "Orders" in segment_data.columns:
            aggregation["Total_Orders"] = ("Orders", "sum")

        customer_data = (
            segment_data.groupby("User_ID")
            .agg(**aggregation)
            .reset_index()
        )

        segment_features = [
            column for column in [
                "Total_Spend",
                "Average_Purchase",
                "Transaction_Rows",
                "Total_Orders"
            ]
            if column in customer_data.columns
        ]

        st.caption(
            "Algorithm: K-Means | Features: "
            + ", ".join(segment_features)
        )

        cluster_count = st.slider(
            "Number of Customer Segments (K)",
            min_value=2,
            max_value=6,
            value=3
        )

        if st.button("🚀 Run Customer Segmentation", key="run_kmeans"):
            if len(customer_data) <= cluster_count:
                st.error(
                    "There must be more customers than the selected clusters."
                )
            else:
                scaler = StandardScaler()
                scaled_data = scaler.fit_transform(
                    customer_data[segment_features]
                )

                kmeans = KMeans(
                    n_clusters=cluster_count,
                    random_state=42,
                    n_init=10
                )

                result = customer_data.copy()
                result["Cluster"] = kmeans.fit_predict(scaled_data)

                cluster_order = (
                    result.groupby("Cluster")["Total_Spend"]
                    .mean().sort_values().index.tolist()
                )

                labels = {
                    cluster: f"Segment {index + 1}"
                    for index, cluster in enumerate(cluster_order)
                }

                result["Customer Segment"] = result["Cluster"].map(labels)
                st.session_state["segment_result"] = result

                st.success(
                    f"Customers grouped into {cluster_count} segments."
                )

        if "segment_result" in st.session_state:
            result = st.session_state["segment_result"]

            summary = (
                result.groupby("Customer Segment")
                .agg(
                    Customers=("User_ID", "nunique"),
                    Average_Total_Spend=("Total_Spend", "mean"),
                    Average_Purchase=("Average_Purchase", "mean"),
                    Average_Transactions=("Transaction_Rows", "mean")
                )
                .reset_index()
                .sort_values("Average_Total_Spend")
            )

            st.markdown("#### Customer Segment Summary")
            st.dataframe(
                summary.style.format({
                    "Average_Total_Spend": "₹{:,.2f}",
                    "Average_Purchase": "₹{:,.2f}",
                    "Average_Transactions": "{:.2f}"
                }),
                use_container_width=True
            )

            left, right = st.columns(2)

            with left:
                st.plotly_chart(
                    px.scatter(
                        result,
                        x="Transaction_Rows",
                        y="Total_Spend",
                        color="Customer Segment",
                        hover_data=["User_ID", "Average_Purchase"],
                        title="Customer Segments: Spend vs Transactions"
                    ),
                    use_container_width=True
                )

            with right:
                st.plotly_chart(
                    px.bar(
                        summary,
                        x="Customer Segment",
                        y="Customers",
                        color="Customer Segment",
                        title="Customers in Each Segment"
                    ),
                    use_container_width=True
                )

            st.dataframe(
                result,
                use_container_width=True,
                height=400
            )

            st.download_button(
                "⬇️ Download Customer Segments CSV",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="diwali_customer_segments.csv",
                mime="text/csv"
            )


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Developed using Python, Streamlit, Pandas, NumPy, Plotly "
    "and Scikit-learn. Predictions are estimates based on historical data."
)
