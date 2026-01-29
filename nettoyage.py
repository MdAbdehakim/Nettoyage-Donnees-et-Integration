import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import chardet
import json
import time
import io

# --- Functions ---
def detect_encoding(file_content):
    result = chardet.detect(file_content)
    return result['encoding']
def suggest_cleaning_options(df):
    suggestions = {}

    # Missing Value Handling
    missing_values = df.isnull().sum()
    total_values = len(df)
    missing_rate = (missing_values / total_values) * 100

    if missing_rate.any() > 0:  # Check if any column has missing values
        suggestions["missing_values"] = {
            "columns": missing_rate[missing_rate > 0].index.tolist(),
            "methods": []
        }

        for col, rate in missing_rate[missing_rate > 0].items():
            if df[col].dtype == 'object':
                suggestions["missing_values"]["methods"].append({"column": col, "method": "Mode/Constant Imputation"})

            elif df[col].nunique() / df[col].count() < 0.05:  # If distinct values < 5% of non-missing, likely categorical, use mode
                suggestions["missing_values"]["methods"].append({"column": col, "method": "Mode/Constant Imputation"})

            elif rate < 5:
                suggestions["missing_values"]["methods"].append({"column": col, "method": "Simple Imputation (mean/median)"})

            elif rate <= 20:
                suggestions["missing_values"]["methods"].append({"column": col, "method": "KNN Imputation"})

            else:
                suggestions["missing_values"]["methods"].append({"column": col, "method": "Consider Dropping/Predictive model"})

    # Outlier Handling
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) > 0:
        suggestions["outliers"] = {"columns": numeric_cols.tolist(), "method": "IQR method/Visualization (Box Plot)"}

    # Data Type Conversion
    object_cols = df.select_dtypes(include="object").columns

    date_cols = []
    for col in object_cols:
        try:
            # Specify the expected date format here
            pd.to_datetime(df[col], format='%Y-%m-%d', errors="raise").head()  # Example: YYYY-MM-DD
            date_cols.append(col)
        except:
            pass
    if len(date_cols) > 0:
        suggestions["date_conversion"] = {"columns": date_cols, "method": "Convert to Datetime"}



    # Categorical Encoding Suggestion
    categorical_cols = df.select_dtypes(include='object').columns
    if len(categorical_cols) > 0 and any(df[col].nunique() / len(df) < 0.5 for col in categorical_cols):  # suggest if at least one column has low cardinality
        suggestions["encoding"] = {"columns": categorical_cols.tolist(), "method": "One-Hot/Label Encoding"}

    return suggestions
@st.cache_data
def clean_data(df, fill_method, fill_value, rename_cols, drop_na,
               remove_outliers, iqr_multiplier, normalize, encode_categorical,
               trim_whitespace, handle_dates, date_format,
               convert_currency, currency_col):
    start_time = time.time()
    progress_bar = st.progress(0)
    steps = 10

    st.write("**Data Cleaning Summary:**")

    initial_rows = len(df)
    df = df.drop_duplicates()
    st.write(f"- Removed {initial_rows - len(df)} duplicate rows.")
    progress_bar.progress(1 / steps)  # Update progress

    # Fill missing values
    if fill_method in ["Mean Imputation", "Median Imputation", "Mode Imputation", "KNN Imputation", "Iterative Imputation"]:
        numeric_cols = df.select_dtypes(include=np.number).columns

        if fill_method == "Mean Imputation":
            imputer = SimpleImputer(strategy='mean')
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            st.write("- Filled missing numerical values using mean imputation.")
        elif fill_method == "Median Imputation":
            imputer = SimpleImputer(strategy='median')
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            st.write("- Filled missing numerical values using median imputation.")
        elif fill_method == "Mode Imputation":
            imputer = SimpleImputer(strategy='most_frequent')
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            st.write("- Filled missing numerical values using mode imputation.")
        elif fill_method == "KNN Imputation":
            imputer = KNNImputer(n_neighbors=5)
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            st.write("- Filled missing numerical values using KNN imputation.")
        elif fill_method == "Iterative Imputation":
            imputer = IterativeImputer(estimator=RandomForestRegressor(), max_iter=10, random_state=0)
            df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            st.write("- Filled missing numerical values using iterative imputation.")

        progress_bar.progress(2 / steps)

    # Handle missing values
    if fill_method == "Fill with value":
        df = df.fillna(fill_value)
        st.write(f"- Filled missing values with '{fill_value}'.")
    elif fill_method == "Forward fill":
        df = df.fillna(method='ffill')
        st.write("- Filled missing values using forward fill.")
    elif fill_method == "Backward fill":
        df = df.fillna(method='bfill')
        st.write("- Filled missing values using backward fill.")

    progress_bar.progress(3 / steps)

    # Drop rows with NA values
    if drop_na:
        initial_rows = len(df)
        df = df.dropna()
        st.write(f"- Dropped {initial_rows - len(df)} rows with missing values.")
        progress_bar.progress(4 / steps)

    # Remove outliers based on IQR
    if remove_outliers:
        for column in df.select_dtypes(include=['float64', 'int64']).columns:
            initial_rows = len(df)
            q1 = df[column].quantile(0.25)
            q3 = df[column].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - iqr_multiplier * iqr
            upper_bound = q3 + iqr_multiplier * iqr
            df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
            st.write(f"- Removed {initial_rows - len(df)} outliers from column '{column}'.")
        progress_bar.progress(5 / steps)

    # Normalize numerical columns
    if normalize:
        scaler = MinMaxScaler()
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        st.write("- Normalized numerical columns using Min-Max scaling.")
        progress_bar.progress(6 / steps)

    # Handle dates
    if handle_dates:
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    df[col] = pd.to_datetime(df[col], format=date_format, errors='coerce')
                    st.write(f"- Converted column '{col}' to datetime objects.")
                except ValueError as e:
                    st.warning(f"- Could not convert column '{col}' to datetime: {e}")
        progress_bar.progress(7 / steps)

    # Convert currency
    if convert_currency and currency_col in df.columns:
        try:
            df[currency_col] = df[currency_col].str.replace(r'[^\d\-+\.]', '', regex=True).astype(float)
            st.write(f"- Converted currency values in column '{currency_col}'.")
        except ValueError as e:
            st.warning(f"- Could not convert currency values in column '{currency_col}': {e}")
        progress_bar.progress(8 / steps)

    # Rename columns
    if rename_cols:
        for old_name, new_name in rename_cols.items():
            if old_name in df.columns:
                df = df.rename(columns={old_name: new_name})
                st.write(f"- Renamed column '{old_name}' to '{new_name}'.")
        progress_bar.progress(9 / steps)

    # Trim whitespace
    if trim_whitespace:
        for col in df.select_dtypes(include=['object', 'string']).columns:
            df[col] = df[col].str.strip()
            st.write(f"- Trimmed whitespace from column '{col}'.")
        progress_bar.progress(10 / steps)

    progress_bar.progress(100)
    if encode_categorical:  # Encoding logic inside clean_data
        le = LabelEncoder()
        for col in df.select_dtypes(include=['object']).columns:
            if df[col].nunique() / df[col].count() <= 0.5 and df[col].nunique() > 2:  # Threshold for Label Encoding
                df[col] = le.fit_transform(df[col])

            elif df[col].nunique()/df[col].count() <=0.5 and df[col].nunique() <=2:
                df = pd.get_dummies(df, columns=[col],drop_first=True,dtype=int)
            else:
                st.warning(f"Column '{col}' has high cardinality. One-hot encoding skipped.")

    return df
# --- Data Quality Assessment ---
    cleaning_time = time.time() - start_time

    # Calculate missing value rates AFTER cleaning
    missing_rate_before = df.isnull().sum() * 100 / len(df)
    missing_rate_after = df.isnull().sum() * 100 / len(df)

    st.write("**Data Quality Metrics:**")
    st.write(f"- Cleaning Time: {cleaning_time:.2f} seconds")
    st.write("- Missing Value Rate (Before Cleaning):")
    st.write(missing_rate_before)
    st.write("- Missing Value Rate (After Cleaning):")
    st.write(missing_rate_after)

    return df



def visualize_data(df, title):
    st.subheader(title)
    plot_type = st.selectbox(
        "Select a plot type:",
        ["None", "Histogram", "Box Plot", "Count Plot", "Scatter Plot", "Heatmap Correlation"],
        key=f"plot_type_{title}",
    )

    if plot_type == "Histogram":
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_cols) > 0:
            selected_col1 = st.selectbox(
                "Select a numeric column for histogram:", numeric_cols
            )
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.histplot(df[selected_col1], bins=30, kde=True, ax=ax)
            st.pyplot(fig)

    elif plot_type == "Box Plot":
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_cols) > 1:
            selected_col1 = st.selectbox(
                "Select the first numeric column for box plot:", numeric_cols
            )
            selected_col2 = st.selectbox(
                "Select the second numeric column for box plot:", numeric_cols
            )
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.boxplot(data=df[[selected_col1, selected_col2]], ax=ax)
            st.pyplot(fig)

    elif plot_type == "Count Plot":
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 1:
            selected_col1 = st.selectbox(
                "Select the first categorical column for count plot:",
                categorical_cols,
            )
            selected_col2 = st.selectbox(
                "Select the second categorical column for count plot:",
                categorical_cols,
            )
            fig, ax = plt.subplots(figsize=(10, 5))
            df.groupby([selected_col1, selected_col2]).size().unstack().plot(
                kind="bar", ax=ax
            )
            st.pyplot(fig)

    elif plot_type == "Scatter Plot":
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_cols) > 1:
            selected_col1 = st.selectbox(
                "Select the x-axis numeric column for scatter plot:", numeric_cols
            )
            selected_col2 = st.selectbox(
                "Select the y-axis numeric column for scatter plot:", numeric_cols
            )
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.scatter(df[selected_col1], df[selected_col2])
            ax.set_xlabel(selected_col1)
            ax.set_ylabel(selected_col2)
            ax.set_title(f"Scatter Plot of {selected_col1} vs {selected_col2}")
            st.pyplot(fig)
    elif plot_type == "Heatmap Correlation":
        numeric_df = df.select_dtypes(include=['number'])
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)
# Inject custom CSS
st.markdown("""
    <style>
    .header-box {
        border: 2px solid #d3d3d3;
        padding: 40px;
        border-radius: 25px;
        text-align: center;
        font-family: Arial, sans-serif;
        font-size: 36px;
        color: #333333;
        background-color: #f9f9f9;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .sub-title {
        font-size: 24px;
        color: #555555;
        text-align: center;
        margin-bottom: 40px;
    }
    .file-upload-section {
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)
# --- Main Streamlit App ---
# Main Title and Subtitle
st.markdown('<div class="header-box">Système de Traitement de Données<br>avec Visualisation et Options de Nettoyage</div>', unsafe_allow_html=True)
st.markdown('<p class="sub-title"></p>', unsafe_allow_html=True)
# Initialize session_state for dataframes
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None
if 'original_df' not in st.session_state:
    st.session_state.original_df = None
#  Upload  dataset
uploaded_files = st.file_uploader("Upload CSV, Excel, or JSON files", accept_multiple_files=True)
dfs = []

if uploaded_files:
    for uploaded_file in uploaded_files:
        file_content = uploaded_file.read()

        # Process CSV files
        if uploaded_file.name.endswith(".csv"):
            encoding = detect_encoding(file_content)
            file_object = io.StringIO(file_content.decode(encoding))
            df = pd.read_csv(file_object)

        # Process Excel files
        elif uploaded_file.name.endswith(".xlsx"):
            file_object = io.BytesIO(file_content)
            df = pd.read_excel(file_object)

        # Process JSON files
        elif uploaded_file.name.endswith(".json"):
            try:
                json_data = json.loads(file_content)
                df = pd.DataFrame(json_data)
            except json.JSONDecodeError as e:
                st.error(f"Error decoding JSON file: {e}")
                continue

        dfs.append(df)

    if len(dfs) > 1:
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = dfs[0]

# --- Display and Visualize Original Dataset ---
    st.write("Original Dataset:")
    st.dataframe(df)
    visualize_data(df, "Original Dataset Visualizations")

# --- Cleaning Options ---
    st.sidebar.header("Cleaning Options")

    # Fill methods for missing data
    fill_method = st.sidebar.selectbox(
        "Choose a fill method for missing values:",
        ["None", "Fill with value", "Forward fill", "Backward fill",
         "Mean Imputation", "Median Imputation", "Mode Imputation",
         "KNN Imputation", "Iterative Imputation"]
    )

    fill_value = None
    if fill_method == "Fill with value":
        fill_value = st.sidebar.text_input("Enter a value to fill missing data:")
    suggestions = suggest_cleaning_options(df)

    st.subheader("Suggested Cleaning Options:")

    if suggestions:
        for category, details in suggestions.items():
            with st.expander(f"**{category.title()}**"):  # Use expander for better organization
                if isinstance(details, dict) and 'columns' in details and 'methods' in details:
                    for method in details['methods']:
                        st.write(f"- **Column '{method['column']}':** {method['method']}")  # Bold column name

                elif isinstance(details, dict) and 'columns' in details and 'method' in details:
                    st.write(f"- **Columns '{', '.join(details['columns'])}':** {details['method']}") # Bold column name
                st.markdown("---")  # Separator for better readability


    # Cleaning options
    drop_na = st.sidebar.checkbox("Drop rows with any missing values")
    remove_outliers = st.sidebar.checkbox("Remove outliers based on IQR")
    iqr_multiplier = st.sidebar.slider("IQR Multiplier for Outlier Removal", 1.0, 3.0, 1.5, 0.1)
    st.sidebar.header("Cleaning Options")    # Transformation options
    normalize = st.sidebar.checkbox("Normalize numerical columns")
    encode = st.sidebar.checkbox("Encode Categorical Variables (One-hot/Label encoding)", value=False)  # Existing checkbox
    # Rename columns
    rename_cols = {}
    if st.sidebar.checkbox("Rename columns"):
        num_cols = st.sidebar.number_input("Number of columns to rename:", min_value=1, max_value=10, value=1)
        for i in range(num_cols):
            old_name = st.sidebar.text_input(f"Old name for column {i + 1}:")
            new_name = st.sidebar.text_input(f"New name for column {i + 1}:")
            rename_cols[old_name] = new_name

    # Handle trimming whitespace
    trim_whitespace = st.sidebar.checkbox("Trim whitespace from string columns")

    # Handle date formatting
    handle_dates = st.sidebar.checkbox("Handle Dates")
    date_format = st.sidebar.text_input("Enter date format (e.g., %Y-%m-%d)", "%Y-%m-%d")

    # Currency conversion
    convert_currency = st.sidebar.checkbox("Convert Currency")
    currency_col = None
    if convert_currency:
        currency_col = st.sidebar.selectbox("Select Currency Column (if applicable)", df.columns)
    # --- Clean and Process Data ---
    if st.sidebar.button("Clean the Dataset"):
        st.session_state.cleaned_df = clean_data(
            df.copy(),
            fill_method,
            fill_value,
            rename_cols,
            drop_na,
            remove_outliers,
            iqr_multiplier,
            normalize,
            encode,
            trim_whitespace,
            handle_dates,
            date_format,
            convert_currency,
            currency_col if convert_currency else None,
        )

        if st.session_state.cleaned_df is not None:
            st.write("Cleaned Dataset:")
            st.dataframe(st.session_state.cleaned_df)
        else:
            st.warning("Cleaned dataset not found. Cleaning might have failed.")
# --- Display  Cleaned Dataset ---
        st.write("Cleaned Dataset:")
        st.dataframe(st.session_state.cleaned_df)

        # Download cleaned dataset
        cleaned_file = "cleaned_dataset.csv"
        st.session_state.cleaned_df.to_csv(cleaned_file, index=False)

        with open(cleaned_file, "rb") as f:
            st.download_button(
                label="Download the Cleaned Dataset",
                data=f,
                file_name=cleaned_file,
                mime="text/csv",
            )


# ---  Data Statistics and Types ---
    if st.sidebar.button("Show Data Statistics"):
        st.write("Data Statistics:")
        st.dataframe(df.describe())

    if st.sidebar.button("Show Data Types"):
        st.write("Data Types:")
        st.dataframe(df.dtypes)

else:
    st.warning("No files were selected. Please upload one or more CSV, Excel, or JSON files.")
