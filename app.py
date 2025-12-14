import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import LabelEncoder
import io
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Auto Data Analyzer",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# UTILITY FUNCTIONS
# =========================================================

# --- DARK COLOR PALETTE DEFINITIONS ---
DARK_THEME_COLORS = {
    "Negligible": ("⚪ Negligible", 'background-color: #343a40; color: #adb5bd'), 
    "Weak":       ("🟢 Weak", 'background-color: #1c7438; color: white'),      
    "Moderate":   ("🟡 Moderate", 'background-color: #b38500; color: white'),   
    "Strong":     ("🟠 Strong", 'background-color: #a04400; color: white'),     
    "Very Strong":("🔴 Very Strong", 'background-color: #92000a; color: white') 
}

def get_correlation_strength(corr):
    """Returns a categorical description of the correlation strength and DARK color."""
    abs_corr = abs(corr)
    if abs_corr >= 0.9:
        return DARK_THEME_COLORS["Very Strong"]
    elif abs_corr >= 0.7:
        return DARK_THEME_COLORS["Strong"]
    elif abs_corr >= 0.5:
        return DARK_THEME_COLORS["Moderate"]
    elif abs_corr >= 0.3:
        return DARK_THEME_COLORS["Weak"]
    else:
        return DARK_THEME_COLORS["Negligible"]

def apply_color_gradient(s):
    """Applies a color gradient style (darker range) based on correlation value."""
    is_neg = s['Spearman Correlation'] < 0
    magnitude = max(0, min(1, abs(s['Spearman Correlation'])))

    if is_neg:
        r = int(50 + 50 * (1 - magnitude))
        g = int(50 + 50 * (1 - magnitude))
        b = int(180 - 80 * magnitude)
    else:
        r = int(180 - 80 * magnitude)
        g = int(50 + 50 * (1 - magnitude))
        b = int(50 + 50 * (1 - magnitude))
    
    return [f'background-color: rgb({r}, {g}, {b})' if col == 'Spearman Correlation' else '' for col in s.index]

def apply_strength_color(s):
    # This applies the custom color stored in 'ColorStyle' to the 'Relationship Strength' column
    return [s['ColorStyle'] if col == 'Relationship Strength' else '' for col in s.index]


# =========================================================
# SESSION STATE INITIALIZATION (CRITICAL FOR STABILITY)
# =========================================================
# This guarantees that 'df' exists, resolving the Streamlit KeyError.
if 'df' not in st.session_state:
    st.session_state['df'] = None
if 'numeric_cols' not in st.session_state:
    st.session_state['numeric_cols'] = []
if 'categorical_cols' not in st.session_state:
    st.session_state['categorical_cols'] = []

# ---------------- TITLE & UPLOAD ----------------
st.title("✨ Auto Data Analyzer")
st.markdown("### **Instant Data Exploration & Cleaning**")
st.divider()

# ---------------- FILE UPLOAD & DATA CLEANING (SIDEBAR) ----------------
st.sidebar.header("📁 Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:
    with st.spinner("Processing file..."): # Effect: Spinner on file processing
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("File uploaded successfully!")
        except Exception as e:
            st.error(f"Error reading file: {e}")
            df = None

        if df is not None:
            st.sidebar.markdown("---")
            st.sidebar.header("🛠️ Cleaning Options")
            
            numeric_cols_init = df.select_dtypes(include=np.number).columns.tolist()
            categorical_cols_init = df.select_dtypes(include="object").columns.tolist()
            
            impute_numeric = st.sidebar.checkbox("Impute Numeric NaNs (Mean)", value=True)
            impute_categorical = st.sidebar.checkbox("Impute Categorical NaNs ('Missing')", value=True)

            # Apply Cleaning
            df_cleaned = df.copy()
            initial_nans = df.isnull().sum().sum()

            if impute_numeric and numeric_cols_init:
                for col in numeric_cols_init:
                    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mean())
            
            if impute_categorical and categorical_cols_init:
                for col in categorical_cols_init:
                    df_cleaned[col] = df_cleaned[col].fillna('Missing')

            final_nans = df_cleaned.isnull().sum().sum()
            
            st.sidebar.info(f"Initial NaNs: **{initial_nans}** | Final NaNs: **{final_nans}**")
            
            # Save cleaned data and metadata to session state
            st.session_state['df'] = df_cleaned
            st.session_state['numeric_cols'] = df_cleaned.select_dtypes(include=np.number).columns.tolist()
            st.session_state['categorical_cols'] = df_cleaned.select_dtypes(include="object").columns.tolist()
            
            st.success("🎉 Data loaded and cleaned! Ready for analysis.")

# ---------------- ANALYSIS TABS ----------------
if st.session_state['df'] is None:
    st.info("⬆ Upload a CSV file using the sidebar to begin the automatic data analysis!")
else:
    df = st.session_state['df']
    numeric_cols = st.session_state['numeric_cols']
    categorical_cols = st.session_state['categorical_cols']

    # Use Streamlit Tabs for navigation
    tab_overview, tab_uni, tab_biv, tab_corr = st.tabs(
        ["📊 Dataset Overview", "📈 Univariate Analysis", "📉 Bivariate Analysis", "🔗 Correlation Analysis"]
    )

    # =====================================================
    # TAB 1: DATASET OVERVIEW
    # =====================================================
    with tab_overview:
        st.header("Dataset Overview")
        
        sub_tab1, sub_tab2, sub_tab3 = st.tabs(["Data Preview", "Data Summary", "Column Types"])

        with sub_tab1:
            st.subheader("First 5 Rows of Cleaned Data")
            st.dataframe(df.head(), use_container_width=True)

        with sub_tab2:
            st.subheader("Descriptive Statistics")
            st.dataframe(df.describe(include='all').T, use_container_width=True)

        with sub_tab3:
            st.subheader("Feature Categories & Status")
            col_data = {
                "Feature": df.columns,
                "Data Type": df.dtypes.astype(str),
                "Category": ['Numeric' if col in numeric_cols else 'Categorical' for col in df.columns],
                "Unique Values": df.nunique()
            }
            st.dataframe(pd.DataFrame(col_data), use_container_width=True)
            st.divider()

    # =====================================================
    # TAB 2: UNIVARIATE ANALYSIS
    # =====================================================
    with tab_uni:
        st.header("Univariate Analysis")

        uni_col = st.selectbox("🎯 Select a Feature for Distribution Analysis", df.columns, key="uni_select_tab")
        st.divider()

        if uni_col in numeric_cols:
            st.subheader(f"Distribution of **{uni_col}** (Numeric Feature)")
            
            # --- Row 1: Histogram and KDE ---
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Histogram")
                fig = px.histogram(df, x=uni_col, color_discrete_sequence=['#4a7cff'], title=f'Histogram of {uni_col}')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### KDE Plot (Density)")
                plt.style.use('dark_background')
                plt.figure(figsize=(6, 4))
                sns.kdeplot(df[uni_col], fill=True, color='#a00000') 
                plt.title(f'KDE Plot of {uni_col}', color='white')
                st.pyplot(plt)
            
            st.divider()

            # --- Row 2: Line Chart and Scatter Plot (Value vs Index) ---
            st.subheader("Feature Value Over Index")
            col3, col4 = st.columns(2)

            with col3:
                st.markdown("#### Line Chart (Value vs Row Index)")
                fig_line = px.line(
                    df.reset_index(), 
                    x='index', 
                    y=uni_col, 
                    title=f'{uni_col} Trend over Row Index',
                    color_discrete_sequence=['#008000'] 
                )
                fig_line.update_layout(xaxis_title="Row Index", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_line, use_container_width=True)

            with col4:
                st.markdown("#### Scatter Plot (Value vs Row Index)")
                fig_scatter = px.scatter(
                    df.reset_index(), 
                    x='index', 
                    y=uni_col, 
                    title=f'{uni_col} Scatter over Row Index',
                    color_discrete_sequence=['#6a0dad'] 
                )
                fig_scatter.update_layout(xaxis_title="Row Index", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            st.divider()

            # --- Row 3: Box Plot ---
            st.subheader(f"Outlier Detection for **{uni_col}**")
            st.markdown("#### Box Plot")
            fig = px.box(df, y=uni_col, title=f'Box Plot of {uni_col}', color_discrete_sequence=['#ffc400'])
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.subheader(f"Frequency of **{uni_col}** (Categorical Feature)")
            count_df = df[uni_col].value_counts().reset_index()
            count_df.columns = [uni_col, "Count"]
            
            if len(count_df) > 20:
                st.warning(f"⚠️ Showing top 20 categories. Total categories: {len(count_df)}")
                count_df = count_df.head(20)

            st.markdown("#### Bar Chart (Frequencies)")
            fig = px.bar(
                count_df, 
                x=uni_col, 
                y="Count", 
                text="Count", 
                color_discrete_sequence=px.colors.qualitative.Dark24
            )
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # =====================================================
    # TAB 3: BIVARIATE ANALYSIS
    # =====================================================
    with tab_biv:
        st.header("Bivariate Analysis")
        
        col_x, col_y, col_type = st.columns(3)
        with col_x:
            x_col = st.selectbox("Select X-axis", df.columns, key="x_select_tab")
        with col_y:
            y_col = st.selectbox("Select Y-axis", df.columns, key="y_select_tab")
        with col_type:
            plot_type = st.selectbox(
                "Select Plot Type",
                ["Scatter Plot", "Bar Chart (Mean)", "Box Plot/Violin Plot"]
            )
        
        st.divider()

        st.subheader(f"Visualize: **{x_col}** vs **{y_col}**")
        
        try:
            fig = None
            
            if plot_type == "Scatter Plot":
                fig = px.scatter(df, x=x_col, y=y_col, trendline="ols", title=f'Scatter Plot: {x_col} vs {y_col}')
                
            elif plot_type == "Bar Chart (Mean)":
                if y_col in numeric_cols:
                    df_agg = df.groupby(x_col)[y_col].mean().reset_index()
                    fig = px.bar(
                        df_agg, 
                        x=x_col, 
                        y=y_col, 
                        title=f'Mean of {y_col} by {x_col}', 
                        color=y_col, 
                        color_continuous_scale=px.colors.sequential.Tealgrn_d 
                    )
                else:
                    st.error(f"❌ Error: The Y-axis column **'{y_col}'** must be a numeric feature to calculate the Mean Bar Chart.")
                    fig = None
                    
            elif plot_type == "Box Plot/Violin Plot":
                is_x_numeric = x_col in numeric_cols
                is_y_numeric = y_col in numeric_cols
                
                if is_x_numeric and not is_y_numeric:
                    fig = px.box(df, x=y_col, y=x_col, notched=True, title=f'Box Plot of {x_col} distribution by {y_col}')
                elif not is_x_numeric and is_y_numeric:
                    fig = px.violin(df, x=x_col, y=y_col, box=True, title=f'Violin Plot of {y_col} distribution by {x_col}')
                elif is_x_numeric and is_y_numeric:
                    st.info("ℹ️ Both features are numeric. Showing a Scatter Plot instead.")
                    fig = px.scatter(df, x=x_col, y=y_col, trendline="ols")
                else:
                    st.info("ℹ️ Both features are categorical. Showing a Grouped Bar Chart of Counts.")
                    temp_df = df.groupby([x_col, y_col]).size().reset_index(name='Count')
                    fig = px.bar(temp_df, x=x_col, y='Count', color=y_col, barmode='group')

            if fig:
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"💥 An unexpected error occurred while generating the plot.")
            st.code(f"Error details: {e}")
            st.warning("Please check your data types and ensure the selected columns are suitable for the chosen plot.")
        st.divider()


    # =====================================================
    # TAB 4: CORRELATION ANALYSIS
    # =====================================================
    with tab_corr:
        st.header("Correlation Analysis")

        # --- Spearman Rank Correlation ---
        st.subheader("🔗 Feature Relationship: Spearman Rank Correlation (Monotonic)")

        target_feature = st.selectbox("Select Target Feature to Assess Relationships Against", df.columns, key="target_select_tab")

        # Effect: Spinner while calculation runs
        with st.spinner("Calculating Spearman Correlations and encoding categorical features..."): 
            df_encoded = df.copy()
            encoder = LabelEncoder()
            try:
                for col in df_encoded.select_dtypes(include="object").columns:
                    df_encoded[col] = encoder.fit_transform(df_encoded[col].astype(str))
            except:
                 df_encoded = df[numeric_cols].copy() 

            correlations = []
            if target_feature in df_encoded.columns:
                for col in df_encoded.columns:
                    if col != target_feature:
                        try:
                            temp_df = df_encoded[[target_feature, col]].dropna()
                            if len(temp_df) > 1:
                                corr, _ = spearmanr(temp_df[target_feature], temp_df[col])
                                strength, color = get_correlation_strength(corr)
                                correlations.append({
                                    "Feature": col, 
                                    "Spearman Correlation": round(corr, 4),
                                    "Relationship Strength": strength,
                                    "ColorStyle": color
                                })
                        except:
                            pass

                corr_df = pd.DataFrame(correlations).sort_values(
                    by="Spearman Correlation", 
                    ascending=False
                ).reset_index(drop=True)

                st.markdown("#### Correlation Table with Strength")
                
                # Apply styling for gradient and strength color
                styled_corr_df = corr_df.style.apply(apply_color_gradient, axis=1)
                styled_corr_df = styled_corr_df.apply(apply_strength_color, axis=1)
                
                # HIDE the 'ColorStyle' column as requested
                st.dataframe(styled_corr_df.hide(subset=['ColorStyle'], axis=1), use_container_width=True)

            else:
                 st.warning("Target feature not found for correlation analysis.")
        
        st.divider()

        # --- Pearson Correlation Heatmap ---
        st.subheader("🔥 Correlation Heatmap: Pearson Correlation (Linear)")
        
        if len(numeric_cols) >= 2:
            if st.button("Generate Pearson Heatmap"):
                try:
                    # Setting Matplotlib style for dark background compatibility
                    plt.style.use('dark_background')
                    corr_matrix = df[numeric_cols].corr()
                    fig, ax = plt.subplots(figsize=(max(10, len(numeric_cols)*0.8), max(8, len(numeric_cols)*0.6)))
                    
                    sns.heatmap(
                        corr_matrix,
                        annot=True,
                        cmap="coolwarm",
                        fmt=".2f",
                        linewidths=0.7,
                        linecolor='#333333', # Dark line color
                        cbar_kws={'label': 'Pearson Coefficient'},
                        ax=ax
                    )
                    ax.set_title("Pearson Correlation Heatmap (Numeric Features)", fontsize=16, color='white')
                    plt.xticks(rotation=45, ha='right', color='white')
                    plt.yticks(rotation=0, color='white')
                    plt.tight_layout()

                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error generating heatmap: {e}")
        else:
            st.warning("Not enough numeric columns (need at least 2) for Pearson correlation heatmap.")