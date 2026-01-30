import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_data, create_rating_matrix, get_dataset_stats
from utils.svd_engine import perform_svd, predict_ratings, calculate_metrics, get_recommendations
from utils.visualizations import plot_rating_distribution, plot_heatmap, plot_singular_values, plot_latent_space
import time

# --- Page Config ---
st.set_page_config(
    page_title="SVD Movie Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Aesthetics ---
st.markdown("""s    
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #ff4b4b;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# --- Main Title ---
st.title("🎬 SVD Movie Recommendation System - Math Explained")
st.markdown("Understand the mathematics behind Singular Value Decomposition (SVD) and how it powers recommendation systems.")

# --- Sidebar ---
st.sidebar.header("⚙️ Configuration")

# 1. Load Data
with st.spinner('Loading MovieLens 100K Dataset...'):
    ratings_df, movies_df = load_data()
    rating_matrix = create_rating_matrix(ratings_df)

# Sidebar Dataset Info
stats = get_dataset_stats(ratings_df, rating_matrix)
st.sidebar.markdown("### 📊 Dataset Info")
st.sidebar.info(f"""
- Users: {stats['n_users']}
- Movies: {stats['n_movies']}
- Ratings: {stats['n_ratings']}
- Sparsity: {stats['sparsity']:.2%}
""")

# SVD Parameters
st.sidebar.markdown("### 🎛️ SVD Parameters")
k_factors = st.sidebar.slider("Number of Latent Factors (k)", min_value=2, max_value=50, value=20)

@st.cache_data
def cached_svd(matrix, k):
    return perform_svd(matrix, k)

# Perform SVD
U, sigma, Vt, user_means = cached_svd(rating_matrix, k_factors)

# User Selection
st.sidebar.markdown("### 👤 User Selection")
user_ids = rating_matrix.index.tolist()
selected_user = st.sidebar.selectbox("Select a User ID", user_ids)

# --- Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset Overview", 
    "🧮 SVD Math Explained", 
    "🧊 Decomposition Viz", 
    "🔮 Predictions", 
    "🚀 Interactive Exploration"
])

# --- Tab 1: Dataset Overview ---
with tab1:
    st.header("Dataset Overview")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Rating Matrix Sample")
        st.markdown(f"A peek into the User-Item Matrix ($M_{{{stats['n_users']} \\times {stats['n_movies']}}}$)")
        st.dataframe(rating_matrix.head(10).iloc[:, :10])
    
    with col2:
        st.subheader("Rating Distribution")
        st.plotly_chart(plot_rating_distribution(ratings_df), use_container_width=True)
        
    st.subheader("Sparsity Visualization")
    st.markdown("Most entries in the matrix are empty (0). This heatmap shows a small dense subset.")
    st.plotly_chart(plot_heatmap(rating_matrix, title="User-Item Matrix Heatmap (Subset)"), use_container_width=True)

# --- Tab 2: SVD Math Explained ---
with tab2:
    st.header("The Mathematics of Singular Value Decomposition")
    
    st.markdown(r"""
    ### 1. The Sparse Matrix Problem
    We start with a massive, sparse matrix $M$ where rows are users and columns are movies.
    $$M_{m \times n} = \begin{bmatrix} r_{11} & \cdots & r_{1n} \\ \vdots & \ddots & \vdots \\ r_{m1} & \cdots & r_{mn} \end{bmatrix}$$
    
    Most values are $0$ (unrated). Our goal is to fill in these blanks!
    """)
    
    st.divider()
    
    st.markdown(r"""
    ### 2. The Decomposition
    SVD decomposes $M$ into three matrices:
    $$M \approx U \cdot \Sigma \cdot V^T$$
    
    Where:
    - **$U$ (User Factors)**: Relates Users to Latent Concepts (e.g., likes Horror, likes Romance).
    - **$\Sigma$ (Weights)**: Diagonal matrix showing the strength of each concept.
    - **$V^T$ (Item Factors)**: Relates Movies to Latent Concepts.
    """)
    
    st.info("💡 Intuition: Instead of treating every user and movie independently, we find 'Concepts' (or latent factors) that link them together.")

    st.subheader(f"Current Decomposition with k={k_factors}")
    col1, col2, col3 = st.columns(3)
    col1.metric("User Matrix (U)", f"{U.shape}")
    col2.metric("Sigma Matrix (Σ)", f"({len(sigma)}, {len(sigma)})")
    col3.metric("Item Matrix (V^T)", f"{Vt.shape}")
    
    st.subheader("Singular Values (scree plot)")
    st.markdown("This plot shows how much information (variance) each latent factor captures.")
    st.plotly_chart(plot_singular_values(sigma), use_container_width=True)

# --- Tab 3: Matrix Visualization ---
with tab3:
    st.header("Visualizing the Components")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("User Latent Factors (U)")
        st.markdown("Users x Factors")
        st.plotly_chart(plot_heatmap(pd.DataFrame(U), title="U Matrix", subset_size=20), use_container_width=True)
        
    with col2:
        st.subheader("Movie Latent Factors (V^T)")
        st.markdown("Factors x Movies")
        st.plotly_chart(plot_heatmap(pd.DataFrame(Vt), title="V^T Matrix", subset_size=20), use_container_width=True)
        
    st.subheader("Interpreting Latent Factors")
    
    # Analyze top factors
    st.markdown("Let's look at the movies with the highest values for the first few factors to understand what they represent.")
    
    factor_id = st.slider("Select Factor to Inspect", 0, k_factors-1, 0)
    
    # Get top movies for this factor
    # Vt row 'factor_id' corresponds to this factor
    movie_weights = Vt[factor_id, :]
    movie_indices = np.argsort(movie_weights)
    
    # Top positive
    top_pos_indices = movie_indices[-10:][::-1]
    top_neg_indices = movie_indices[:10]
    
    # Map to titles
    # We need to map matrix column index back to movie_id then to title
    movie_ids = rating_matrix.columns
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Highest Weight Movies (Positive alignment)")
        for idx in top_pos_indices:
            mid = movie_ids[idx]
            title = movies_df[movies_df['movie_id'] == mid]['title'].values[0] if mid in movies_df['movie_id'].values else "Unknown"
            st.write(f"- {title} ({movie_weights[idx]:.4f})")
            
    with col2:
        st.markdown("#### Lowest Weight Movies (Negative alignment)")
        for idx in top_neg_indices:
            mid = movie_ids[idx]
            title = movies_df[movies_df['movie_id'] == mid]['title'].values[0] if mid in movies_df['movie_id'].values else "Unknown"
            st.write(f"- {title} ({movie_weights[idx]:.4f})")

# --- Tab 4: Predictions ---
with tab4:
    st.header(f"Predictions for User {selected_user}")
    
    # Predict everything
    predicted_matrix = predict_ratings(U, sigma, Vt, user_means)
    predicted_df = pd.DataFrame(predicted_matrix, index=rating_matrix.index, columns=rating_matrix.columns)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Rated Movies")
        user_row = rating_matrix.loc[selected_user]
        rated_movies = user_row[user_row > 0].index
        
        rated_df = pd.DataFrame({
            'Movie ID': rated_movies,
            'Actual Rating': user_row[rated_movies].values
        })
        # Merge titles
        rated_df = rated_df.merge(movies_df[['movie_id', 'title']], left_on='Movie ID', right_on='movie_id').drop('movie_id', axis=1)
        st.dataframe(rated_df)
        
    with col2:
        st.subheader("Top Recommended (Unwatched)")
        recs = get_recommendations(selected_user, rating_matrix, predicted_df, movies_df, n=10)
        st.dataframe(recs)
        
    st.subheader("Accuracy Metrics")
    rmse, mae = calculate_metrics(rating_matrix, predicted_df)
    
    m1, m2, m3 = st.columns(3)
    m1.metric("RMSE", f"{rmse:.4f}")
    m2.metric("MAE", f"{mae:.4f}")
    m3.metric("Compression Ratio", f"{(U.size + np.diag(sigma).size + Vt.size) / rating_matrix.size:.2%}")

# --- Tab 5: Exploration ---
with tab5:
    st.header("Interactive Latent Space")
    st.markdown("Visualizing Users and Movies in the reduced 2D space formed by the first two latent factors.")
    
    st.plotly_chart(plot_latent_space(U, Vt), use_container_width=True)
    
    st.info("Users and movies that are close together in this space sharing similar latent characteristics.")

# --- Footer ---
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit ")
