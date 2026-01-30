# SVD Movie Recommendation System

A comprehensive movie recommendation system built with Streamlit that uses Singular Value Decomposition (SVD) to provide personalized movie suggestions. This project not only generates recommendations but also serves as an educational tool to explain the mathematics behind matrix factorization.

## 🌟 Features

- ** Dataset Overview**: Visualize the MovieLens dataset with rating distributions, sparsity heatmaps, and dataset statistics.
- ** Interactive Math**: Step-by-step explanation of SVD ($M \approx U \cdot \Sigma \cdot V^T$) with real-time parameter tuning.
- ** Decomposition Visualization**: Explore the User (U) and Item (V^T) latent factor matrices and interpret what specific factors represent.
- ** Predictions**: View actual vs. predicted ratings, get top recommendations for any user, and analyze model accuracy (RMSE, MAE).
- ** Latent Space Exploration**: Interactive 2D visualization of users and movies in the latent feature space.

##  Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Install dependencies**:
    Ensure you have Python installed, then run:
    ```bash
    pip install -r requirements.txt
    ```

##  Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser.

##  Project Structure

-   `app.py`: Main Streamlit application file containing the UI layout and interaction logic.
-   `utils/`:
    -   `data_loader.py`: Functions to load and preprocess the MovieLens dataset.
    -   `svd_engine.py`: Core logic for performing SVD, making predictions, and calculating metrics.
    -   `visualizations.py`: Helper functions for generating Plotly charts and heatmaps.
-   `requirements.txt`: List of Python libraries required to run the project.

##  Technologies Used

-   **Python**: Core programming language.
-   **Streamlit**: Web framework for creating the interactive dashboard.
-   **Pandas & NumPy**: Data manipulation and numerical operations.
-   **SciPy**: Used for sparse matrix computations (SVD).
-   **Plotly**: Interactive charting and visualizations.
-   **Scikit-learn**: Metric calculations (RMSE, MAE).

## SVD

Singular Value Decomposition constitutes a matrix factorization method that reduces the dimensionality of the user-item rating matrix. It captures the underlying "latent factors" (like genre preferences or movie characteristics) that best explain the variance in ratings, allowing us to predict missing entries (unrated movies).

---
Built with ❤️ using Streamlit
