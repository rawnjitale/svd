import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.metrics import mean_squared_error, mean_absolute_error

def perform_svd(rating_matrix, k):
    """
    Performs Singular Value Decomposition (SVD) on the rating matrix.
    
    Args:
        rating_matrix (pd.DataFrame): User-Item rating matrix.
        k (int): Number of latent factors to keep.
        
    Returns:
        U (numpy.ndarray): User-feature matrix.
        sigma (numpy.ndarray): Diagonal matrix of singular values.
        Vt (numpy.ndarray): Feature-item matrix.
        user_ratings_mean (numpy.ndarray): Mean rating for each user (for normalization).
    """
    # Convert DataFrame to numpy array
    matrix = rating_matrix.values
    
    # Normalize by subtracting user means
    user_ratings_mean = np.mean(matrix, axis=1)
    matrix_demeaned = matrix - user_ratings_mean.reshape(-1, 1)
    
    # Perform SVD using scipy
    # k must be less than min(matrix.shape) - 1 for svds
    k = min(k, min(matrix.shape) - 1)
    
    U, sigma, Vt = svds(matrix_demeaned, k=k)
    
    # svds returns eigenvalues in ascending order, so we reverse them
    sigma = np.diag(sigma)[::-1]
    U = U[:, ::-1]
    Vt = Vt[::-1, :]
    
    return U, sigma, Vt, user_ratings_mean

def predict_ratings(U, sigma, Vt, user_ratings_mean):
    """
    Reconstructs the rating matrix from SVD components.
    
    Returns:
        predicted_ratings (numpy.ndarray): Reconstructed rating matrix.
    """
    # Reconstruct matrix: U * Sigma * Vt + Mean
    predicted_ratings_demeaned = np.dot(np.dot(U, sigma), Vt)
    predicted_ratings = predicted_ratings_demeaned + user_ratings_mean.reshape(-1, 1)
    
    return predicted_ratings

def get_recommendations(user_id, rating_matrix, predicted_ratings_df, movies_df, n=10):
    """
    Generates top N movie recommendations for a specific user.
    """
    # Get user's actual ratings (non-zero)
    user_row = rating_matrix.loc[user_id]
    already_rated = user_row[user_row > 0].index.tolist()
    
    # Get predicted ratings for this user
    user_predictions = predicted_ratings_df.loc[user_id]
    
    # Filter out already rated movies
    recommendations = user_predictions.drop(already_rated).sort_values(ascending=False).head(n)
    
    # Merge with movie details
    rec_df = pd.DataFrame(recommendations).reset_index()
    rec_df.columns = ['movie_id', 'predicted_rating']
    rec_df = rec_df.merge(movies_df[['movie_id', 'title', 'release_date']], on='movie_id')
    
    return rec_df

def calculate_metrics(actual_matrix, predicted_matrix):
    """
    Calculates RMSE and MAE between actual and predicted ratings.
    Only considers entries that were actually rated (non-zero in actual matrix).
    """
    actual_values = actual_matrix.values
    predicted_values = predicted_matrix.values
    
    # Mask for only non-zero actual ratings
    mask = actual_values > 0
    
    y_true = actual_values[mask]
    y_pred = predicted_values[mask]
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    return rmse, mae
