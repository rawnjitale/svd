import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data
def load_data():
    """
    Loads the MovieLens 100K dataset from the official URL.
    Returns:
        ratings_df: DataFrame containing user-item ratings
        movies_df: DataFrame containing movie metadata
    """
    # URLs for the dataset
    ratings_url = "http://files.grouplens.org/datasets/movielens/ml-100k/u.data"
    movies_url = "http://files.grouplens.org/datasets/movielens/ml-100k/u.item"

    # Load ratings
    ratings_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
    ratings_df = pd.read_csv(ratings_url, sep='\t', names=ratings_cols, encoding='latin-1')

    # Load movies
    movies_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url', 
                   'unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy', 
                   'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 
                   'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
    movies_df = pd.read_csv(movies_url, sep='|', names=movies_cols, encoding='latin-1')
    
    # Merge to get movie titles in ratings if needed, but keeping them separate is often better for matrix creation
    return ratings_df, movies_df

def create_rating_matrix(ratings_df):
    """
    Converts the ratings DataFrame into a user-item matrix.
    Rows: Users
    Columns: Movies
    Values: Ratings
    """
    # Create pivot table
    rating_matrix = ratings_df.pivot(index='user_id', columns='movie_id', values='rating').fillna(0)
    return rating_matrix

def get_dataset_stats(ratings_df, rating_matrix):
    """
    Returns basic statistics about the dataset.
    """
    n_users = rating_matrix.shape[0]
    n_movies = rating_matrix.shape[1]
    n_ratings = ratings_df.shape[0]
    sparsity = 1 - (n_ratings / (n_users * n_movies))
    
    return {
        'n_users': n_users,
        'n_movies': n_movies,
        'n_ratings': n_ratings,
        'sparsity': sparsity
    }
