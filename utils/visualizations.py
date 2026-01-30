import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

def plot_rating_distribution(ratings_df):
    """Plots the distribution of ratings."""
    fig = px.histogram(ratings_df, x='rating', nbins=5, title='Rating Distribution')
    fig.update_layout(bargap=0.1)
    return fig

def plot_heatmap(matrix, title="Rating Matrix Heatmap", subset_size=50):
    """Plots a heatmap of a subset of the matrix."""
    subset = matrix.iloc[:subset_size, :subset_size]
    fig = px.imshow(subset, title=title, aspect='auto', color_continuous_scale='RdBu_r')
    return fig

def plot_singular_values(sigma):
    """Plots the singular values (Scree plot)."""
    # Sigma is a diagonal matrix, extract diagonal
    singular_values = np.diag(sigma)
    
    cumulative_variance = np.cumsum(singular_values**2) / np.sum(singular_values**2)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=np.arange(1, len(singular_values)+1),
        y=singular_values,
        name='Singular Value'
    ))
    fig.add_trace(go.Scatter(
        x=np.arange(1, len(singular_values)+1),
        y=cumulative_variance * max(singular_values), # Scale to match bar chart range approx
        name='Cumulative Variance Explained',
        mode='lines+markers',
        yaxis='y2'
    ))
    
    fig.update_layout(
        title='Singular Values & Cumulative Variance',
        xaxis_title='Latent Factor Index',
        yaxis_title='Singular Value Magnitude',
        yaxis2=dict(
            title='Cumulative Variance',
            overlaying='y',
            side='right',
            range=[0, 1.1]
        ),
        legend=dict(x=0.7, y=1)
    )
    return fig

def plot_latent_space(U, Vt, k=2):
    """
    Plots users and movies in the first 2 latent dimensions.
    """
    # Create DataFrames for plotting
    u_df = pd.DataFrame(U[:, :2], columns=['Factor 1', 'Factor 2'])
    u_df['Type'] = 'User'
    u_df['ID'] = u_df.index
    
    # Transpose Vt to get movies as rows
    v_df = pd.DataFrame(Vt[:2, :].T, columns=['Factor 1', 'Factor 2'])
    v_df['Type'] = 'Movie'
    v_df['ID'] = v_df.index
    
    # Combine
    plot_df = pd.concat([u_df, v_df])
    
    fig = px.scatter(
        plot_df, 
        x='Factor 1', 
        y='Factor 2', 
        color='Type', 
        hover_data=['ID'],
        title=f'Latent Space Visualization (First 2 Factors)',
        opacity=0.6
    )
    return fig
