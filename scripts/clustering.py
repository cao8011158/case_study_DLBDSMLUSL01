"""
Clustering utilities for policing equity analysis.

This module provides implementations of various clustering algorithms
including PCA, K-Means, and DBSCAN for pattern discovery.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import umap
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def perform_pca(data, n_components=None, standardize=True):
    """
    Perform Principal Component Analysis.
    
    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data
    n_components : int or float, optional
        Number of components to keep. If None, keep all components.
        If float between 0 and 1, keep components that explain this
        proportion of variance.
    standardize : bool, default True
        Whether to standardize the data before PCA
        
    Returns
    -------
    dict
        Dictionary containing PCA results and transformed data
    """
    # Convert to numpy array if DataFrame
    if isinstance(data, pd.DataFrame):
        X = data.select_dtypes(include=[np.number]).values
        feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
    else:
        X = data
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    
    # Standardize data if requested
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        logger.info("Data standardized for PCA")
    
    # Fit PCA
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    
    # Create results dictionary
    results = {
        'pca_model': pca,
        'transformed_data': X_pca,
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_),
        'components': pca.components_,
        'feature_names': feature_names,
        'scaler': scaler if standardize else None
    }
    
    logger.info(f"PCA completed. Explained variance: {pca.explained_variance_ratio_[:5]}")
    return results


def perform_umap(data, n_components=2, n_neighbors=15, min_dist=0.1, 
                random_state=42, standardize=True):
    """
    Perform UMAP dimensionality reduction.
    
    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data
    n_components : int, default 2
        Number of components to reduce to
    n_neighbors : int, default 15
        Number of neighbors to consider
    min_dist : float, default 0.1
        Minimum distance between points in the embedding
    random_state : int, default 42
        Random state for reproducibility
    standardize : bool, default True
        Whether to standardize the data before UMAP
        
    Returns
    -------
    dict
        Dictionary containing UMAP results and transformed data
    """
    # Convert to numpy array if DataFrame
    if isinstance(data, pd.DataFrame):
        X = data.select_dtypes(include=[np.number]).values
        feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
    else:
        X = data
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    
    # Standardize data if requested
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        logger.info("Data standardized for UMAP")
    
    # Fit UMAP
    reducer = umap.UMAP(n_components=n_components, 
                       n_neighbors=n_neighbors,
                       min_dist=min_dist,
                       random_state=random_state)
    X_umap = reducer.fit_transform(X)
    
    # Create results dictionary
    results = {
        'umap_model': reducer,
        'transformed_data': X_umap,
        'feature_names': feature_names,
        'scaler': scaler if standardize else None
    }
    
    logger.info(f"UMAP completed. Reduced to {n_components} dimensions")
    return results


def perform_kmeans(data, n_clusters, random_state=42, standardize=True):
    """
    Perform K-Means clustering.
    
    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data
    n_clusters : int
        Number of clusters
    random_state : int, default 42
        Random state for reproducibility
    standardize : bool, default True
        Whether to standardize the data before clustering
        
    Returns
    -------
    dict
        Dictionary containing K-Means results and cluster assignments
    """
    # Convert to numpy array if DataFrame
    if isinstance(data, pd.DataFrame):
        X = data.select_dtypes(include=[np.number]).values
        feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
    else:
        X = data
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    
    # Standardize data if requested
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        logger.info("Data standardized for K-Means")
    
    # Fit K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    
    # Calculate cluster statistics
    silhouette_avg = silhouette_score(X, cluster_labels)
    calinski_harabasz = calinski_harabasz_score(X, cluster_labels)
    
    # Create results dictionary
    results = {
        'kmeans_model': kmeans,
        'cluster_labels': cluster_labels,
        'cluster_centers': kmeans.cluster_centers_,
        'inertia': kmeans.inertia_,
        'silhouette_score': silhouette_avg,
        'calinski_harabasz_score': calinski_harabasz,
        'feature_names': feature_names,
        'scaler': scaler if standardize else None
    }
    
    logger.info(f"K-Means completed with {n_clusters} clusters. "
               f"Silhouette score: {silhouette_avg:.3f}")
    return results


def perform_dbscan(data, eps=0.5, min_samples=5, standardize=True):
    """
    Perform DBSCAN clustering.
    
    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data
    eps : float, default 0.5
        Maximum distance between two samples for one to be considered
        as in the neighborhood of the other
    min_samples : int, default 5
        Number of samples in a neighborhood for a point to be considered
        as a core point
    standardize : bool, default True
        Whether to standardize the data before clustering
        
    Returns
    -------
    dict
        Dictionary containing DBSCAN results and cluster assignments
    """
    # Convert to numpy array if DataFrame
    if isinstance(data, pd.DataFrame):
        X = data.select_dtypes(include=[np.number]).values
        feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
    else:
        X = data
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    
    # Standardize data if requested
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        logger.info("Data standardized for DBSCAN")
    
    # Fit DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = dbscan.fit_predict(X)
    
    # Calculate cluster statistics
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = list(cluster_labels).count(-1)
    
    # Calculate silhouette score if more than 1 cluster
    if n_clusters > 1:
        # Remove noise points for silhouette calculation
        non_noise_mask = cluster_labels != -1
        if np.sum(non_noise_mask) > 1:
            silhouette_avg = silhouette_score(X[non_noise_mask], 
                                            cluster_labels[non_noise_mask])
        else:
            silhouette_avg = -1
    else:
        silhouette_avg = -1
    
    # Create results dictionary
    results = {
        'dbscan_model': dbscan,
        'cluster_labels': cluster_labels,
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'silhouette_score': silhouette_avg,
        'feature_names': feature_names,
        'scaler': scaler if standardize else None
    }
    
    logger.info(f"DBSCAN completed. Found {n_clusters} clusters, "
               f"{n_noise} noise points")
    return results


def find_optimal_clusters(data, max_clusters=10, method='kmeans', 
                         standardize=True, random_state=42):
    """
    Find optimal number of clusters using elbow method and silhouette analysis.
    
    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Input data
    max_clusters : int, default 10
        Maximum number of clusters to test
    method : str, default 'kmeans'
        Clustering method ('kmeans' or 'dbscan')
    standardize : bool, default True
        Whether to standardize the data
    random_state : int, default 42
        Random state for reproducibility
        
    Returns
    -------
    dict
        Dictionary containing optimal cluster analysis results
    """
    # Convert to numpy array if DataFrame
    if isinstance(data, pd.DataFrame):
        X = data.select_dtypes(include=[np.number]).values
    else:
        X = data
    
    # Standardize data if requested
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    
    if method == 'kmeans':
        inertias = []
        silhouette_scores = []
        k_range = range(2, max_clusters + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            cluster_labels = kmeans.fit_predict(X)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X, cluster_labels))
        
        # Find optimal k (elbow method approximation)
        # Calculate second derivative to find elbow
        if len(inertias) > 2:
            second_deriv = np.diff(inertias, 2)
            optimal_k = k_range[np.argmax(second_deriv) + 2]
        else:
            optimal_k = k_range[np.argmax(silhouette_scores)]
        
        results = {
            'method': 'kmeans',
            'k_range': list(k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'optimal_k': optimal_k,
            'scaler': scaler if standardize else None
        }
        
    elif method == 'dbscan':
        # For DBSCAN, we'll test different eps values
        eps_range = np.linspace(0.1, 2.0, 20)
        n_clusters_list = []
        silhouette_scores = []
        
        for eps in eps_range:
            dbscan = DBSCAN(eps=eps, min_samples=5)
            cluster_labels = dbscan.fit_predict(X)
            
            n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            n_clusters_list.append(n_clusters)
            
            if n_clusters > 1:
                non_noise_mask = cluster_labels != -1
                if np.sum(non_noise_mask) > 1:
                    silhouette_scores.append(silhouette_score(X[non_noise_mask], 
                                                            cluster_labels[non_noise_mask]))
                else:
                    silhouette_scores.append(-1)
            else:
                silhouette_scores.append(-1)
        
        # Find optimal eps (highest silhouette score with reasonable number of clusters)
        valid_indices = [i for i, score in enumerate(silhouette_scores) 
                        if score > 0 and 2 <= n_clusters_list[i] <= max_clusters]
        
        if valid_indices:
            optimal_idx = max(valid_indices, key=lambda i: silhouette_scores[i])
            optimal_eps = eps_range[optimal_idx]
        else:
            optimal_eps = eps_range[np.argmax(silhouette_scores)]
        
        results = {
            'method': 'dbscan',
            'eps_range': eps_range.tolist(),
            'n_clusters_list': n_clusters_list,
            'silhouette_scores': silhouette_scores,
            'optimal_eps': optimal_eps,
            'scaler': scaler if standardize else None
        }
    
    else:
        raise ValueError("Method must be 'kmeans' or 'dbscan'")
    
    logger.info(f"Optimal cluster analysis completed for {method}")
    return results


def save_clustering_results(results, output_dir='results/models'):
    """
    Save clustering results to file.
    
    Parameters
    ----------
    results : dict
        Clustering results dictionary
    output_dir : str, default 'results/models'
        Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save the results (excluding models for now)
    save_dict = {k: v for k, v in results.items() 
                if k not in ['pca_model', 'umap_model', 'kmeans_model', 'dbscan_model', 'scaler']}
    
    # Convert numpy arrays to lists for JSON serialization
    for key, value in save_dict.items():
        if isinstance(value, np.ndarray):
            save_dict[key] = value.tolist()
    
    # Save as pickle for now (can be extended to other formats)
    import pickle
    filename = f"clustering_results_{results.get('method', 'unknown')}.pkl"
    filepath = output_path / filename
    
    with open(filepath, 'wb') as f:
        pickle.dump(save_dict, f)
    
    logger.info(f"Clustering results saved to: {filepath}")


if __name__ == "__main__":
    # Example usage
    print("Clustering utilities loaded successfully!")
    print("Available functions:")
    print("- perform_pca(): Principal Component Analysis")
    print("- perform_umap(): UMAP dimensionality reduction")
    print("- perform_kmeans(): K-Means clustering")
    print("- perform_dbscan(): DBSCAN clustering")
    print("- find_optimal_clusters(): Find optimal number of clusters")
    print("- save_clustering_results(): Save results to file")
