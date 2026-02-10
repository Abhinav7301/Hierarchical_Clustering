# Hierarchical Clustering

A comprehensive implementation of hierarchical clustering algorithm with interactive visualization using Streamlit.

## Overview

This project demonstrates hierarchical clustering, an unsupervised machine learning technique that groups similar data points into a hierarchy of clusters. The implementation includes both agglomerative (bottom-up) and divisive (top-down) approaches.

## Features

- **Interactive Web Interface**: Built with Streamlit for easy exploration
- **Multiple Linkage Methods**: Supports various linkage criteria (single, complete, average, ward)
- **Data Visualization**: Interactive dendrograms and scatter plots
- **Distance Metrics**: Euclidean, Manhattan, and other distance measures
- **Real Dataset Examples**: Includes sample data for testing
- **Customizable Parameters**: Adjust clustering parameters in real-time

## Project Structure

```
Hierarchical_Clustering/
├── app.py                    # Main Streamlit application
├── hierarchical.ipynb        # Jupyter notebook with detailed examples
├── decision_tree_model.pkl   # Serialized clustering models
├── scaled_data.csv          # Preprocessed data for clustering
├── Mall_Customers (3).csv   # Sample dataset
└── README.md                # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Abhinav7301/Hierarchical_Clustering.git
cd Hierarchical_Clustering
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Required packages:
   - pandas
   - numpy
   - scikit-learn
   - matplotlib
   - streamlit
   - seaborn

## Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

Then open your browser and navigate to `http://localhost:8501`

### Using Jupyter Notebook

```bash
jupyter notebook hierarchical.ipynb
```

## How It Works

### Hierarchical Clustering Process

1. **Initialize**: Start with each data point as a separate cluster
2. **Merge/Split**: Iteratively merge (agglomerative) or split (divisive) clusters based on distance metrics
3. **Create Dendrogram**: Build a tree structure showing the clustering hierarchy
4. **Cut Threshold**: Choose a distance threshold to determine final number of clusters

### Linkage Methods

- **Single Linkage**: Minimum distance between any two points in clusters
- **Complete Linkage**: Maximum distance between any two points in clusters
- **Average Linkage**: Mean distance between all pairs of points
- **Ward**: Minimizes within-cluster variance

## Parameters

- `n_clusters`: Number of final clusters to form
- `linkage`: Method for calculating distances between clusters
- `metric`: Distance metric (euclidean, manhattan, etc.)
- `threshold`: Distance threshold for cutting the dendrogram

## Example Output

The application generates:
- Dendrograms showing cluster hierarchy
- Scatter plots of clustered data
- Cluster statistics and summaries
- Silhouette analysis for cluster quality evaluation

## Performance Considerations

- Time Complexity: O(n² log n) to O(n³) depending on linkage method
- Space Complexity: O(n²) for distance matrix
- Works well with small to medium datasets (< 10,000 points)

## Applications

- Customer segmentation
- Gene sequence analysis
- Document clustering
- Image segmentation
- Taxonomy creation

## Known Issues

- For large datasets (>10,000 samples), computation may be slow
- Memory usage increases with dataset size due to distance matrix

## Future Enhancements

- [ ] Support for larger datasets with approximate algorithms
- [ ] Additional distance metrics (Minkowski, Mahalanobis)
- [ ] Parallel processing for improved performance
- [ ] Export results to CSV/JSON
- [ ] Advanced visualization options

## Contributing

Contributions are welcome! Please feel free to:
- Report issues
- Suggest enhancements
- Submit pull requests

## License

This project is open source and available under the MIT License.

## Contact

For questions or feedback, please reach out through GitHub issues.

## References

- [Scikit-learn Hierarchical Clustering Documentation](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering)
- [Dendrograms and Hierarchical Clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering)
- [Distance Metrics in Machine Learning](https://en.wikipedia.org/wiki/Distance)

---

**Last Updated**: February 2026
**Author**: Abhinav7301
