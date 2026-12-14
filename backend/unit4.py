from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.mixture import GaussianMixture

UNIT4_DATA = {
    "title": "UNIT - IV: Ensemble & Unsupervised Learning",
    "description": "Voting, Bagging, Boosting, Stacking, K-Means, KNN, and Gaussian Mixture Models (GMM + EM).",
    "algorithms": [
        {
            "id": "ensemble",
            "name": "Ensemble Methods (Voting & Boosting) - Exp 8",
            "theory": "Combines multiple base models (Logistic Regression, Random Forest, AdaBoost) for higher diagnostic accuracy.",
            "steps": ["Train Base Learners", "Re-weight Hard Samples", "Soft Voting Aggregation", "Compute Metrics"],
            "pros": ["Outperforms single classifiers", "Reduces variance"],
            "cons": ["Higher training time"]
        },
        {
            "id": "clustering_gmm",
            "name": "K-Means & GMM (EM) Clustering - Exp 9",
            "theory": "Groups unlabeled patient or image pixel data into clusters using Expectation Maximization (E-step & M-step).",
            "steps": ["Initialize K Components", "E-Step: Compute Responsibilities", "M-Step: Update Means/Covariances", "Segment Clusters"],
            "pros": ["No labeled data required", "Soft probabilistic clustering"],
            "cons": ["Must choose cluster count K"]
        }
    ]
}

def get_unit4_model(algo_id: str):
    if algo_id == "clustering_gmm":
        return GaussianMixture(n_components=2, random_state=42)
    return VotingClassifier(estimators=[
        ('lr', LogisticRegression()),
        ('rf', RandomForestClassifier(n_estimators=30, random_state=42)),
        ('ada', AdaBoostClassifier(n_estimators=30, random_state=42))
    ], voting='soft')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier, BaggingClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

UNIT4_DATA = {
    "title": "UNIT - IV: Ensemble & Unsupervised Learning",
    "description": "Model combination schemes, Voting, Bagging, Boosting, Stacking, K-Means, KNN, and Gaussian Mixture Models (GMM + EM).",
    "algorithms": [
        {
            "id": "model_combination",
            "name": "1. Combining Multiple Learners (Model Combination Schemes)",
            "theory": "Combining diverse models reduces overall generalization error by averaging out individual model biases and variances through multi-expert fusion strategies (averaging, weighted sum, cascading).",
            "steps": ["Train Diverse Base Models", "Generate Individual Predictions", "Apply Fusion / Combination Rule", "Output Consolidated Decision"],
            "pros": ["Higher robustness than any single model", "Mitigates individual model weaknesses"],
            "cons": ["Increased computation and deployment complexity"]
        },
        {
            "id": "voting",
            "name": "2. Voting Classifier (Hard & Soft Voting)",
            "theory": "Hard Voting predicts the class label that receives the majority of votes across classifiers; Soft Voting averages predicted class probabilities and picks the highest probability class.",
            "steps": ["Train Heterogeneous Classifiers (LR, RF, SVM)", "Collect Predicted Labels / Probabilities", "Compute Majority Vote or Weighted Average", "Assign Final Class"],
            "pros": ["Simple yet effective ensemble technique", "Soft voting leverages confidence scores"],
            "cons": ["Requires well-calibrated probability estimates for soft voting"]
        },
        {
            "id": "bagging",
            "name": "3. Bagging (Bootstrap Aggregating)",
            "theory": "Trains multiple instances of the same base estimator in parallel on random subsets of the training data drawn with replacement (bootstrap samples), reducing model variance.",
            "steps": ["Draw N Bootstrap Samples with Replacement", "Train Base Models in Parallel", "Aggregate Outputs (Voting/Averaging)", "Reduce Variance"],
            "pros": ["Prevents overfitting in high-variance models", "Easily parallelizable"],
            "cons": ["Does not reduce bias in underfitting models"]
        },
        {
            "id": "boosting",
            "name": "4. Boosting (AdaBoost & Gradient Boosting)",
            "theory": "Trains weak learners sequentially, where each new model focuses specifically on correcting the misclassified samples of previous models by increasing their sample weights.",
            "steps": ["Initialize Equal Sample Weights", "Train Weak Learner", "Increase Weights of Misclassified Points", "Combine Learners by Weighted Accuracy"],
            "pros": ["Converts weak learners into high-accuracy strong learners", "Reduces both bias and variance"],
            "cons": ["Sensitive to noisy outliers; sequential training is slower"]
        },
        {
            "id": "stacking",
            "name": "5. Stacking (Stacked Generalization)",
            "theory": "Trains multiple diverse Level-0 base models and uses their out-of-fold predictions as input features to train a Level-1 Meta-Learner that learns how best to combine them.",
            "steps": ["Train Level-0 Base Models", "Generate Out-of-Fold Predictions", "Train Level-1 Meta-Classifier on Predictions", "Predict Final Output"],
            "pros": ["Learns optimal non-linear combination of diverse models", "Top performer in competitive ML"],
            "cons": ["Risk of overfitting meta-learner without cross-validation"]
        },
        {
            "id": "kmeans",
            "name": "6. Unsupervised Learning: K-Means Clustering",
            "theory": "Partitions unlabeled data into K distinct clusters by iteratively assigning each data point to its nearest centroid and updating centroids to the mean of assigned points.",
            "steps": ["Initialize K Cluster Centroids", "Assign Points to Nearest Centroid", "Recompute Cluster Means", "Repeat Until Centroids Stabilize"],
            "pros": ["Fast, simple, and scales well to large datasets", "Great for medical image segmentation"],
            "cons": ["Must specify K manually; assumes spherical clusters"]
        },
        {
            "id": "knn",
            "name": "7. Instance-Based Learning: K-Nearest Neighbors (KNN)",
            "theory": "A non-parametric lazy learner that stores all training instances and classifies a new query point based on the majority label of its K closest neighbors using Euclidean/Manhattan distance.",
            "steps": ["Store Training Dataset", "Compute Distance to All Training Points", "Select K Nearest Neighbors", "Assign Majority Class"],
            "pros": ["Zero training time; naturally handles multi-class boundaries", "No assumptions about data distribution"],
            "cons": ["Slow prediction on large datasets; sensitive to feature scaling"]
        },
        {
            "id": "gmm_em",
            "name": "8. Gaussian Mixture Models (GMM) & Expectation Maximization (EM)",
            "theory": "Models data as a mixture of K Gaussian distributions with unknown parameters. The EM algorithm alternates between the E-step (computing soft cluster probabilities) and M-step (updating means, covariances, and mixing weights).",
            "steps": ["Initialize Gaussian Means & Covariances", "E-Step: Calculate Posterior Responsibilities", "M-Step: Update Gaussian Parameters", "Converge to Maximum Likelihood"],
            "pros": ["Provides soft probabilistic cluster assignments", "Handles elliptical clusters of varying shapes"],
            "cons": ["Can converge to local optima depending on initialization"]
        }
    ]
}

def get_unit4_model(algo_id: str):
    if algo_id == "bagging":
        return BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=20, random_state=42)
    elif algo_id == "boosting":
        return AdaBoostClassifier(n_estimators=40, random_state=42)
    elif algo_id == "stacking":
        return StackingClassifier(estimators=[('lr', LogisticRegression()), ('rf', RandomForestClassifier(n_estimators=20, random_state=42))], final_estimator=LogisticRegression())
    elif algo_id == "kmeans":
        return KMeans(n_clusters=2, n_init=10, random_state=42)
    elif algo_id == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    elif algo_id == "gmm_em":
        return GaussianMixture(n_components=2, random_state=42)
    return VotingClassifier(estimators=[
        ('lr', LogisticRegression()),
        ('rf', RandomForestClassifier(n_estimators=30, random_state=42)),
        ('ada', AdaBoostClassifier(n_estimators=30, random_state=42))
    ], voting='soft')
