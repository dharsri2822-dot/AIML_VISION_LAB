from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

UNIT3_DATA = {
    "title": "UNIT - III: Supervised Learning",
    "description": "Linear & Logistic Regression, Gradient Descent, Decision Trees, Random Forests, and SVM.",
    "algorithms": [
        {
            "id": "regression",
            "name": "Linear & Logistic Regression - Exp 5",
            "theory": "Linear regression predicts continuous values; Logistic regression models disease probability via Sigmoid function.",
            "steps": ["Initialize Weights", "Compute Loss", "Update via Gradient Descent", "Evaluate Boundary"],
            "pros": ["Highly interpretable weights", "Fast convergence"],
            "cons": ["Limited on complex non-linear boundaries"]
        },
        {
            "id": "decision_tree_rf",
            "name": "Decision Tree & Random Forest - Exp 6",
            "theory": "Decision Trees split features using Gini/Entropy. Random Forests combine multiple trees via bagging to prevent overfitting.",
            "steps": ["Calculate Gini / Entropy", "Split Decision Nodes", "Aggregate Forest Trees", "Output Majority Vote"],
            "pros": ["Mirrors clinical flowcharts", "No feature scaling needed"],
            "cons": ["Single trees can overfit"]
        },
        {
            "id": "svm",
            "name": "Support Vector Machine (SVM) - Exp 7",
            "theory": "Finds the maximum-margin hyperplane separating healthy vs. abnormal classes using RBF/Linear kernels.",
            "steps": ["Scale Features", "Apply Kernel Transform", "Maximize Support Vector Margin", "Predict Class"],
            "pros": ["High accuracy on medical scans", "Works well in high dimensions"],
            "cons": ["Requires tuning C and Gamma"]
        }
    ]
}

def get_unit3_model(algo_id: str):
    if algo_id == "regression":
        return LogisticRegression()
    elif algo_id == "decision_tree_rf":
        return RandomForestClassifier(n_estimators=50, random_state=42)
    return SVC(probability=True, random_state=42)
from sklearn.linear_model import LinearRegression, BayesianRidge, LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

UNIT3_DATA = {
    "title": "UNIT - III: Supervised Learning",
    "description": "Introduction to ML, Linear & Bayesian Regression, Gradient Descent, Discriminant & Logistic Models, Naive Bayes, SVM, Decision Tree, and Random Forest.",
    "algorithms": [
        {
            "id": "intro_ml",
            "name": "1. Introduction to Machine Learning",
            "theory": "Supervised learning trains a mapping function f(X) -> Y from labeled input-output pairs (features X, target labels Y) to predict continuous outputs (Regression) or discrete categories (Classification).",
            "steps": ["Collect Labeled Dataset (X, Y)", "Split into Train & Test Sets", "Fit Model Parameters", "Evaluate Generalization Error"],
            "pros": ["Learns patterns automatically from data", "Broad applicability across biomedical tasks"],
            "cons": ["Requires clean, representative labeled training data"]
        },
        {
            "id": "linear_regression",
            "name": "2. Linear Regression (Single, Multiple & Least Squares)",
            "theory": "Models a continuous target y as a linear combination of input features: y = w0 + w1*x1 + ... + wn*xn. Ordinary Least Squares (OLS) finds weights w that minimize the Sum of Squared Residuals (SSR).",
            "steps": ["Formulate Linear Hypothesis", "Compute Residual Sum of Squares (Loss)", "Solve Normal Equation / Minimize Loss", "Predict Continuous Biomarker"],
            "pros": ["Simple, fast, and closed-form solution", "Clear interpretation of feature weights"],
            "cons": ["Sensitive to outliers and assumes linear relationships"]
        },
        {
            "id": "bayesian_regression",
            "name": "3. Bayesian Linear Regression",
            "theory": "Places a Gaussian prior probability distribution over the model weights w instead of finding a single point estimate, yielding a full posterior predictive distribution with uncertainty bounds.",
            "steps": ["Define Prior Distribution over Weights P(w)", "Compute Likelihood of Observed Data", "Calculate Posterior Weight Distribution", "Predict Mean & Confidence Interval"],
            "pros": ["Quantifies prediction uncertainty", "Automatically prevents overfitting via prior regularization"],
            "cons": ["Higher computational cost than standard OLS"]
        },
        {
            "id": "gradient_descent",
            "name": "4. Gradient Descent Optimization",
            "theory": "An iterative first-order optimization algorithm that updates model weights in the opposite direction of the loss function's gradient: w = w - alpha * dL/dw, where alpha is the learning rate.",
            "steps": ["Initialize Weights Randomly", "Compute Cost Function & Gradient", "Step Opposite to Gradient (Learning Rate alpha)", "Repeat Until Convergence"],
            "pros": ["Scales to millions of features and samples", "Works for any differentiable loss function"],
            "cons": ["Requires tuning learning rate; can get stuck in saddle points"]
        },
        {
            "id": "discriminant_model",
            "name": "5. Linear Classification: Discriminant Function",
            "theory": "Constructs an explicit linear decision boundary w^T x + w0 = 0 (such as Fisher's Linear Discriminant / Perceptron) that directly assigns each input vector x to a specific class without computing probabilities.",
            "steps": ["Project Features onto Weight Vector", "Compare Against Decision Threshold", "Assign Discrete Class Label", "Adjust Boundary on Misclassifications"],
            "pros": ["Fast geometric classification", "Maximizes class separability (LDA)"],
            "cons": ["Does not provide class probability confidence scores"]
        },
        {
            "id": "logistic_regression",
            "name": "6. Probabilistic Discriminative: Logistic Regression",
            "theory": "Models the posterior class probability P(C1|x) directly by passing a linear combination through the Sigmoid (logistic) function: sigma(z) = 1 / (1 + e^-z), trained via Cross-Entropy loss.",
            "steps": ["Compute Linear Score z = w^T x + b", "Apply Sigmoid Function (0 to 1)", "Minimize Binary Cross-Entropy Loss", "Threshold Probability (e.g., > 0.5)"],
            "pros": ["Outputs well-calibrated disease probabilities", "Low variance and highly interpretable"],
            "cons": ["Linear decision boundary unless polynomial/kernel features are added"]
        },
        {
            "id": "generative_nb",
            "name": "7. Probabilistic Generative Model: Naive Bayes",
            "theory": "Models the class-conditional distribution P(x|C) and class priors P(C) first, then uses Bayes' theorem to infer posterior class probabilities P(C|x) for classification.",
            "steps": ["Model Class-Conditional Density P(x|C)", "Compute Prior P(C)", "Invert via Bayes Theorem", "Classify Sample"],
            "pros": ["Can generate synthetic samples", "Needs fewer training examples than discriminative models"],
            "cons": ["Strong feature independence assumption"]
        },
        {
            "id": "svm",
            "name": "8. Maximum Margin Classifier: Support Vector Machine (SVM)",
            "theory": "Finds the optimal separating hyperplane that maximizes the geometric margin between the closest data points (Support Vectors) of different classes, using Kernel tricks (RBF, Poly) for non-linear separation.",
            "steps": ["Scale Input Features", "Apply Kernel Mapping", "Maximize Margin (2 / ||w||)", "Classify Using Support Vectors"],
            "pros": ["Excellent accuracy in high-dimensional spaces", "Memory efficient (depends only on support vectors)"],
            "cons": ["Slow on very large datasets; requires tuning C and Gamma"]
        },
        {
            "id": "decision_tree",
            "name": "9. Decision Tree Classifier",
            "theory": "Recursively partitions the feature space into axis-aligned regions using greedy splitting criteria like Information Gain (Entropy) or Gini Impurity, forming an interpretable tree of IF-ELSE rules.",
            "steps": ["Measure Node Impurity (Gini/Entropy)", "Select Feature with Highest Information Gain", "Split into Child Branches", "Assign Majority Class at Leaf Nodes"],
            "pros": ["Easy to visualize and explain to clinicians", "Handles both numerical and categorical data without scaling"],
            "cons": ["High variance; prone to overfitting deep trees"]
        },
        {
            "id": "random_forest",
            "name": "10. Random Forests",
            "theory": "An ensemble of decorrelated Decision Trees trained on bootstrap samples of the data, where each split considers only a random subset of features, combining predictions via majority voting.",
            "steps": ["Create Bootstrap Data Subsets", "Train Trees with Random Feature Subsets", "Collect Predictions from All Trees", "Aggregate via Majority Voting"],
            "pros": ["Significantly reduces overfitting compared to single trees", "Provides reliable feature importance rankings"],
            "cons": ["Less interpretable than a single Decision Tree"]
        }
    ]
}

def get_unit3_model(algo_id: str):
    if algo_id in ["linear_regression", "gradient_descent"]:
        return LogisticRegression()
    elif algo_id == "bayesian_regression":
        return LogisticRegression(C=0.5)
    elif algo_id == "discriminant_model":
        return RidgeClassifier()
    elif algo_id == "logistic_regression":
        return LogisticRegression()
    elif algo_id == "generative_nb":
        return GaussianNB()
    elif algo_id == "decision_tree":
        return DecisionTreeClassifier(max_depth=5, random_state=42)
    elif algo_id == "random_forest":
        return RandomForestClassifier(n_estimators=50, random_state=42)
    return SVC(probability=True, random_state=42)
