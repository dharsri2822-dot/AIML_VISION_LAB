from sklearn.naive_bayes import GaussianNB

UNIT2_DATA = {
    "title": "UNIT - II: Probabilistic Reasoning",
    "description": "Acting under uncertainty, Bayesian inference, Naive Bayes, Bayesian Networks, and Causal Networks.",
    "algorithms": [
        {
            "id": "naive_bayes",
            "name": "Naive Bayes Classifier - Exp 3",
            "theory": "Applies Bayes' Theorem P(Disease|Symptoms) = P(Symptoms|Disease)P(Disease)/P(Symptoms) assuming feature independence.",
            "steps": ["Compute Prior P(Class)", "Compute Likelihood P(X|Class)", "Apply Bayes Rule", "Select MAP Class"],
            "pros": ["Fast training on clinical data", "Works with small samples"],
            "cons": ["Assumes independent symptoms"]
        },
        {
            "id": "bayesian_network",
            "name": "Bayesian Networks & EM - Exp 4 & 10",
            "theory": "Directed Acyclic Graph (DAG) representing conditional dependencies between diseases, risk factors, and lab test results.",
            "steps": ["Build Causal DAG", "Define CPT Tables", "Observe Patient Evidence", "Run Posterior / EM Inference"],
            "pros": ["Models causal medical relationships", "Handles missing data via EM"],
            "cons": ["Exact inference is slow on dense graphs"]
        }
    ]
}

def get_unit2_model(algo_id: str):
    return GaussianNB()
from sklearn.naive_bayes import GaussianNB, BernoulliNB

UNIT2_DATA = {
    "title": "UNIT - II: Probabilistic Reasoning",
    "description": "Acting under uncertainty, Bayesian inference, Naive Bayes, Bayesian Networks, Exact & Approximate Inference, and Causal Networks.",
    "algorithms": [
        {
            "id": "uncertainty",
            "name": "1. Acting Under Uncertainty",
            "theory": "In real clinical practice, symptoms are noisy and test results have false positives/negatives. Probability theory quantifies degrees of belief instead of rigid true/false logic, combining probability with Utility Theory (Maximum Expected Utility).",
            "steps": ["Identify Uncertain Clinical Variables", "Assign Prior Probabilities", "Define Utility / Risk Weights", "Choose Action Maximizing Expected Utility"],
            "pros": ["Handles incomplete and noisy sensor data", "Rational decision-making under clinical risk"],
            "cons": ["Requires accurate probability estimates"]
        },
        {
            "id": "bayesian_inference",
            "name": "2. Bayesian Inference",
            "theory": "Updates the probability of a hypothesis (disease) as new evidence (lab tests/symptoms) arrives using Bayes' Theorem: P(H|E) = [P(E|H) * P(H)] / P(E).",
            "steps": ["Set Prior Belief P(H)", "Measure Likelihood of Evidence P(E|H)", "Compute Marginal Evidence P(E)", "Calculate Posterior Probability P(H|E)"],
            "pros": ["Mathematically rigorous belief updating", "Naturally incorporates medical prevalence rates"],
            "cons": ["Computing P(E) over many variables can be complex"]
        },
        {
            "id": "naive_bayes",
            "name": "3. Naive Bayes Models",
            "theory": "A probabilistic classifier applying Bayes' theorem with the 'naive' assumption that all features/symptoms are conditionally independent given the disease class.",
            "steps": ["Estimate Class Priors P(C)", "Estimate Feature Distributions P(Xi|C)", "Multiply Conditional Likelihoods", "Predict Highest Posterior Class"],
            "pros": ["Extremely fast training and prediction", "Works well with high-dimensional data & small datasets"],
            "cons": ["Independence assumption rarely holds completely in correlated symptoms"]
        },
        {
            "id": "bayesian_network",
            "name": "4. Bayesian Networks (Belief Networks)",
            "theory": "A Directed Acyclic Graph (DAG) where nodes represent random variables and directed edges represent direct probabilistic dependencies, quantified via Conditional Probability Tables (CPTs).",
            "steps": ["Identify Domain Variables (Nodes)", "Draw Conditional Dependency Edges (DAG)", "Populate Conditional Probability Tables (CPTs)", "Encode Full Joint Distribution Compactly"],
            "pros": ["Compact representation of joint probabilities", "Visual and interpretable clinical reasoning"],
            "cons": ["Designing network structure requires domain expertise"]
        },
        {
            "id": "exact_inference_bn",
            "name": "5. Exact Inference in Bayesian Networks",
            "theory": "Computes exact posterior probabilities P(Query | Evidence) using Variable Elimination or Junction Tree algorithms by summing out hidden (non-query, non-evidence) variables.",
            "steps": ["Set Observed Evidence Variables", "Order Hidden Variables", "Multiply & Marginalize Factors (Variable Elimination)", "Normalize Final Posterior"],
            "pros": ["100% mathematically exact probabilities", "Fast on polytrees (singly connected networks)"],
            "cons": ["NP-hard on large, densely connected networks"]
        },
        {
            "id": "approx_inference_bn",
            "name": "6. Approximate Inference in BN (MCMC & Sampling)",
            "theory": "When exact inference is too slow, Monte Carlo sampling methods (Rejection Sampling, Likelihood Weighting, Gibbs Sampling / MCMC) approximate posterior probabilities by generating random samples.",
            "steps": ["Fix Evidence Variables", "Generate Random Samples from Network", "Weight or Filter Samples by Evidence", "Estimate Posterior Frequency"],
            "pros": ["Scales to massive, complex networks", "Anytime algorithm (accuracy improves with more samples)"],
            "cons": ["Slower convergence when evidence is very rare"]
        },
        {
            "id": "causal_networks",
            "name": "7. Causal Networks (Do-Calculus & Interventions)",
            "theory": "Extends Bayesian Networks by encoding cause-and-effect rather than mere correlation. Allows answering interventional queries P(Recovery | do(Treatment)) by mutilating incoming edges to the intervened node.",
            "steps": ["Model True Causal Graph", "Apply Intervention do(X = x)", "Remove Incoming Edges to X", "Predict Causal Effect on Outcome"],
            "pros": ["Distinguishes correlation from true causation", "Essential for clinical trial & treatment planning"],
            "cons": ["Requires strong causal assumptions to avoid confounding bias"]
        }
    ]
}

def get_unit2_model(algo_id: str):
    return GaussianNB()
