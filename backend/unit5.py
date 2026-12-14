from sklearn.neural_network import MLPClassifier

UNIT5_DATA = {
    "title": "UNIT - V: Neural Networks",
    "description": "Perceptron, MLP, ReLU activation, SGD, Backpropagation, Batch Normalization, and Dropout.",
    "algorithms": [
        {
            "id": "mlp_nn",
            "name": "Multilayer Perceptron & Backprop - Exp 11",
            "theory": "Artificial neurons apply weighted sums + ReLU activation, learning weights via gradient descent and backpropagation.",
            "steps": ["Forward Pass", "Apply ReLU Activation", "Compute Loss Error", "Backpropagate & Update Weights"],
            "pros": ["Learns non-linear patterns", "Universal approximator"],
            "cons": ["Prone to vanishing gradient if too deep"]
        },
        {
            "id": "deep_nn",
            "name": "Deep Neural Network (BatchNorm + Dropout) - Exp 12",
            "theory": "Deep multi-layer network using ReLU, Batch Normalization, and Dropout regularization for medical data.",
            "steps": ["Feature Input Layer", "Deep Hidden Layers (64-32-16)", "Regularization & Stabilization", "Final Output Prediction"],
            "pros": ["High accuracy on complex biomedical signals", "Prevents overfitting"],
            "cons": ["Needs larger training sets"]
        }
    ]
}

def get_unit5_model(algo_id: str):
    if algo_id == "deep_nn":
        return MLPClassifier(hidden_layer_sizes=(64, 32, 16), max_iter=500, random_state=42)
    return MLPClassifier(hidden_layer_sizes=(32,), max_iter=400, random_state=42)
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier

UNIT5_DATA = {
    "title": "UNIT - V: Neural Networks",
    "description": "Perceptron, MLP, Activation Functions, Gradient Descent & SGD, Backpropagation, Deep Networks, Vanishing Gradient, ReLU, Hyperparameter Tuning, Batch Norm, Regularization, and Dropout.",
    "algorithms": [
        {
            "id": "perceptron",
            "name": "1. Single-Layer Perceptron",
            "theory": "The fundamental building block of neural networks: computes a weighted sum of inputs z = sum(w_i * x_i) + b and passes it through a step/threshold activation function for binary linear classification.",
            "steps": ["Multiply Inputs by Weights", "Add Bias Term", "Apply Step Activation Function", "Update Weights on Error"],
            "pros": ["Simple mathematical model of a biological neuron", "Guaranteed convergence for linearly separable data"],
            "cons": ["Cannot solve non-linear problems like XOR"]
        },
        {
            "id": "mlp",
            "name": "2. Multilayer Perceptron (MLP)",
            "theory": "A feedforward artificial neural network consisting of an input layer, one or more hidden layers of non-linear neurons, and an output layer—capable of approximating any continuous non-linear function.",
            "steps": ["Feed Input Vector to Hidden Layers", "Compute Weighted Sums + Non-Linear Activations", "Propagate to Output Layer", "Compute Prediction"],
            "pros": ["Universal function approximator", "Learns complex hierarchical representations"],
            "cons": ["Requires careful tuning of architecture and learning rate"]
        },
        {
            "id": "activation_functions",
            "name": "3. Activation Functions (Sigmoid, Tanh, Softmax)",
            "theory": "Introduce non-linearity into neural networks so they can learn complex mappings. Sigmoid squashes values to (0,1), Tanh to (-1,1), and Softmax converts output logits into a multi-class probability distribution.",
            "steps": ["Receive Pre-Activation Linear Sum z", "Apply Non-Linear Transfer Function f(z)", "Pass Activated Signal Forward", "Compute Derivative During Backprop"],
            "pros": ["Enables deep networks to learn non-linear boundaries", "Softmax provides normalized class probabilities"],
            "cons": ["Sigmoid/Tanh saturate at extreme values"]
        },
        {
            "id": "sgd_training",
            "name": "4. Network Training: Gradient Descent & Stochastic Gradient Descent (SGD)",
            "theory": "Batch Gradient Descent computes gradients over the entire dataset per step; Stochastic Gradient Descent (SGD) updates weights using a single sample or mini-batch, enabling faster training and escaping shallow local minima.",
            "steps": ["Sample Mini-Batch of Data", "Compute Forward Pass Loss", "Estimate Stochastic Gradient", "Update Weights with Momentum/Adam"],
            "pros": ["Fast updates on massive datasets", "Noise in mini-batches helps escape local minima"],
            "cons": ["Noisy convergence path requires learning rate scheduling"]
        },
        {
            "id": "backpropagation",
            "name": "5. Error Backpropagation",
            "theory": "Applies the calculus Chain Rule backward from the output loss layer through each hidden layer to compute exact partial derivatives dL/dw for every weight in the network.",
            "steps": ["Compute Output Layer Error", "Propagate Gradients Backward via Chain Rule", "Calculate Weight & Bias Gradients", "Update All Network Parameters"],
            "pros": ["Computationally efficient gradient computation", "Core training engine of all deep learning"],
            "cons": ["Requires differentiable activation functions"]
        },
        {
            "id": "shallow_to_deep",
            "name": "6. From Shallow Networks to Deep Networks",
            "theory": "Adding multiple hidden layers allows deep networks to learn compositional features (edges -> textures -> organs/pathologies in medical images) with exponentially fewer neurons than a single wide shallow layer.",
            "steps": ["Extract Low-Level Features in Early Layers", "Combine into Mid-Level Patterns", "Form High-Level Semantic Representations", "Classify Complex Inputs"],
            "pros": ["Superior representation power for images & signals", "Parameter efficiency through hierarchical reuse"],
            "cons": ["Harder to train due to vanishing/exploding gradients"]
        },
        {
            "id": "vanishing_gradient_relu",
            "name": "7. Vanishing Gradient Problem & ReLU",
            "theory": "In deep networks using Sigmoid/Tanh, multiplying small derivatives (< 0.25) across many layers causes gradients to shrink exponentially toward zero (unit saturation). Rectified Linear Unit ReLU(z) = max(0, z) maintains a constant gradient of 1 for positive inputs.",
            "steps": ["Detect Unit Saturation in Deep Layers", "Replace Sigmoid/Tanh with ReLU(z) = max(0, z)", "Preserve Strong Gradient Flow", "Accelerate Deep Convergence"],
            "pros": ["Eliminates vanishing gradients for positive activations", "Extremely fast computation"],
            "cons": ["Dying ReLU problem if neurons stay permanently negative (solved by Leaky ReLU)"]
        },
        {
            "id": "hyperparameter_tuning",
            "name": "8. Hyperparameter Tuning",
            "theory": "Systematically optimizing external configuration settings—learning rate, batch size, hidden layer count, and optimizer—using Grid Search, Random Search, or Bayesian Optimization on a validation set.",
            "steps": ["Define Hyperparameter Search Space", "Train Models Across Candidate Configurations", "Evaluate on Validation Set", "Select Optimal Architecture"],
            "pros": ["Unlocks peak model accuracy and convergence speed", "Prevents underfitting and overfitting"],
            "cons": ["Computationally expensive over large search spaces"]
        },
        {
            "id": "batch_normalization",
            "name": "9. Batch Normalization",
            "theory": "Normalizes layer inputs across each mini-batch to zero mean and unit variance, followed by learnable scale (gamma) and shift (beta) parameters—reducing internal covariate shift.",
            "steps": ["Compute Mini-Batch Mean & Variance", "Normalize Layer Activations", "Apply Learnable Scale & Shift", "Stabilize & Speed Up Training"],
            "pros": ["Allows much higher learning rates", "Acts as a mild regularizer and reduces initialization sensitivity"],
            "cons": ["Adds slight inference overhead; depends on mini-batch size"]
        },
        {
            "id": "regularization_dropout",
            "name": "10. Regularization (L1/L2) & Dropout",
            "theory": "L2 Regularization (Weight Decay) penalizes large weights to keep decision boundaries smooth. Dropout randomly deactivates a fraction p of neurons during each training step so the network cannot rely on single co-adapted features.",
            "steps": ["Add L2 Weight Penalty to Loss", "Randomly Drop Neurons (p = 0.2 to 0.5) During Training", "Force Redundant Feature Representations", "Use Full Scaled Network at Test Time"],
            "pros": ["Dramatically reduces overfitting on limited medical datasets", "Mimics training an exponential ensemble of sub-networks"],
            "cons": ["Increases training epochs required for convergence"]
        }
    ]
}

def get_unit5_model(algo_id: str):
    if algo_id == "perceptron":
        return Perceptron(random_state=42)
    elif algo_id in ["shallow_to_deep", "vanishing_gradient_relu", "batch_normalization"]:
        return MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation='relu', max_iter=500, random_state=42)
    elif algo_id in ["regularization_dropout", "hyperparameter_tuning"]:
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=500, random_state=42)
    return MLPClassifier(hidden_layer_sizes=(32,), activation='relu', max_iter=400, random_state=42)
