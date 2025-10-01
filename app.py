import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

# --- Page Config ---
st.set_page_config(
    page_title="Activation Function Explorer",
    page_icon="⚡",
    layout="wide"
)

# --- Activation Function Implementations ---
def step_function(x):
    return np.where(x >= 0, 1, 0)

def sigmoid_binary(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_bipolar(x):
    return 2 * sigmoid_binary(x) - 1

def tanh_function(x):
    return np.tanh(x)

def relu_function(x):
    return np.maximum(0, x)

ACTIVATION_FUNCTIONS = {
    "Step": step_function,
    "Sigmoid (Binary)": sigmoid_binary,
    "Sigmoid (Bipolar)": sigmoid_bipolar,
    "Tanh": tanh_function,
    "ReLU": relu_function
}

# --- Neural Network Code (Copied from Colab) ---
def sigmoid(x): return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x): return x * (1 - x)
def tanh(x): return np.tanh(x)
def tanh_derivative(x): return 1 - x**2
def relu(x): return np.maximum(0, x)
def relu_derivative(x): return np.where(x > 0, 1, 0)

class NeuralNetwork:
    # ... (Paste the full NeuralNetwork class from the Colab section here) ...
    def __init__(self, input_size, hidden_size, output_size, hidden_activation='sigmoid'):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        
        if hidden_activation == 'Sigmoid':
            self.hidden_activation = sigmoid
            self.hidden_derivative = sigmoid_derivative
        elif hidden_activation == 'Tanh':
            self.hidden_activation = tanh
            self.hidden_derivative = tanh_derivative
        elif hidden_activation == 'ReLU':
            self.hidden_activation = relu
            self.hidden_derivative = relu_derivative
            
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.hidden_activation(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2
        
    def backward(self, X, y, output, learning_rate):
        error_output = y - output
        delta_output = error_output * sigmoid_derivative(output)
        error_hidden = delta_output.dot(self.W2.T)
        delta_hidden = error_hidden * self.hidden_derivative(self.a1)
        self.W2 += self.a1.T.dot(delta_output) * learning_rate
        self.b2 += np.sum(delta_output, axis=0, keepdims=True) * learning_rate
        self.W1 += X.T.dot(delta_hidden) * learning_rate
        self.b1 += np.sum(delta_hidden, axis=0, keepdims=True) * learning_rate

    def train(self, X, y, epochs, learning_rate, progress_bar):
        loss_history = []
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output, learning_rate)
            loss = -np.mean(y * np.log(output + 1e-8) + (1 - y) * np.log(1 - output + 1e-8))
            loss_history.append(loss)
            progress_bar.progress((epoch + 1) / epochs)
        return loss_history

# --- Streamlit App UI ---
st.title("🧠 Neural Network Activation Function Explorer")

tab1, tab2 = st.tabs(["📊 Visualize Activation Functions", "🤖 Train a Neural Network"])

with tab1:
    st.header("Exploring Different Activation Functions")
    
    selected_func = st.selectbox("Choose an activation function to visualize:", list(ACTIVATION_FUNCTIONS.keys()))
    
    # Plotting
    x = np.linspace(-10, 10, 400)
    y = ACTIVATION_FUNCTIONS[selected_func](x)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.set_style("whitegrid")
    ax.plot(x, y, label=selected_func, lw=3)
    ax.set_title(f"{selected_func} Function", fontsize=16)
    ax.set_xlabel("Input (z)")
    ax.set_ylabel("Output (g(z))")
    ax.axhline(0, color='black', lw=0.5)
    ax.axvline(0, color='black', lw=0.5)
    ax.legend()
    st.pyplot(fig)
    
    st.info(f"**Description**: The **{selected_func}** function maps input values to a specific range. Observe its shape, slope, and output range.")

with tab2:
    st.header("Comparing Activation Functions for the XOR Problem")
    st.markdown("Here, we'll train a simple neural network to solve the classic XOR problem. The output layer uses a Sigmoid function, but you can choose the activation function for the **hidden layer**.")

    activation_choice = st.selectbox("Select the hidden layer activation function:", ('Sigmoid', 'Tanh', 'ReLU'))

    col1, col2 = st.columns(2)
    with col1:
        epochs = st.slider("Number of Epochs:", 1000, 20000, 10000, 1000)
    with col2:
        learning_rate = st.slider("Learning Rate:", 0.01, 0.5, 0.1, 0.01)

    if st.button(f"🚀 Train Network with {activation_choice}"):
        # XOR dataset
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])

        nn = NeuralNetwork(input_size=2, hidden_size=8, output_size=1, hidden_activation=activation_choice)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        with st.spinner(f"Training with {activation_choice} for {epochs} epochs..."):
            status_text.text("Training in progress...")
            loss_history = nn.train(X, y, epochs, learning_rate, progress_bar)
            status_text.success("✅ Training Complete!")

        # --- Display Results ---
        st.subheader("Results")
        
        # Plot Loss
        fig_loss, ax_loss = plt.subplots(figsize=(10, 5))
        ax_loss.plot(loss_history, label=f'{activation_choice} Loss')
        ax_loss.set_title("Loss Curve during Training")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Binary Cross-Entropy Loss")
        ax_loss.legend()
        st.pyplot(fig_loss)

        # Show Predictions
        st.subheader("Model Predictions on XOR Inputs")
        predictions_data = []
        for i in range(len(X)):
            pred = nn.forward(X[i:i+1])[0][0]
            predictions_data.append({
                "Input 1": X[i][0],
                "Input 2": X[i][1],
                "Expected Output": y[i][0],
                "Predicted Output": f"{pred:.4f}"
            })
        st.table(predictions_data)