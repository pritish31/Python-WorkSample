# Python-WorkSample

# Neural Network Optimization in PyTorch

This project demonstrates building, training, and optimizing **Neural Networks** and **Convolutional Neural Networks** using PyTorch. It covers the complete process — from dataset preprocessing to model performance tuning — including optimizer selection, activation functions, weight initializers, and advanced training techniques like dropout, early stopping, learning rate scheduling, and K-Fold cross-validation.

## 📂 Project Structure

* **Dataset Preprocessing**

  * Removal of irrelevant categorical values
  * Type conversion for numerical features
  * Feature scaling using `StandardScaler`
  * Visualization using correlation heatmaps, bar charts, scatter plots, and histograms
* **Base Neural Network**

  * 2 hidden layers (64 neurons each)
  * ReLU / Sigmoid activation (customizable)
  * Binary classification using `BCELoss`
* **Model Optimization**

  * Tested optimizers: **SGD**, **Adam**, **Adagrad**
  * Tested activations: **ReLU**, **Tanh**, **ELU**
  * Tested initializers: **Lecun**, **Xavier**, **Kaiming**, **Uniform**
* **Model Enhancements**

  * Dropout regularization
  * Early stopping
  * Learning rate scheduler
  * K-Fold cross-validation

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/your-repo-name.git
cd your-repo-name

# Install dependencies
pip install -r requirements.txt
```

## 📊 Results Summary

| Optimization Type | Variant   | Test Accuracy (%) |
| ----------------- | --------- | ----------------- |
| **Optimizers**    | SGD       | 73.16             |
|                   | Adam      | 71.58             |
|                   | Adagrad   | 72.63             |
| **Activations**   | ReLU      | 73.16             |
|                   | Tanh      | 77.37             |
|                   | ELU       | 75.26             |
| **Initializers**  | Xavier    | 74.21             |
|                   | Kaiming   | 71.05             |
|                   | Uniform   | 77.37             |
| **Enhancements**  | Dropout   | 76.84             |
|                   | EarlyStop | 77.37             |
|                   | LRS       | 76.32             |

## 🛠 Usage

```python
# Train base model
net = NeuralNet()
train(X_train, X_test, y_train, y_test)

# Save model
torch.save(net.state_dict(), "model.pth")

# Load model
model = torch.load("model.pth")
```

## 📈 Visualizations

The notebook includes plots for:

* Correlation matrix
* Feature distributions
* Training vs. test accuracy over epochs
* Training vs. test loss over epochs

## 📦 Requirements

* Python 3.8+
* PyTorch
* Pandas
* NumPy
* Matplotlib
* Seaborn
* scikit-learn
---
