# Custom Machine Learning Library from Scratch (C++)

An object-oriented implementation of classical Machine Learning algorithms written in pure C++17 without any external dependencies. Built to demonstrate high-performance AI concepts, proper memory management, and OOP principles.

## 🚀 Features Implemented
* **Linear Regression:** Trained using Gradient Descent optimization.
* **Evaluation Metrics Module:** Includes Mean Squared Error (MSE) and R-squared ($R^2$) score.
* **OOP Architecture:** Uses encapsulation, abstraction, and strict type-safety with `std::vector`.
* **Build System:** Cross-platform compilation managed via **CMake**.

## 🛠️ Project Structure
* `include/` - Header files (`.h`) containing class definitions and abstract interfaces.
* `src/` - Implementation files (`.cpp`) with mathematical logic and core algorithms.
* `main.cpp` - Entry point demonstrating model training on a synthetic dataset.

## 📊 Sample Output
```text
AI Linear Regression Module Launch
Training the model...

[Training Results]:
Weight (w1):  3.00000 (Expected: 3.00000)
Bias (b):     7.00000 (Expected: 7.00000)

[Model Evaluation Metrics]:
Mean Squared Error (MSE): 0.00000 (Lower is better)
R-squared Score (R2):     100.00000% (Model Accuracy)