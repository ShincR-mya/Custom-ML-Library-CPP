#include <iostream>
#include <iomanip> 
#include "LinearRegression.h"
#include "Metrics.h" 

int main() {
    std::cout << std::fixed << std::setprecision(5);

    Matrix X = { {1.0}, {2.0}, {3.0}, {4.0}, {5.0} };
    Vector y = { 10.0, 13.0, 16.0, 19.0, 22.0 };

    LinearRegression model(0.01, 3000);

    std::cout << "AI Linear Regression Module Launch " << std::endl;
    std::cout << "Training the model..." << std::endl;
    model.fit(X, y);

    Vector weights = model.get_weights();
    double bias = model.get_bias();

    std::cout << "\n[Training Results]:" << std::endl;
    std::cout << "Weight (w1):  " << weights[0] << " (Expected: 3.00000)" << std::endl;
    std::cout << "Bias (b):     " << bias << " (Expected: 7.00000)" << std::endl;

    Vector y_pred = model.predict(X);

    double mse = Metrics::mean_squared_error(y, y_pred);
    double r2 = Metrics::r_squared(y, y_pred);

    std::cout << "\n[Model Evaluation Metrics]:" << std::endl;
    std::cout << "Mean Squared Error (MSE): " << mse << " (Lower is better)" << std::endl;
    std::cout << "R-squared Score (R2):     " << r2 * 100.0 << "% (Model Accuracy)" << std::endl;

    return 0;
}