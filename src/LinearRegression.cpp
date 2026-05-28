#include "LinearRegression.h"

LinearRegression::LinearRegression(double lr, int n_iters) 
    : learning_rate(lr), iterations(n_iters), bias(0.0) {}

double LinearRegression::dot_product(const Vector& x, const Vector& w) const {
    double result = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        result += x[i] * w[i];
    }
    return result;
}

void LinearRegression::fit(const Matrix& X, const Vector& y) {
    size_t num_samples = X.size();
    size_t num_features = X[0].size();

    weights.assign(num_features, 0.0);
    bias = 0.0;

    for (int iter = 0; iter < iterations; ++iter) {
        Vector dw(num_features, 0.0);
        double db = 0.0;

        for (size_t i = 0; i < num_samples; ++i) {
            double y_pred = dot_product(X[i], weights) + bias;
            double error = y_pred - y[i];

            for (size_t j = 0; j < num_features; ++j) {
                dw[j] += error * X[i][j];
            }
            db += error;
        }

        for (size_t j = 0; j < num_features; ++j) {
            weights[j] -= learning_rate * (2.0 * dw[j] / num_samples);
        }
        bias -= learning_rate * (2.0 * db / num_samples);
    }
}

Vector LinearRegression::predict(const Matrix& X) const {
    Vector predictions;
    predictions.reserve(X.size());
    
    for (size_t i = 0; i < X.size(); ++i) {
        predictions.push_back(dot_product(X[i], weights) + bias);
    }
    return predictions;
}

Vector LinearRegression::get_weights() const { return weights; }
double LinearRegression::get_bias() const { return bias; }