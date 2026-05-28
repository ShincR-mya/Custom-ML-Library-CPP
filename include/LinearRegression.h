#pragma once
#include <vector>

using Vector = std::vector<double>;
using Matrix = std::vector<std::vector<double>>;

class LinearRegression {
private:
    Vector weights;       
    double bias;          
    double learning_rate; 
    int iterations;       

    double dot_product(const Vector& x, const Vector& w) const;

public:
    LinearRegression(double lr = 0.01, int n_iters = 1000);

    void fit(const Matrix& X, const Vector& y);
    Vector predict(const Matrix& X) const;

    Vector get_weights() const;
    double get_bias() const;
};