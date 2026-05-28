#pragma once
#include <vector>
#include <cmath>
#include <numeric>

namespace Metrics {

    inline double mean_squared_error(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
        double error_sum = 0.0;
        size_t n = y_true.size();

        for (size_t i = 0; i < n; ++i) {
            double diff = y_true[i] - y_pred[i];
            error_sum += diff * diff;
        }
        return error_sum / n;
    }

    inline double r_squared(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
        size_t n = y_true.size();

        double sum = std::accumulate(y_true.begin(), y_true.end(), 0.0);
        double y_mean = sum / n;

        double ss_res = 0.0; // Сумма квадратов остатков (ошибок модели)
        double ss_tot = 0.0; // Общая сумма квадратов (отклонение от среднего)

        for (size_t i = 0; i < n; ++i) {
            double res_diff = y_true[i] - y_pred[i];
            ss_res += res_diff * res_diff;

            double tot_diff = y_true[i] - y_mean;
            ss_tot += tot_diff * tot_diff;
        }

        if (ss_tot == 0.0) return 0.0; 

        return 1.0 - (ss_res / ss_tot);
    }
}