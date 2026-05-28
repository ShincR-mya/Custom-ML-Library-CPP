cmake_minimum_required(VERSION 3.10)

project(LinearRegressionLib)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include_directories(include)

add_executable(ml_app main.cpp src/LinearRegression.cpp)