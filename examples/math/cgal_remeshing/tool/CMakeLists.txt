cmake_minimum_required(VERSION 3.20)
project(alphaapollo_cgal_feature_remesh LANGUAGES CXX)

find_package(CGAL 6.1.1 EXACT REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)

add_executable(cgal_feature_remesh main.cpp)
target_compile_features(cgal_feature_remesh PRIVATE cxx_std_17)
target_link_libraries(cgal_feature_remesh PRIVATE CGAL::CGAL nlohmann_json::nlohmann_json)
target_compile_options(cgal_feature_remesh PRIVATE -Wall -Wextra -Wpedantic -Werror)
install(TARGETS cgal_feature_remesh RUNTIME DESTINATION bin)
