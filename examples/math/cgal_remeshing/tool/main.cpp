// SPDX-License-Identifier: GPL-3.0-or-later
// This executable links CGAL Polygon Mesh Processing and Surface Mesh
// Simplification, which CGAL distributes under GPL-3.0-or-later.

#include <CGAL/AABB_face_graph_triangle_primitive.h>
#include <CGAL/AABB_halfedge_graph_segment_primitive.h>
#include <CGAL/AABB_traits_3.h>
#include <CGAL/AABB_tree.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/IO/polygon_mesh_io.h>
#include <CGAL/Polygon_mesh_processing/connected_components.h>
#include <CGAL/Polygon_mesh_processing/curvature.h>
#include <CGAL/Polygon_mesh_processing/detect_features.h>
#include <CGAL/Polygon_mesh_processing/remesh.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Bounded_normal_change_placement.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Constrained_placement.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/LindstromTurk_placement.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Face_count_stop_predicate.h>
#include <CGAL/Surface_mesh_simplification/edge_collapse.h>
#include <CGAL/boost/graph/helpers.h>
#include <CGAL/version.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace PMP = CGAL::Polygon_mesh_processing;
namespace SMS = CGAL::Surface_mesh_simplification;
using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = Kernel::Point_3;
using Mesh = CGAL::Surface_mesh<Point>;
using Face = boost::graph_traits<Mesh>::face_descriptor;
using Edge = boost::graph_traits<Mesh>::edge_descriptor;
using Halfedge = boost::graph_traits<Mesh>::halfedge_descriptor;
using Primitive = CGAL::AABB_face_graph_triangle_primitive<Mesh>;
using Traits = CGAL::AABB_traits_3<Kernel, Primitive>;
using Tree = CGAL::AABB_tree<Traits>;
using FeaturePrimitive = CGAL::AABB_halfedge_graph_segment_primitive<Mesh>;
using FeatureTraits = CGAL::AABB_traits_3<Kernel, FeaturePrimitive>;
using FeatureTree = CGAL::AABB_tree<FeatureTraits>;
using Json = nlohmann::json;

namespace {

Mesh read_mesh(const std::string& path) {
  Mesh mesh;
  if (!PMP::IO::read_polygon_mesh(path, mesh) || mesh.is_empty() || !CGAL::is_triangle_mesh(mesh)) {
    throw std::runtime_error("input is not a non-empty triangular polygon mesh: " + path);
  }
  return mesh;
}

void write_mesh(const std::string& path, const Mesh& mesh) {
  if (!CGAL::IO::write_polygon_mesh(path, mesh, CGAL::parameters::stream_precision(17))) {
    throw std::runtime_error("failed to write polygon mesh: " + path);
  }
}

auto feature_map(Mesh& mesh) {
  auto result = mesh.add_property_map<Edge, bool>("e:is_feature", false);
  auto map = result.first;
  for (Edge edge : edges(mesh)) {
    put(map, edge, false);
  }
  PMP::detect_sharp_edges(mesh, 48.0, map);
  return map;
}

void simplify_to_budget(Mesh& mesh, std::size_t face_budget, bool bounded_normals) {
  if (mesh.number_of_faces() <= face_budget) {
    if (mesh.number_of_faces() == face_budget) return;
    throw std::runtime_error("mesh has fewer faces than the requested exact budget");
  }
  auto constrained = feature_map(mesh);
  using BasePlacement = SMS::LindstromTurk_placement<Mesh>;
  using ConstrainedPlacement = SMS::Constrained_placement<BasePlacement, decltype(constrained)>;
  BasePlacement base;
  ConstrainedPlacement placement(constrained, base);
  // Face_count_stop_predicate stops when the count is strictly below its value.
  SMS::Face_count_stop_predicate<Mesh> stop(face_budget + 1);
  if (bounded_normals) {
    SMS::Bounded_normal_change_placement<ConstrainedPlacement> bounded(placement);
    SMS::edge_collapse(mesh, stop,
                       CGAL::parameters::edge_is_constrained_map(constrained)
                           .get_placement(bounded));
  } else {
    SMS::edge_collapse(mesh, stop,
                       CGAL::parameters::edge_is_constrained_map(constrained)
                           .get_placement(placement));
  }
  mesh.collect_garbage();
  if (mesh.number_of_faces() != face_budget) {
    throw std::runtime_error("edge collapse could not reach the exact face budget");
  }
}

double edge_length(const Mesh& mesh, Edge edge) {
  const Halfedge half = halfedge(edge, mesh);
  return std::sqrt(CGAL::squared_distance(mesh.point(source(half, mesh)),
                                          mesh.point(target(half, mesh))));
}

double average_edge_length(const Mesh& mesh) {
  if (mesh.number_of_edges() == 0) {
    throw std::runtime_error("mesh has no edges");
  }
  double total = 0.0;
  for (Edge edge : edges(mesh)) {
    total += edge_length(mesh, edge);
  }
  return total / static_cast<double>(mesh.number_of_edges());
}

double coordinate(const Point& point, int axis) {
  if (axis == 0) return point.x();
  if (axis == 1) return point.y();
  return point.z();
}

struct Bounds {
  double low[3];
  double high[3];
};

Bounds bounds(const Mesh& mesh) {
  Bounds value{{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()},
               {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity()}};
  for (auto vertex : vertices(mesh)) {
    const Point& point = mesh.point(vertex);
    for (int axis = 0; axis < 3; ++axis) {
      value.low[axis] = std::min(value.low[axis], coordinate(point, axis));
      value.high[axis] = std::max(value.high[axis], coordinate(point, axis));
    }
  }
  return value;
}

double triangle_min_angle(const Mesh& mesh, Face face) {
  std::vector<Point> points;
  for (auto vertex : vertices_around_face(halfedge(face, mesh), mesh)) {
    points.push_back(mesh.point(vertex));
  }
  if (points.size() != 3) return 0.0;
  double result = 180.0;
  for (int index = 0; index < 3; ++index) {
    const auto left = points[(index + 1) % 3] - points[index];
    const auto right = points[(index + 2) % 3] - points[index];
    const double denominator = std::sqrt(left.squared_length() * right.squared_length());
    if (denominator == 0.0) return 0.0;
    const double cosine = std::clamp((left * right) / denominator, -1.0, 1.0);
    result = std::min(result, std::acos(cosine) * 180.0 / CGAL_PI);
  }
  return result;
}

Point centroid(const Mesh& mesh, Face face) {
  Kernel::FT x = 0.0;
  Kernel::FT y = 0.0;
  Kernel::FT z = 0.0;
  int count = 0;
  for (auto vertex : vertices_around_face(halfedge(face, mesh), mesh)) {
    const Point& point = mesh.point(vertex);
    x += point.x();
    y += point.y();
    z += point.z();
    ++count;
  }
  return Point(x / count, y / count, z / count);
}

std::vector<Face> focus_faces(const Mesh& mesh, const std::string& focus) {
  const Bounds box = bounds(mesh);
  std::vector<Face> selected;
  for (Face face : faces(mesh)) {
    const Point center = centroid(mesh, face);
    bool include = false;
    if (focus == "quality") {
      include = triangle_min_angle(mesh, face) < 18.0;
    } else if (focus == "head") {
      include = center.z() > box.low[2] + 0.68 * (box.high[2] - box.low[2]);
    } else if (focus == "front") {
      include = center.y() < box.low[1] + 0.35 * (box.high[1] - box.low[1]);
    } else if (focus == "silhouette") {
      const double x_span = box.high[0] - box.low[0];
      include = center.x() < box.low[0] + 0.18 * x_span ||
                center.x() > box.high[0] - 0.18 * x_span;
    } else if (focus == "max_error") {
      include = center.z() > box.low[2] + 0.45 * (box.high[2] - box.low[2]);
    } else {
      throw std::runtime_error("unsupported focus kind: " + focus);
    }
    if (include) selected.push_back(face);
  }
  if (selected.empty()) {
    throw std::runtime_error("focus selection produced no faces: " + focus);
  }
  return selected;
}

void project_focus_to_reference(Mesh& mesh, const Mesh& reference,
                                const std::string& focus, std::size_t batch_faces) {
  auto selected = focus_faces(mesh, focus);
  if (selected.size() > batch_faces) selected.resize(batch_faces);
  auto constrained = feature_map(mesh);
  std::unordered_set<std::size_t> fixed_vertices;
  for (Edge edge : edges(mesh)) {
    if (!get(constrained, edge)) continue;
    const Halfedge half = halfedge(edge, mesh);
    fixed_vertices.insert(source(half, mesh).idx());
    fixed_vertices.insert(target(half, mesh).idx());
  }
  const auto reference_faces = faces(reference);
  Tree reference_tree(reference_faces.begin(), reference_faces.end(), reference);
  reference_tree.accelerate_distance_queries();
  std::unordered_set<std::size_t> projected;
  for (Face face : selected) {
    for (auto vertex : vertices_around_face(halfedge(face, mesh), mesh)) {
      if (fixed_vertices.count(vertex.idx()) != 0 || !projected.insert(vertex.idx()).second) {
        continue;
      }
      mesh.point(vertex) = reference_tree.closest_point(mesh.point(vertex));
    }
  }
}

void rebalance(Mesh& mesh, const Mesh& reference, std::size_t face_budget,
               const std::string& focus, std::size_t batch_faces,
               double target_edge_scale, bool bounded_normals) {
  simplify_to_budget(mesh, face_budget, bounded_normals);
  const double target = average_edge_length(mesh) * target_edge_scale;
  auto constrained = feature_map(mesh);
  std::vector<Edge> constrained_edges;
  for (Edge edge : edges(mesh)) {
    if (get(constrained, edge)) constrained_edges.push_back(edge);
  }
  PMP::split_long_edges(
      constrained_edges, target, mesh,
      CGAL::parameters::edge_is_constrained_map(constrained));
  auto selected = focus_faces(mesh, focus);
  if (selected.size() > batch_faces) selected.resize(batch_faces);
  constrained = feature_map(mesh);
  PMP::isotropic_remeshing(
      selected, target, mesh,
      CGAL::parameters::number_of_iterations(1)
          .protect_constraints(true)
          .edge_is_constrained_map(constrained));
  mesh.collect_garbage();
  simplify_to_budget(mesh, face_budget, bounded_normals);
  project_focus_to_reference(mesh, reference, focus, batch_faces);
}

double approximate_symmetric_error(const Mesh& reference, const Mesh& candidate) {
  const auto reference_faces = faces(reference);
  const auto candidate_faces = faces(candidate);
  Tree reference_tree(reference_faces.begin(), reference_faces.end(), reference);
  Tree candidate_tree(candidate_faces.begin(), candidate_faces.end(), candidate);
  reference_tree.accelerate_distance_queries();
  candidate_tree.accelerate_distance_queries();
  double squared_max = 0.0;
  for (auto vertex : vertices(candidate)) {
    squared_max = std::max(squared_max,
                           CGAL::to_double(reference_tree.squared_distance(candidate.point(vertex))));
  }
  std::size_t index = 0;
  const std::size_t stride = std::max<std::size_t>(1, reference.number_of_vertices() / 100000);
  for (auto vertex : vertices(reference)) {
    if (index++ % stride != 0) continue;
    squared_max = std::max(squared_max,
                           CGAL::to_double(candidate_tree.squared_distance(reference.point(vertex))));
  }
  return std::sqrt(squared_max);
}

std::vector<Edge> detected_feature_edges(Mesh& mesh) {
  auto detected = feature_map(mesh);
  std::vector<Edge> result;
  for (Edge edge : edges(mesh)) {
    if (get(detected, edge)) result.push_back(edge);
  }
  return result;
}

void accumulate_feature_drift(const Mesh& source_mesh,
                              const std::vector<Edge>& source_features,
                              const FeatureTree& target_tree,
                              double& squared_max) {
  for (Edge edge : source_features) {
    const Halfedge half = halfedge(edge, source_mesh);
    const Point& start = source_mesh.point(source(half, source_mesh));
    const Point& end = source_mesh.point(target(half, source_mesh));
    const Point midpoint((start.x() + end.x()) / 2.0,
                         (start.y() + end.y()) / 2.0,
                         (start.z() + end.z()) / 2.0);
    for (const Point& sample : {start, midpoint, end}) {
      squared_max = std::max(
          squared_max, CGAL::to_double(target_tree.squared_distance(sample)));
    }
  }
}

Json feature_diagnostics(Mesh& reference, Mesh& candidate) {
  const std::vector<Edge> reference_features = detected_feature_edges(reference);
  const std::vector<Edge> candidate_features = detected_feature_edges(candidate);
  if (reference_features.empty() || candidate_features.empty()) {
    throw std::runtime_error("sharp-feature detection produced an empty edge set");
  }
  FeatureTree reference_tree(reference_features.begin(), reference_features.end(), reference);
  FeatureTree candidate_tree(candidate_features.begin(), candidate_features.end(), candidate);
  reference_tree.accelerate_distance_queries();
  candidate_tree.accelerate_distance_queries();
  double squared_max = 0.0;
  accumulate_feature_drift(candidate, candidate_features, reference_tree, squared_max);
  accumulate_feature_drift(reference, reference_features, candidate_tree, squared_max);
  return Json{{"reference_sharp_edges", reference_features.size()},
              {"candidate_sharp_edges", candidate_features.size()},
              {"approx_symmetric_drift", std::sqrt(squared_max)}};
}

Json curvature_diagnostics(const Mesh& mesh) {
  std::vector<double> absolute_values;
  absolute_values.reserve(mesh.number_of_vertices());
  std::size_t non_finite = 0;
  for (auto vertex : vertices(mesh)) {
    const double value = std::abs(
        CGAL::to_double(PMP::discrete_mean_curvature(vertex, mesh)));
    if (std::isfinite(value)) {
      absolute_values.push_back(value);
    } else {
      ++non_finite;
    }
  }
  if (absolute_values.empty()) {
    throw std::runtime_error("curvature audit produced no finite values");
  }
  std::sort(absolute_values.begin(), absolute_values.end());
  const double total = std::accumulate(absolute_values.begin(), absolute_values.end(), 0.0);
  const std::size_t p95_index =
      std::min(absolute_values.size() - 1,
               static_cast<std::size_t>(std::ceil(0.95 * absolute_values.size())) - 1);
  return Json{{"mean_abs", total / static_cast<double>(absolute_values.size())},
              {"p95_abs", absolute_values[p95_index]},
              {"max_abs", absolute_values.back()},
              {"non_finite_vertices", non_finite}};
}

std::size_t boundary_cycles(const Mesh& mesh) {
  std::unordered_set<std::size_t> visited;
  std::size_t cycles = 0;
  for (Halfedge half : halfedges(mesh)) {
    if (!is_border(half, mesh) || visited.count(half.idx()) != 0) continue;
    ++cycles;
    Halfedge current = half;
    do {
      visited.insert(current.idx());
      current = next(current, mesh);
    } while (current != half);
  }
  return cycles;
}

Json audit(Mesh& reference, Mesh& mesh) {
  double minimum_angle = 180.0;
  std::size_t bad_triangles = 0;
  std::size_t degenerate = 0;
  for (Face face : faces(mesh)) {
    const double angle = triangle_min_angle(mesh, face);
    minimum_angle = std::min(minimum_angle, angle);
    if (angle < 15.0) ++bad_triangles;
    if (angle <= 1e-9) ++degenerate;
  }
  auto component_map = mesh.add_property_map<Face, std::size_t>("f:component", 0).first;
  const std::size_t components = PMP::connected_components(mesh, component_map);
  const long long euler = static_cast<long long>(mesh.number_of_vertices()) -
                          static_cast<long long>(mesh.number_of_edges()) +
                          static_cast<long long>(mesh.number_of_faces());
  const bool self_intersects = PMP::does_self_intersect(mesh);
  return Json{{"vertices", mesh.number_of_vertices()},
              {"edges", mesh.number_of_edges()},
              {"faces", mesh.number_of_faces()},
              {"connected_components", components},
              {"boundary_cycles", boundary_cycles(mesh)},
              {"euler_characteristic", euler},
              {"minimum_angle_deg", minimum_angle},
              {"bad_triangles", bad_triangles},
              {"degenerate_triangles", degenerate},
              {"self_intersects", self_intersects},
              {"approx_symmetric_error", approximate_symmetric_error(reference, mesh)},
              {"features", feature_diagnostics(reference, mesh)},
              {"curvature", curvature_diagnostics(mesh)}};
}

Json feedback(const Json& metrics) {
  return Json{{"hotspots",
               Json::array({Json{{"kind", "quality"}, {"priority", metrics["bad_triangles"]}},
                            Json{{"kind", "head"}, {"priority", 0.9}},
                            Json{{"kind", "front"}, {"priority", 0.8}},
                            Json{{"kind", "silhouette"}, {"priority", 0.7}},
                            Json{{"kind", "max_error"},
                                 {"priority", metrics["approx_symmetric_error"]}}})},
              {"donors", Json::array({Json{{"kind", "flat"}, {"priority", 1.0}}})}};
}

Json execute(const Json& request) {
  const std::string action = request.at("action").get<std::string>();
  const std::string reference_path = request.at("reference_path").get<std::string>();
  Mesh reference = read_mesh(reference_path);
  Mesh mesh;
  if (action == "initialize") {
    mesh = reference;
    simplify_to_budget(mesh, request.at("face_budget").get<std::size_t>(), true);
  } else {
    mesh = read_mesh(request.at("input_path").get<std::string>());
    if (action == "rebalance") {
      const bool bounded = request.at("placement_policy").get<std::string>() ==
                           "bounded_normal_change";
      rebalance(mesh, reference, request.at("face_budget").get<std::size_t>(),
                request.at("focus").get<std::string>(),
                request.at("batch_faces").get<std::size_t>(),
                request.at("target_edge_scale").get<double>(), bounded);
    } else if (action != "analyze" && action != "verify") {
      throw std::runtime_error("unsupported action: " + action);
    }
  }
  Json metrics = audit(reference, mesh);
  if (action == "initialize" || action == "rebalance") {
    write_mesh(request.at("output_path").get<std::string>(), mesh);
  }
  Json result{{"status", action == "verify" ? "VERIFIED" : "COMPLETED"},
              {"engine_version", std::string("CGAL ") + CGAL_VERSION_STR},
              {"metrics", metrics}};
  Json signals = feedback(metrics);
  result["hotspots"] = signals["hotspots"];
  result["donors"] = signals["donors"];
  return result;
}

}  // namespace

int main() {
  try {
    Json request;
    std::cin >> request;
    std::cout << execute(request).dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "cgal_feature_remesh: " << error.what() << '\n';
    return 2;
  }
}
