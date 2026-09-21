#include "core/logging.hpp"
#include "core/solution.hpp"
#include "core/utilities.hpp"
#include <Eigen/Core>
#include <chrono>
#include <memory>
#include <spdlog/common.h>
#include <spdlog/fmt/bundled/chrono.h>
#include <spdlog/fmt/bundled/color.h>
#include <spdlog/fmt/bundled/format.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/stdout_color_sinks.h>

namespace core {
  Logger::Logger() {
    auto stdout_sink = std::make_shared<spdlog::sinks::stdout_color_sink_st>();
    log = std::make_shared<spdlog::logger>("logger", stdout_sink);
  }

  std::string Logger::make_state_string(const SolverState& state) {
    switch (state) {
    case SolverState::OPTIMAL:
      return fmt::format(fmt::emphasis::bold | fmt::fg(fmt::color::light_green),
                         "{:<20}", "optimal");
    case SolverState::PRIMAL_INFEASIBLE:
      return fmt::format(fmt::emphasis::bold |
                             fmt::fg(fmt::color::cornflower_blue),
                         "{:<20}", "primal infeas");
    case SolverState::DUAL_INFEASIBLE:
      return fmt::format(fmt::emphasis::bold |
                             fmt::fg(fmt::color::cornflower_blue),
                         "{:<20}", "dual infeas");
    case SolverState::ILL_POSED:
      return fmt::format(fmt::emphasis::bold | fmt::fg(fmt::color::red),
                         "{:<20}", "ill posed");
    case SolverState::NOT_CONVERGED:
      return fmt::format(fmt::emphasis::bold | fmt::fg(fmt::color::yellow),
                         "{:<20}", "not converged");
    default:
      return fmt::format(fmt::emphasis::bold | fmt::fg(fmt::color::white),
                         "{:<20}", "<error>");
    }
  }

  void Logger::show_banner() {
    log->set_pattern("%v");
    log->info("{:=^70}", "");
    log->info("{:^70}", "CppOpt v0.1.0 - A QICS-inspired convex optimizer");
    log->info("{:^70}", "by Newtech66 (2026)");
    log->info("");
    auto const time = std::chrono::time_point_cast<std::chrono::seconds>(
        std::chrono::system_clock::now());
    log->info("{0:^70%F %T}", time);
    log->info("{:=^70}", "");
  }

  void Logger::show_problem_summary(const ProblemDescription& probdesc) {
    log->set_pattern("%v");
    log->info("Problem summary:");
    auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
    log->info("{0:>20} = {1:<10}{2:>20} = {3:<10}", "primal vars", n_primal,
              "linear constraints", n_lincon);
    log->info("{0:>20} = {1:<10}{2:>20} = {3:<10}", "conic vars", n_conic,
              "no. cones", probdesc.list_cones().size());
    log->info("");
  }

  void Logger::show_table_header() {
    log->set_pattern("%v");
    log->info("{:=^110}", "");
    log->info("{:^6}{:^13}|{:^13}{:^13}{:^13}|{:^13}{:^13}{:^13}|{:^10}",
              "iter", "mu", "p_obj", "d_obj", "gap", "p_feas", "d_feas",
              "g_feas", "time (s)");
    log->info("{:=^110}", "");
    log->set_pattern("%v");
  }

  void Logger::make_table_row(const Iterate& w, const ProblemMats& pmats,
                              int degree, float s_time) {
    iter++;
    double p_obj = pmats.c.dot(w.x()) / w.t;
    double d_obj = -(pmats.b.dot(w.y()) + pmats.h.dot(w.z())) / w.t;
    temp.conservativeResizeLike(pmats.b);
    temp = -pmats.b;
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.x(), true, 1 / w.t, 1.0, temp);
    double p_feas = temp.lpNorm<Eigen::Infinity>();
    temp.conservativeResizeLike(pmats.c);
    temp = pmats.c;
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.y(), false, 1 / w.t, 1.0, temp);
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, w.z(), true, 1 / w.t, 1.0, temp);
    double d_feas = temp.lpNorm<Eigen::Infinity>();
    double g_feas = std::abs(
        (pmats.c.dot(w.x()) + pmats.b.dot(w.y()) + pmats.h.dot(w.z())) / w.t);
    double mu = (w.s().dot(w.z()) + w.t * w.k) / (degree + 1);
    log->info("{:>6}{:^13.3e}|{:^ 13.3e}{:^ 13.3e}{:^ 13.3e}|{:^ "
              "13.3e}{:^ 13.3e}{:^ 13.3e}|{:^10.2f}",
              iter, mu, p_obj, d_obj, d_obj - p_obj, p_feas, d_feas, g_feas,
              s_time);
  }

  void Logger::show_solution_summary(const Iterate& w, const ProblemMats& pmats,
                                     const SolverState& state, float s_time) {
    double p_obj = pmats.c.dot(w.x()) / w.t;
    double d_obj = -(pmats.b.dot(w.y()) + pmats.h.dot(w.z())) / w.t;
    temp.conservativeResizeLike(pmats.b);
    temp = -pmats.b;
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.x(), true, 1 / w.t, 1.0, temp);
    double p_feas = temp.lpNorm<Eigen::Infinity>();
    temp.conservativeResizeLike(pmats.c);
    temp = pmats.c;
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.y(), false, 1 / w.t, 1.0, temp);
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, w.z(), true, 1 / w.t, 1.0, temp);
    double d_feas = temp.lpNorm<Eigen::Infinity>();
    log->set_pattern("%v");
    log->info("Solution summary:");
    log->info("{0:>20} = {1}{2:>20} = {3:<20}", "sol. status",
              make_state_string(state), "num. iter", iter);
    log->info("{0:>20} = {1:<20.12e}{2:>20} = {3:<20.12e}", "primal obj.",
              p_obj, "primal feas.", p_feas);
    log->info("{0:>20} = {1:<20.12e}{2:>20} = {3:<20.12e}", "dual obj.", d_obj,
              "dual feas.", d_feas);
    log->info("{0:>20} = {1:<20.3}", "solve time (s)", s_time);
  }
} // namespace core
