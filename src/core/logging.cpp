#include <chrono>
#include <core/logging.hpp>
#include <memory>
#include <spdlog/common.h>
#include <spdlog/fmt/bundled/format.h>
#include <spdlog/fmt/chrono.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/stdout_color_sinks.h>

namespace core {
  Logger::Logger() {
    auto stdout_sink = std::make_shared<spdlog::sinks::stdout_color_sink_st>();
    log = std::make_shared<spdlog::logger>("logger", stdout_sink);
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
    log->info("{:=^105}", "");
    log->info("{:^5}{:^11}{:^11}|{:^13}{:^13}{:^13}|{:^12}{:^12}|{:^11}",
              "iter", "mu", "k/t", "p_obj", "d_obj", "gap", "p_viol", "d_viol",
              "time (ms)");
    log->info("{:=^105}", "");
    log->set_pattern("%v");
  }

  void Logger::make_table_row(const Iterate& w, const ProblemMats& pmats,
                              double mu, float ms_time) {
    iter++;
    double p_obj = pmats.c.dot(w.x()) / w.t;
    double d_obj = -(pmats.b.dot(w.y()) + pmats.h.dot(w.z())) / w.t;
    double p_viol = (pmats.b - pmats.A * w.x() / w.t).norm();
    double d_viol = (pmats.c + pmats.A.transpose() * w.y() / w.t +
                     pmats.G.transpose() * w.z() / w.t)
                        .norm();
    log->info("{:^5}{:^11.2e}{:^ 11.2e}|{:^ 13.3e}{:^ 13.3e}{:^ 13.3e}|{:^ "
              "12.2e}{:^ 12.2e}|{:^11.3f}",
              iter, mu, w.k / w.t, p_obj, d_obj, d_obj - p_obj, p_viol, d_viol,
              ms_time);
  }
} // namespace core
