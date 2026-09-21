#ifndef CORE_LOGGING_HEADER
#define CORE_LOGGING_HEADER

#include "core/solution.hpp"
#include "iterate.hpp"
#include "problem_description.hpp"
#include "problem_mats.hpp"
#include <Eigen/Core>
#include <memory>
#include <spdlog/logger.h>

namespace core {
  struct Logger {
  private:
    Eigen::Vector<double, Eigen::Dynamic> temp;
    std::shared_ptr<spdlog::logger> log;
    int iter = 0;

    std::string make_state_string(const SolverState& state);

  public:
    Logger();
    void show_banner();
    void show_problem_summary(const ProblemDescription& probdesc);
    void show_table_header();
    void make_table_row(const Iterate& w, const ProblemMats& pmats, int degree,
                        float s_time);
    void show_solution_summary(const Iterate& w, const ProblemMats& pmats,
                               const SolverState& state, float s_time);
  };
} // namespace core

#endif /*CORE_LOGGING_HEADER*/
