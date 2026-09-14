#ifndef CORE_LOGGING_HEADER
#define CORE_LOGGING_HEADER

#include "iterate.hpp"
#include "problem_description.hpp"
#include "problem_mats.hpp"
#include <memory>
#include <spdlog/logger.h>

namespace core {
  struct Logger {
  private:
    std::shared_ptr<spdlog::logger> log;
    int iter = 0;

  public:
    Logger();
    void show_banner();
    void show_problem_summary(const ProblemDescription& probdesc);
    void show_table_header();
    void make_table_row(const Iterate& w, const ProblemMats& pmats, double mu,
                        float ms_time);
  };
} // namespace core

#endif /*CORE_LOGGING_HEADER*/
