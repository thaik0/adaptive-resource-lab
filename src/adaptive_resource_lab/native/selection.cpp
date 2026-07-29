// Exact numerical full scan for Contextual Queue-Aware UCB.
//
// Python owns all policy state. This module receives only one prepared set of
// primitive candidate inputs and returns the winning sequence index.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {

constexpr double kMinimumServiceTime = 1e-9;

std::size_t checked_sequence_length(const py::sequence& sequence, const char* name) {
    const auto length = py::len(sequence);
    if (length == 0) {
        throw py::value_error(std::string(name) + " must be nonempty");
    }
    return static_cast<std::size_t>(length);
}

void validate_contextual_queue_aware_ucb_inputs(
    const py::sequence& means,
    const py::sequence& observation_counts,
    const py::sequence& outstanding_counts,
    std::int64_t total_context_observations,
    double alpha) {
    const std::size_t candidate_count = checked_sequence_length(means, "means");
    if (checked_sequence_length(observation_counts, "observation_counts") != candidate_count ||
        checked_sequence_length(outstanding_counts, "outstanding_counts") != candidate_count) {
        throw py::value_error(
            "means, observation_counts, and outstanding_counts must have equal lengths");
    }
    if (total_context_observations <= 0) {
        throw py::value_error("total_context_observations must be positive");
    }
    if (!std::isfinite(alpha) || alpha < 0.0) {
        throw py::value_error("alpha must be finite and nonnegative");
    }

    // This validation makes direct public calls fail safely. The policy's
    // private prepared-input entry point has already established these
    // normal-path invariants, so it intentionally does not repeat them.
    for (std::size_t index = 0; index < candidate_count; ++index) {
        const double mean = py::cast<double>(means[index]);
        const std::int64_t observation_count = py::cast<std::int64_t>(observation_counts[index]);
        const std::int64_t outstanding_count = py::cast<std::int64_t>(outstanding_counts[index]);
        if (!std::isfinite(mean) || mean < 0.0) {
            throw py::value_error("means must contain finite nonnegative values");
        }
        if (observation_count <= 0) {
            throw py::value_error("observation_counts must contain positive values");
        }
        if (outstanding_count < 0) {
            throw py::value_error("outstanding_counts must contain nonnegative values");
        }
    }
}

std::size_t score_contextual_queue_aware_ucb(
    const py::sequence& means,
    const py::sequence& observation_counts,
    const py::sequence& outstanding_counts,
    std::int64_t total_context_observations,
    double alpha) {
    const std::size_t candidate_count = static_cast<std::size_t>(py::len(means));

    const double log_total_context_observations =
        std::log(static_cast<double>(total_context_observations));
    std::size_t selected_index = 0;
    double best_predicted_latency = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < candidate_count; ++index) {
        const double mean_service_time = py::cast<double>(means[index]);
        const std::int64_t observation_count = py::cast<std::int64_t>(observation_counts[index]);
        const std::int64_t outstanding_count = py::cast<std::int64_t>(outstanding_counts[index]);
        const double bonus = alpha * std::sqrt(
            2.0 * log_total_context_observations / static_cast<double>(observation_count));
        const double optimistic_service_time =
            std::fmax(mean_service_time - bonus, kMinimumServiceTime);
        const double predicted_latency =
            (static_cast<double>(outstanding_count) + 1.0) * optimistic_service_time;
        // Strict comparison intentionally preserves Python's first-index tie break.
        if (predicted_latency < best_predicted_latency) {
            selected_index = index;
            best_predicted_latency = predicted_latency;
        }
    }
    return selected_index;
}

std::size_t select_contextual_queue_aware_ucb(
    const py::sequence& means,
    const py::sequence& observation_counts,
    const py::sequence& outstanding_counts,
    std::int64_t total_context_observations,
    double alpha) {
    validate_contextual_queue_aware_ucb_inputs(
        means,
        observation_counts,
        outstanding_counts,
        total_context_observations,
        alpha);
    return score_contextual_queue_aware_ucb(
        means,
        observation_counts,
        outstanding_counts,
        total_context_observations,
        alpha);
}

std::size_t select_contextual_queue_aware_ucb_prepared(
    const py::list& means,
    const py::list& observation_counts,
    const py::list& outstanding_counts,
    std::int64_t total_context_observations,
    double alpha) {
    // This deliberately accepts only Python lists. pybind11 borrows the list
    // objects; it does not construct std::vector copies. The contextual
    // policy owns and refreshes these lists immediately before each call.
    return score_contextual_queue_aware_ucb(
        means,
        observation_counts,
        outstanding_counts,
        total_context_observations,
        alpha);
}

}  // namespace

PYBIND11_MODULE(_native, module) {
    module.doc() = "Small exact numerical kernels for Adaptive Resource Lab.";
    module.def(
        "select_contextual_queue_aware_ucb",
        &select_contextual_queue_aware_ucb,
        py::arg("means"),
        py::arg("observation_counts"),
        py::arg("outstanding_counts"),
        py::arg("total_context_observations"),
        py::arg("alpha"),
        "Return the lowest-score Contextual Queue-Aware UCB candidate index.");
    module.def(
        "_select_contextual_queue_aware_ucb_prepared",
        &select_contextual_queue_aware_ucb_prepared,
        py::arg("means"),
        py::arg("observation_counts"),
        py::arg("outstanding_counts"),
        py::arg("total_context_observations"),
        py::arg("alpha"),
        "Internal trusted entry point for policy-owned prepared Python lists.");
}
