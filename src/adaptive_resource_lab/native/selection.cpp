// Exact numerical full scan for Contextual Queue-Aware UCB.
//
// Python owns all policy state. This module receives only one prepared set of
// primitive candidate inputs and returns the winning sequence index.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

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

std::size_t select_contextual_queue_aware_ucb(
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

    // This validation makes direct calls fail safely. The policy has already
    // established these normal-path invariants, so it performs no duplicate
    // Python-side validation before entering the extension.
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
}
