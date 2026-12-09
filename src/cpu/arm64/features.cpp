#include <pernix/detail/cpu_features.hpp>

namespace pernix::internal {
CpuFeatures detect_cpu_features() {
    return detect_cpu_features_uncached();
}

CpuFeatures get_cached_cpu_features() {
    static const CpuFeatures features = detect_cpu_features();
    return features;
}
}  // namespace pernix::internal
