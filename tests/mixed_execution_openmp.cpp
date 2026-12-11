#include <pernix/execution.hpp>
extern "C" int parallel_configuration() {
 auto cb=[](pernix::execution::Range){return PERNIX_STATUS_OK;};
 return pernix::execution::openmp_available() ? pernix::execution::execute_ranges(pernix::execution::OpenMP{.threads=1,.force_parallel=true},1,1,cb) : 100;
}
