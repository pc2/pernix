#include <pernix/execution.hpp>
extern "C" int sequential_configuration() {
 auto cb=[](pernix::execution::Range){return PERNIX_STATUS_OK;};
 return pernix::execution::openmp_available() ? 100 : pernix::execution::execute_ranges(pernix::execution::OpenMP{},1,1,cb);
}
