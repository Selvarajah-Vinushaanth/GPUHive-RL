// gpu_optimizer/exec_c_api.h -- the flat C ABI the Python execution plane calls.
//
// The Python side loads libgpuhive_exec.so with ctypes and calls these functions
// directly.  A C ABI rather than a C++ one, and plain arrays rather than
// structs-with-vtables, because ctypes has to describe every signature by hand
// and a stable flat interface is the only kind that survives that without a
// binding generator.
//
// Everything here is *mechanism*.  No function in this header makes a
// scheduling decision: the caller passes a device list, a share vector, a chunk
// count and a communication path, all of which came out of a validated
// decision-parameter object.

#ifndef GPUHIVE_EXEC_C_API_H
#define GPUHIVE_EXEC_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ------------------------------------------------------------------ status
typedef enum {
    GPUHIVE_OK = 0,
    GPUHIVE_ERR_CUDA = 1,
    GPUHIVE_ERR_OOM = 2,
    GPUHIVE_ERR_INVALID = 3,
    GPUHIVE_ERR_UNSUPPORTED = 4,
    GPUHIVE_ERR_NCCL = 5,
    GPUHIVE_ERR_COMPILE = 6,
} gpuhive_status;

/// Human-readable text for the most recent failure on this thread.
const char* gpuhive_last_error(void);

/// ABI version.  Python refuses to load a library whose version it does not know
/// rather than calling into a differently-shaped struct.
int gpuhive_abi_version(void);

// ------------------------------------------------------------------ vocab
// Mirrors gpuhive.core.enums; the integers are the wire format and must not be
// renumbered without bumping the ABI version.
typedef enum { GPUHIVE_FP16 = 0, GPUHIVE_BF16 = 1, GPUHIVE_FP32 = 2,
               GPUHIVE_FP64 = 3, GPUHIVE_INT8 = 4, GPUHIVE_INT32 = 5 } gpuhive_dtype;

typedef enum { GPUHIVE_MERGE_CONCAT = 0, GPUHIVE_MERGE_SUM = 1, GPUHIVE_MERGE_MAX = 2,
               GPUHIVE_MERGE_MIN = 3, GPUHIVE_MERGE_MEAN = 4,
               GPUHIVE_MERGE_CUSTOM = 5 } gpuhive_merge;

typedef enum { GPUHIVE_MODE_SINGLE = 0, GPUHIVE_MODE_DATA_PARALLEL = 1,
               GPUHIVE_MODE_HYBRID_CHUNKED = 2 } gpuhive_mode;

typedef enum { GPUHIVE_COMM_NONE = 0, GPUHIVE_COMM_NVLINK_P2P = 1,
               GPUHIVE_COMM_PCIE_P2P = 2, GPUHIVE_COMM_NCCL = 3,
               GPUHIVE_COMM_HOST_STAGED = 4 } gpuhive_comm;

typedef enum { GPUHIVE_K_MATMUL = 0, GPUHIVE_K_CONV2D = 1, GPUHIVE_K_STENCIL = 2,
               GPUHIVE_K_REDUCE = 3, GPUHIVE_K_BATCHED_INFER = 4,
               GPUHIVE_K_CUSTOM = 5 } gpuhive_kernel_class;

// ------------------------------------------------------------------ device
int gpuhive_device_count(void);
gpuhive_status gpuhive_device_info(int device, char* name, int name_len,
                                   int* sm_count, int* clock_mhz,
                                   int64_t* total_mem, int64_t* free_mem,
                                   int* cc_major, int* cc_minor);

/// Whether `src` can address `dst`'s memory directly.  Reported, not assumed.
int gpuhive_can_access_peer(int src, int dst);

/// Enable peer access between exactly the devices in `devices`.  Idempotent.
gpuhive_status gpuhive_enable_peer_access(const int* devices, int n_devices);

// ------------------------------------------------------- measurement probes
// Used by the characterisation harness and the topology probe.  Timed with CUDA
// events on the relevant device, not with host clocks, so the number is the
// transfer and not the launch queue.

gpuhive_status gpuhive_measure_host_bandwidth(int device, int64_t nbytes,
                                              int repeats, int to_device,
                                              double* out_gbps);

gpuhive_status gpuhive_measure_peer_bandwidth(int src, int dst, int64_t nbytes,
                                              int repeats, double* out_gbps,
                                              double* out_latency_us);

/// Median cost of an empty kernel launch and of one device synchronisation.
gpuhive_status gpuhive_measure_overheads(int device, int repeats,
                                         double* out_launch_ms,
                                         double* out_sync_ms);

// ---------------------------------------------------------------- execution

/// One task's problem extents.  A flat struct so ctypes can describe it once.
typedef struct {
    int kernel_class;          /* gpuhive_kernel_class */
    int dtype;                 /* gpuhive_dtype        */
    int merge;                 /* gpuhive_merge        */
    int64_t dims[8];           /* class-specific, see gpuhive_dim_names()   */
    int64_t halo;
    int64_t iterations;
    int64_t split_extent;      /* units along the divisible axis            */
    int split_axis;            /* index into the class's divisible axes     */
} gpuhive_task;

/// A validated decision.  Never constructed inside the library.
typedef struct {
    int n_devices;
    int devices[8];
    double shares[8];          /* parallel to devices, sums to 1            */
    int chunk_size;
    int block_size;
    int execution_mode;        /* gpuhive_mode  */
    int comm_path;             /* gpuhive_comm  */
} gpuhive_config;

/// What the execution produced.  Times are milliseconds from CUDA events.
typedef struct {
    double total_ms;
    double compute_ms;
    double h2d_ms;
    double d2h_ms;
    double comm_ms;
    double merge_ms;
    double sync_ms;
    double launch_overhead_ms;
    double per_device_ms[8];
    int64_t per_device_bytes[8];
    int64_t bytes_h2d;
    int64_t bytes_d2h;
    int64_t bytes_p2p;
    int oom;
    int failed;
} gpuhive_metrics;

/// Names of the dims[] slots for a kernel class, comma-separated.
const char* gpuhive_dim_names(int kernel_class);

/// Execute one task under one configuration using the built-in kernels.
///
/// `inputs` is an array of `n_inputs` host pointers in the order the class
/// declares; `output` is a host buffer of at least `output_bytes`.  The library
/// owns all device memory for the duration of the call and releases it before
/// returning, so a failure cannot leak an allocation into the caller's context.
gpuhive_status gpuhive_execute(const gpuhive_task* task,
                               const gpuhive_config* config,
                               void* const* inputs, int n_inputs,
                               void* output, int64_t output_bytes,
                               gpuhive_metrics* out_metrics);

/// Execute using a compiled artefact produced by the code-generation plane.
/// `library_path` must already have passed Gate 2a and had its SHA-256 verified
/// by Gate 2b; this function does not re-check it, because verifying twice in
/// two languages means two implementations of the check that can disagree.
gpuhive_status gpuhive_execute_generated(const char* library_path,
                                         const char* entry_symbol,
                                         const gpuhive_task* task,
                                         const gpuhive_config* config,
                                         void* const* inputs, int n_inputs,
                                         void* output, int64_t output_bytes,
                                         gpuhive_metrics* out_metrics);

// ---------------------------------------------------------------- lifecycle
gpuhive_status gpuhive_init(void);
void gpuhive_shutdown(void);

/// Whether the library was built with NCCL support.  Without it the NCCL
/// communication path is masked out rather than silently downgraded.
int gpuhive_has_nccl(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* GPUHIVE_EXEC_C_API_H */
