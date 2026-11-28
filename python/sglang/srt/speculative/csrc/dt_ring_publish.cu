// DT V2 §7.1 GPU ring publish kernel (DT_RING_PUBLISH=1).
//
// One non-resident 1-block kernel fills a full 4096-byte ring record for one
// verify wave and publishes the seq word last with system-scope release
// semantics, so the Draft's GIL-free ring worker (dt_ring_worker.cpp) polling
// with acquire sees a fully consistent record.  The kernel runs on the
// Target's verify stream immediately after the feature pack copy and the
// producer-event record, replacing the Python publication loop on the
// scheduler thread.
//
// The record layout and the block-wide fill live in dt_ring_record.h
// (shared with the cross-host IBGDA push kernel, dt_ring_ibgda.cu).

#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "dt_ring_record.h"

namespace {

using namespace dt_record;

// Non-resident: one block fills one record, publishes seq last, exits.
//
// ring_dev:      device pointer to the ring entries region (host-mapped).
// staging_dev:   device pointer to the staging buffer (host-mapped).
// counts_dev:    device pointer to per-batch-slot committed token counts
//                (int32, indexed by batch slot, host-mapped like staging).
// bonus_dev:     device pointer to per-batch-slot bonus tokens (int64).
// seq_lens_dev:  device pointer to per-batch-slot new seq lens (int64).
// offset_stride: 0 = feature row offsets are prefix sums of the committed
// counts (park-time packed layout); >0 = feature row offsets are
// batch_slot*offset_stride (in-place reservation layout, where the slot
// holds the full packed wave).  Token ids are always written at compacted
// prefix positions in the 512-entry token array; the record's token_offset
// field is the feature row offset, which the Draft maps back to a compacted
// token position by prefix-summing the request table.
__global__ void publish_k(uint8_t* ring_dev, uint64_t capacity, uint64_t seq,
                          uint32_t source_slot_id, uint32_t slot_generation,
                          uint64_t source_byte_offset, uint64_t nbytes,
                          uint32_t row_count, uint32_t row_bytes,
                          uint32_t request_count, uint32_t block_size,
                          uint32_t offset_stride,
                          uint8_t* staging_dev, uint64_t staging_entries_offset,
                          uint64_t staging_active_offset,
                          const int32_t* counts_dev, const int64_t* bonus_dev,
                          const int64_t* seq_lens_dev) {
  uint8_t* slot = ring_dev + (seq % capacity) * (uint64_t)ENTRY_BYTES;
  __shared__ Geometry g;
  fill_record(slot, g, seq, source_slot_id, slot_generation, source_byte_offset,
              nbytes, row_count, row_bytes, request_count, block_size,
              offset_stride, staging_dev, staging_entries_offset,
              staging_active_offset, counts_dev, bonus_dev, seq_lens_dev);
  if (threadIdx.x == 0) publish_seq(slot, seq);
}

}  // namespace

extern "C" {

int rp_init(int device) { return (int)cudaSetDevice(device); }

// Pinned device-mapped staging buffer for the scheduler's scalar stores.
int64_t rp_staging_alloc(int64_t bytes, int* rc) {
  void* p = nullptr;
  cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
  *rc = (int)e;
  if (e == cudaSuccess) memset(p, 0, bytes);
  return (int64_t)p;
}

int64_t rp_dev_ptr(int64_t host, int* rc) {
  void* d = nullptr;
  cudaError_t e = cudaHostGetDevicePointer(&d, (void*)host, 0);
  *rc = (int)e;
  return (int64_t)d;
}

int rp_staging_free(int64_t host) { return (int)cudaFreeHost((void*)host); }

// All integer args are passed as int64 from ctypes and narrowed here.
int rp_publish(int64_t stream, int64_t ring_dev, int64_t capacity, int64_t seq,
               int64_t source_slot_id, int64_t slot_generation,
               int64_t source_byte_offset, int64_t nbytes, int64_t row_count,
               int64_t row_bytes, int64_t request_count, int64_t block_size,
               int64_t offset_stride, int64_t staging_dev,
               int64_t staging_entries_offset, int64_t staging_active_offset,
               int64_t counts_dev, int64_t bonus_dev, int64_t seq_lens_dev) {
  publish_k<<<1, 128, 0, (cudaStream_t)stream>>>(
      (uint8_t*)ring_dev, (uint64_t)capacity, (uint64_t)seq,
      (uint32_t)source_slot_id, (uint32_t)slot_generation,
      (uint64_t)source_byte_offset, (uint64_t)nbytes, (uint32_t)row_count,
      (uint32_t)row_bytes, (uint32_t)request_count, (uint32_t)block_size,
      (uint32_t)offset_stride, (uint8_t*)staging_dev,
      (uint64_t)staging_entries_offset, (uint64_t)staging_active_offset,
      (const int32_t*)counts_dev, (const int64_t*)bonus_dev,
      (const int64_t*)seq_lens_dev);
  return (int)cudaGetLastError();
}

}  // extern "C"
