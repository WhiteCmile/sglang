// DT cross-host Target -> Draft push over NVSHMEM IBGDA (DT_TARGET_REMOTE_IBGDA=1).
//
// The NVSHMEM team (every Draft and Target export rank with a cross-host
// pair) is fixed at launch and bootstrapped by UID: PE 0 creates the unique
// id (ib_uid), dt_ring_ibgda.py distributes it over dt_host_tcp.
// The symmetric heap is host memory (NVSHMEM_HEAP_KIND=SYSMEM): the Draft's
// ring worker polls a record's seq word with a plain CPU load, exactly like
// a same-host ring.  Issue #376 measured that neither a host cuMemCreate
// buffer on a VIDMEM heap nor a device one on a SYSMEM heap registers as
// symmetric (analysis/issue-376/probe376.cu), so record, signal and rows
// share one placement.  Issue #382 measured the VIDMEM heap with the CPU
// reading it through a GDRCopy mapping (analysis/issue-382/probe382.cu):
// ~1 us per polled load and ~6 us per 4 KB record read cost more than the
// D2D landing copy saves over the H2D one (~3 us), so the heap stays SYSMEM.
//
// push_k (Target verify stream, one block, non-resident): fills the wave's
// v2 record into the Target's local mirror ring exactly like publish_k
// (dt_ring_publish.cu), so the Target's cleanup snapshots it unchanged;
// builds the remote image of that record whose rows are the request rows
// packed into the Draft's landing quota; puts each request's committed rows
// (one warp per request) into the quota, fences, and puts the image with its
// seq word as the signal (putmem_signal: the seq lands after the payload).
// No quiet: the source rows, the image slot and the quota range are reused
// only after the Draft's credit for this seq (ib_credit) came back.
//
// dest_k (Target, cleanup): seqlock-writes one destination-region entry of
// the Draft's ring (seq word 0, fence, fields, fence, seq word).
//
// credit_k (Draft ring worker stream, after the landing copy): one signal
// ADD into this Draft's credit word on the Target of the seqs served since
// the previous credit, so the word is the last served seq once every credit
// landed.  Not SET: successive credit_k launches may take different QPs
// (NVSHMEM_IBGDA_RC_MAP_BY=sm, several HCAs) with no ordering between them,
// and a late SET of an older seq would move the word backwards; ADDs commute,
// and any partial sum still proves only seqs whose copies (stream-ordered
// before the latest credit_k) are done.

#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <stdint.h>
#include <string.h>

#include "dt_ring_record.h"

namespace {

using namespace dt_record;

// Destination-region entry bytes the Target writes (dt_direct_ring.py:
// V2_DEST_META_OFFSET + 8): 56 triples, the seq word, two buffer offsets.
constexpr int DEST_IMAGE_BYTES = MAX_REQ * 16 + 24;
constexpr int DEST_SEQ_OFFSET = MAX_REQ * 16;

struct DestImage {
  uint8_t bytes[DEST_IMAGE_BYTES];
};

__global__ void push_k(uint8_t* mirror, uint64_t capacity, uint64_t seq,
                       uint32_t source_slot_id, uint32_t slot_generation,
                       uint64_t source_byte_offset, uint64_t nbytes,
                       uint32_t row_count, uint32_t row_bytes,
                       uint32_t request_count, uint32_t block_size,
                       uint32_t offset_stride, const uint8_t* staging_dev,
                       uint64_t staging_entries_offset,
                       uint64_t staging_active_offset, const int32_t* counts_dev,
                       const int64_t* bonus_dev, const int64_t* seq_lens_dev,
                       const uint8_t* source_base, uint8_t* image,
                       uint8_t* remote_entries, uint8_t* remote_quota,
                       uint64_t quota_offset, int pe) {
  const uint64_t index = seq % capacity;
  uint8_t* slot = mirror + index * (uint64_t)ENTRY_BYTES;
  uint8_t* img = image + index * (uint64_t)ENTRY_BYTES;
  __shared__ Geometry g;
  fill_record(slot, g, seq, source_slot_id, slot_generation, source_byte_offset,
              nbytes, row_count, row_bytes, request_count, block_size,
              offset_stride, staging_dev, staging_entries_offset,
              staging_active_offset, counts_dev, bonus_dev, seq_lens_dev);
  // The remote image: the mirror record (with the CPU pre-written fields)
  // re-based onto the packed quota range.
  const uint4* from = (const uint4*)slot;
  uint4* to = (uint4*)img;
  for (int i = threadIdx.x; i < ENTRY_BYTES / 16; i += blockDim.x) to[i] = from[i];
  __syncthreads();
  const uint32_t total = g.tokpos[request_count];
  ReqEntry* reqs = (ReqEntry*)(img + HEADER_BYTES);
  for (uint32_t i = threadIdx.x; i < request_count; i += blockDim.x)
    reqs[i].token_offset = g.tokpos[i];
  if (threadIdx.x == 0) {
    Header* h = (Header*)img;
    h->seq = 0;  // the signal writes it, after the payload
    h->source_byte_offset = quota_offset;
    h->nbytes = (uint64_t)total * row_bytes;
    h->row_count = total;
    h->hidden_produced_ns = gtime();
    *(uint64_t*)(img + TAIL_OFFSET) = seq ^ MARKER_B_XOR;
  }
  __syncthreads();
  const int warp = threadIdx.x / 32, nwarps = blockDim.x / 32;
  for (uint32_t q = warp; q < request_count; q += nwarps) {
    const uint64_t rows = g.tokpos[q + 1] - g.tokpos[q];
    nvshmemx_putmem_nbi_warp(
        remote_quota + quota_offset + (uint64_t)g.tokpos[q] * row_bytes,
        source_base + source_byte_offset + (uint64_t)g.offsets[q] * row_bytes,
        rows * row_bytes, pe);
  }
  __syncthreads();
  if (threadIdx.x == 0) nvshmem_fence();
  __syncthreads();
  uint8_t* remote = remote_entries + index * (uint64_t)ENTRY_BYTES;
  nvshmemx_putmem_signal_nbi_block(remote + 8, img + 8, ENTRY_BYTES - 8,
                                   (uint64_t*)remote, seq, NVSHMEM_SIGNAL_SET, pe);
  if (threadIdx.x == 0) publish_seq(slot, seq);
}

__global__ void dest_k(DestImage image, uint8_t* scratch, uint8_t* remote,
                       uint64_t seq, int pe) {
  // The seq word is published last by the signal, never inside the put.
  for (int i = threadIdx.x; i < DEST_IMAGE_BYTES; i += blockDim.x)
    scratch[i] = i >= DEST_SEQ_OFFSET && i < DEST_SEQ_OFFSET + 8 ? 0 : image.bytes[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t* word = (uint64_t*)(remote + DEST_SEQ_OFFSET);
    nvshmem_uint64_p(word, 0, pe);
    nvshmem_fence();
    // Blocking put: the scratch is reusable by the next dest_k on the stream.
    nvshmem_putmem(remote, scratch, DEST_IMAGE_BYTES, pe);
    nvshmem_fence();
    nvshmemx_signal_op(word, seq, NVSHMEM_SIGNAL_SET, pe);
  }
}

__global__ void credit_k(uint64_t* word, uint64_t served, int pe) {
  nvshmemx_signal_op(word, served, NVSHMEM_SIGNAL_ADD, pe);
}

}  // namespace

extern "C" {

int ib_uid_bytes() { return (int)sizeof(nvshmemx_uniqueid_t); }

// PE 0 only, before ib_init: the team's unique id (starts the bootstrap root).
int ib_uid(void* out) {
  nvshmemx_uniqueid_t uid = NVSHMEMX_UNIQUEID_INITIALIZER;
  if (nvshmemx_get_uniqueid(&uid) != 0) return -1;
  memcpy(out, &uid, sizeof(uid));
  return 0;
}

// Collective over the whole team: every member calls it once at startup
// with PE 0's unique id.
int ib_init(int device, int rank, int nranks, const void* uid_bytes) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) return (int)e;
  nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
  nvshmemx_uniqueid_t uid;
  memcpy(&uid, uid_bytes, sizeof(uid));
  if (nvshmemx_set_attr_uniqueid_args(rank, nranks, &uid, &attr) != 0) return -2;
  if (nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr) != 0) return -3;
  if (nvshmem_my_pe() != rank || nvshmem_n_pes() != nranks) return -4;
  return 0;
}

// Collective: identical size on every member.  SYSMEM heap: the returned
// address is host memory the CPU reads and writes directly.
int64_t ib_malloc(int64_t bytes) { return (int64_t)nvshmem_malloc((size_t)bytes); }

void ib_barrier() { nvshmem_barrier_all(); }

// Local registration of a put source (Target source pool, mirror, images).
int ib_register(int64_t address, int64_t bytes) {
  return nvshmemx_buffer_register((void*)address, (size_t)bytes);
}

// All integer args are passed as int64 from ctypes and narrowed here.
int ib_push(int64_t stream, int64_t mirror, int64_t capacity, int64_t seq,
            int64_t source_slot_id, int64_t slot_generation,
            int64_t source_byte_offset, int64_t nbytes, int64_t row_count,
            int64_t row_bytes, int64_t request_count, int64_t block_size,
            int64_t offset_stride, int64_t staging_dev,
            int64_t staging_entries_offset, int64_t staging_active_offset,
            int64_t counts_dev, int64_t bonus_dev, int64_t seq_lens_dev,
            int64_t source_base, int64_t image, int64_t remote_entries,
            int64_t remote_quota, int64_t quota_offset, int64_t pe) {
  push_k<<<1, 128, 0, (cudaStream_t)stream>>>(
      (uint8_t*)mirror, (uint64_t)capacity, (uint64_t)seq,
      (uint32_t)source_slot_id, (uint32_t)slot_generation,
      (uint64_t)source_byte_offset, (uint64_t)nbytes, (uint32_t)row_count,
      (uint32_t)row_bytes, (uint32_t)request_count, (uint32_t)block_size,
      (uint32_t)offset_stride, (const uint8_t*)staging_dev,
      (uint64_t)staging_entries_offset, (uint64_t)staging_active_offset,
      (const int32_t*)counts_dev, (const int64_t*)bonus_dev,
      (const int64_t*)seq_lens_dev, (const uint8_t*)source_base, (uint8_t*)image,
      (uint8_t*)remote_entries, (uint8_t*)remote_quota, (uint64_t)quota_offset,
      (int)pe);
  return (int)cudaGetLastError();
}

// cudaMalloc + register: a put source that lives until process exit.
int64_t ib_device_alloc(int64_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, (size_t)bytes) != cudaSuccess) return 0;
  if (nvshmemx_buffer_register(p, (size_t)bytes) != 0) return 0;
  return (int64_t)p;
}

// `scratch` (ib_device_alloc, DEST_IMAGE_BYTES) belongs to one writer and
// its stream: concurrent dest_k on other streams must not share it.
int ib_dest_put(int64_t stream, int64_t image_host, int64_t scratch, int64_t remote,
                int64_t seq, int64_t pe) {
  DestImage image;
  memcpy(image.bytes, (const void*)image_host, DEST_IMAGE_BYTES);
  dest_k<<<1, 128, 0, (cudaStream_t)stream>>>(image, (uint8_t*)scratch, (uint8_t*)remote,
                                              (uint64_t)seq, (int)pe);
  return (int)cudaGetLastError();
}

// Called by the Draft ring worker thread (dt_ring_worker.cpp) on a ring's
// stream, behind the landing copy of the last of the `served` new seqs.
int ib_credit(void* stream, uint64_t word, uint64_t served, int pe) {
  credit_k<<<1, 1, 0, (cudaStream_t)stream>>>((uint64_t*)word, served, pe);
  return (int)cudaGetLastError();
}

int ib_dest_image_bytes() { return DEST_IMAGE_BYTES; }

}  // extern "C"
