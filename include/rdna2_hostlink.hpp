#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hostlink {

using word = volatile uint32_t;
typedef uint32_t vec4 __attribute__((ext_vector_type(4)));

constexpr unsigned kHostFlags = hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable;
constexpr uint32_t kTicksPerUs = 100;
constexpr uint32_t kFlagStride = 32;

__device__ inline uint64_t ticks() {
  uint64_t v;
  asm volatile("s_memrealtime %0\n s_waitcnt lgkmcnt(0)" : "=s"(v)::"memory");
  return v;
}

__device__ inline bool before(uint64_t moment) {
  return static_cast<int64_t>(ticks() - moment) < 0;
}

__device__ inline uint32_t load(const word* p) {
  uint32_t v;
  asm volatile("global_load_dword %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  return v;
}

__device__ inline vec4 load4(const word* p) {
  vec4 v;
  asm volatile("global_load_dwordx4 %0, %1, off glc slc dlc\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  return v;
}

__device__ inline void load4x3(const word* p, const word* q, const word* r, vec4& a, vec4& b, vec4& c) {
  asm volatile(
      "global_load_dwordx4 %0, %3, off glc slc dlc\n"
      "global_load_dwordx4 %1, %4, off glc slc dlc\n"
      "global_load_dwordx4 %2, %5, off glc slc dlc\n"
      "s_waitcnt vmcnt(0)"
      : "=&v"(a), "=&v"(b), "=&v"(c)
      : "v"(p), "v"(q), "v"(r)
      : "memory");
}

__device__ inline void store(word* p, uint32_t v) {
  asm volatile("global_store_dword %0, %1, off glc slc dlc" ::"v"(p), "v"(v) : "memory");
}

__device__ inline void store4(word* p, vec4 v) {
  asm volatile("global_store_dwordx4 %0, %1, off glc slc dlc" ::"v"(p), "v"(v) : "memory");
}

__device__ inline void drain() { asm volatile("s_waitcnt_vscnt null, 0" ::: "memory"); }

__device__ inline void tap(word* scratch, uint32_t value) { store(scratch, value); }

struct TapTimer {
  word* scratch;
  uint64_t due;
  bool sent;

  __device__ TapTimer(word* w, uint64_t moment) : scratch(w), due(moment), sent(false) {}

  __device__ void poll(uint32_t value) {
    if (sent || before(due)) return;
    tap(scratch, value);
    sent = true;
  }
};

__device__ inline void send_tagged(word* slot, uint32_t x, uint32_t y, uint32_t z, uint32_t round) {
  store4(slot, vec4{x, y, z, round});
}

__device__ inline bool wait_tagged(const word* slot, uint32_t round, uint32_t max_polls, vec4& v) {
  uint32_t polls = 0;
  while (v.w != round) {
    if (++polls > max_polls) return false;
    v = load4(slot);
  }
  return true;
}

__device__ inline bool recv_tagged(const word* slot, uint32_t round, uint32_t max_polls, vec4& v) {
  v = load4(slot);
  return wait_tagged(slot, round, max_polls, v);
}

__device__ inline void raise_flag(word* flag, uint32_t round) {
  drain();
  __syncthreads();
  if (!threadIdx.x) store(flag, round);
}

__device__ inline bool wait_flag(const word* flag, uint32_t round, uint32_t max_polls) {
  uint32_t polls = 0;
  while (static_cast<int32_t>(load(flag) - round) < 0)
    if (++polls > max_polls) return false;
  return true;
}

}
