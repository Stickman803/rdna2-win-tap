#include "../bench/host.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

using hostlink::vec4;
using hostlink::word;

constexpr uint32_t kThreads = 256;
constexpr int kWords = 16 << 20;
constexpr int kCanaryWords = 256 << 20;
constexpr size_t kSlotWords = 1u << 18;
constexpr size_t kBoxBytes = 4u << 20;
constexpr size_t kFlagsAt = (2u << 20) / 4;
constexpr uint32_t kMaxPolls = 300000;

enum Route { kThroughRam, kDirect, kDataDirectFlagThroughRam };

__global__ void fill(uint32_t* p, uint32_t v, int n) {
  for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) p[i] = v + i;
}

__global__ void check(const uint32_t* p, uint32_t v, int n, uint32_t* wrong) {
  uint32_t bad = 0;
  for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += gridDim.x * kThreads) bad += p[i] != v + i;
  if (bad) atomicAdd(wrong, bad);
}

__global__ void swap(word* in, word* out, word* in_flags, word* out_flags, uint32_t rounds, uint32_t* tally) {
  const uint32_t t = threadIdx.x, g = blockIdx.x;
  __shared__ uint32_t stuck;
  if (!t) stuck = 0;
  __syncthreads();
  uint32_t wrong = 0;
  for (uint32_t i = 1; i <= rounds; i++) {
    const size_t at = (i & 1) * kSlotWords + (g * kThreads + t) * 4;
    hostlink::store4(out + at, vec4{i, i, i, i});
    hostlink::raise_flag(out_flags + g * hostlink::kFlagStride, i);
    if (!t && !hostlink::wait_flag(in_flags + g * hostlink::kFlagStride, i, kMaxPolls)) stuck = 1;
    __syncthreads();
    if (stuck) break;
    const vec4 v = hostlink::load4(in + at);
    wrong += (v.x != i) + (v.y != i) + (v.z != i) + (v.w != i);
    __syncthreads();
  }
  if (wrong) atomicAdd(tally, wrong);
  if (!t && stuck) atomicAdd(tally + 1, 1u);
}

static hipStream_t streams[16];
static uint64_t bad = 0;

static uint32_t count_wrong(int card, const uint32_t* p, uint32_t v, int n) {
  uint32_t *wrong, zero = 0;
  ok(hipSetDevice(card), "hipSetDevice");
  ok(hipMalloc(reinterpret_cast<void**>(&wrong), 4), "hipMalloc");
  ok(hipMemcpy(wrong, &zero, 4, hipMemcpyHostToDevice), "hipMemcpy");
  check<<<256, kThreads, 0, streams[card]>>>(p, v, n, wrong);
  finish(streams[card], "check");
  ok(hipMemcpy(&zero, wrong, 4, hipMemcpyDeviceToHost), "hipMemcpy");
  ok(hipFree(wrong), "hipFree");
  bad += zero;
  return zero;
}

static void put(int card, uint32_t* p, uint32_t v, int n) {
  ok(hipSetDevice(card), "hipSetDevice");
  fill<<<256, kThreads, 0, streams[card]>>>(p, v, n);
  finish(streams[card], "fill");
}

static void one_way(int from, int to, uint32_t* const* canary) {
  uint32_t* p;
  ok(hipSetDevice(from), "hipSetDevice");
  ok(hipDeviceEnablePeerAccess(to, 0), "hipDeviceEnablePeerAccess");
  ok(hipSetDevice(to), "hipSetDevice");
  ok(hipMalloc(reinterpret_cast<void**>(&p), size_t(kWords) * 4), "hipMalloc");
  put(to, p, 7, kWords);
  put(from, p, 0x5A000000u, kWords);
  std::printf("card %d writes 64 MB into card %d: the owner's kernel sees %u wrong words", from, to,
              count_wrong(to, p, 0x5A000000u, kWords));
  std::vector<uint32_t> h(kWords);
  ok(hipMemcpy(h.data(), p, size_t(kWords) * 4, hipMemcpyDeviceToHost), "hipMemcpy");
  int wrong = 0;
  for (int i = 0; i < kWords; i++) wrong += h[i] != 0x5A000000u + i;
  bad += wrong;
  ok(hipSetDevice(from), "hipSetDevice");
  double fastest = 1e9;
  for (int r = 0; r < 5; r++) {
    const double begin = seconds();
    fill<<<256, kThreads, 0, streams[from]>>>(p, r, kWords);
    finish(streams[from], "rate");
    fastest = std::min(fastest, seconds() - begin);
  }
  std::printf(", the processor sees %d, best of 5 %.2f GB/s\n", wrong, kWords * 4.0 / fastest * 1e-9);
  for (int c : {from, to})
    std::printf("  1 GB canary on card %d: %u wrong words\n", c, count_wrong(c, canary[c], 0xC0000000u, kCanaryWords));
  ok(hipSetDevice(to), "hipSetDevice");
  ok(hipFree(p), "hipFree");
}

static void both_ways(int a, int b, bool direct) {
  const int card[2] = {a, b};
  uint32_t *vram[2], *ram[2], *tally[2];
  for (int k = 0; k < 2; k++) {
    ok(hipSetDevice(card[k]), "hipSetDevice");
    ok(hipMalloc(reinterpret_cast<void**>(&vram[k]), kBoxBytes), "hipMalloc");
    ok(hipHostMalloc(reinterpret_cast<void**>(&ram[k]), kBoxBytes, hostlink::kHostFlags), "hipHostMalloc");
    ok(hipMalloc(reinterpret_cast<void**>(&tally[k]), 8), "hipMalloc");
  }
  const char* names[] = {"all through RAM", "all direct", "data direct, flag through RAM"};
  for (int groups : {1, 4, 16, 64, 256})
    for (int route = 0; route < (direct ? 3 : 1); route++) {
      const int rounds = groups > 64 ? 100 : 300;
      double fastest = 1e9;
      uint32_t wrong = 0, stuck = 0;
      for (int rep = 0; rep < 5 && !stuck; rep++) {
        for (int k = 0; k < 2; k++) {
          ok(hipSetDevice(card[k]), "hipSetDevice");
          ok(hipMemset(vram[k], 0, kBoxBytes), "hipMemset");
          std::memset(ram[k], 0, kBoxBytes);
          ok(hipMemset(tally[k], 0, 8), "hipMemset");
          ok(hipDeviceSynchronize(), "hipDeviceSynchronize");
        }
        const double begin = seconds();
        for (int k : {1, 0}) {
          uint32_t** data = route == kThroughRam ? ram : vram;
          uint32_t** flags = route == kDirect ? vram : ram;
          ok(hipSetDevice(card[k]), "hipSetDevice");
          swap<<<groups, kThreads, 0, streams[card[k]]>>>(data[k], data[1 - k], flags[k] + kFlagsAt,
                                                         flags[1 - k] + kFlagsAt, rounds, tally[k]);
          (void)hipStreamQuery(streams[card[k]]);
        }
        for (int k = 0; k < 2; k++) finish(streams[card[k]], "swap");
        fastest = std::min(fastest, seconds() - begin);
        for (int k = 0; k < 2; k++) {
          uint32_t got[2];
          ok(hipSetDevice(card[k]), "hipSetDevice");
          ok(hipMemcpy(got, tally[k], 8, hipMemcpyDeviceToHost), "hipMemcpy");
          wrong += got[0];
          stuck += got[1];
        }
      }
      bad += wrong + stuck;
      if (stuck)
        std::printf("%5d KB each way, %-30s timed out: %u groups never saw the other card\n", groups * 4, names[route], stuck);
      else
        std::printf("%5d KB each way, %-30s %8.2f us a swap, %u wrong words\n", groups * 4, names[route],
                    fastest / rounds * 1e6, wrong);
    }
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  list_cards();
  const int n = std::min(cards_here(), 16);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      if (i != j) {
        int can = 0;
        ok(hipDeviceCanAccessPeer(&can, i, j), "hipDeviceCanAccessPeer");
        std::printf("card %d into card %d: hipDeviceCanAccessPeer says %d\n", i, j, can);
      }
  if (argc < 3) leave(0);
  const int a = find_card(argv[1]), b = find_card(argv[2]);
  if (a == b || std::max(a, b) >= n) {
    std::printf("two different cards are needed\n");
    leave(2);
  }
  for (int c : {a, b}) {
    ok(hipSetDevice(c), "hipSetDevice");
    ok(hipStreamCreate(&streams[c]), "hipStreamCreate");
  }
  int there = 0, back = 0;
  ok(hipDeviceCanAccessPeer(&there, a, b), "hipDeviceCanAccessPeer");
  ok(hipDeviceCanAccessPeer(&back, b, a), "hipDeviceCanAccessPeer");
  const bool direct = there && back;
  if (direct) {
    uint32_t* canary[16] = {};
    for (int c : {a, b}) {
      ok(hipSetDevice(c), "hipSetDevice");
      ok(hipMalloc(reinterpret_cast<void**>(&canary[c]), size_t(kCanaryWords) * 4), "hipMalloc");
      put(c, canary[c], 0xC0000000u, kCanaryWords);
    }
    one_way(a, b, canary);
    one_way(b, a, canary);
  } else {
    std::printf("no direct path between card %d and card %d: only the way through RAM is timed\n", a, b);
  }
  both_ways(a, b, direct);
  std::printf(bad ? "FAILED\n" : "every word right\n");
  leave(bad ? 1 : 0);
}
