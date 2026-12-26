#pragma once

#include "../include/rdna2_hostlink.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

[[noreturn]] inline void leave(int code) {
  std::fflush(stdout);
  std::_Exit(code);
}

inline void ok(hipError_t e, const char* what) {
  if (e == hipSuccess) return;
  std::printf("%s: %s\n", what, hipGetErrorName(e));
  leave(2);
}

inline double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void finish(hipStream_t stream, const char* what) {
  const double begin = seconds();
  hipError_t e;
  while ((e = hipStreamQuery(stream)) == hipErrorNotReady)
    if (seconds() - begin > 8) {
      std::printf("%s did not end in 8 seconds\n", what);
      leave(3);
    }
  ok(e, what);
}

inline int cards_here() {
  int n = 0;
  ok(hipGetDeviceCount(&n), "hipGetDeviceCount");
  return n;
}

inline void describe(const char* name, int id) {
  hipDeviceProp_t p;
  char bus[32] = "";
  ok(hipGetDeviceProperties(&p, id), "hipGetDeviceProperties");
  ok(hipDeviceGetPCIBusId(bus, sizeof bus, id), "hipDeviceGetPCIBusId");
  std::printf("%s: %d, %s, %s, bus %s\n", name, id, p.name, p.gcnArchName, bus);
}

inline void list_cards() {
  int version = 0;
  ok(hipRuntimeGetVersion(&version), "hipRuntimeGetVersion");
  std::printf("HIP runtime %d.%d.%d\n", version / 10000000, version / 100000 % 100, version % 100000);
  for (int i = 0; i < cards_here(); i++) describe("card", i);
}

inline int find_card(const std::string& s) {
  int id = -1;
  if (s.find(':') != std::string::npos)
    ok(hipDeviceGetByPCIBusId(&id, s.c_str()), s.c_str());
  else if (!s.empty())
    id = std::atoi(s.c_str());
  if (id >= 0 && id < cards_here()) return id;
  std::printf("no card \"%s\", see --list\n", s.c_str());
  leave(2);
}
