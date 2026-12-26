#include "host.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

using hostlink::before;
using hostlink::ticks;
using hostlink::vec4;
using hostlink::word;

constexpr uint32_t kThreads = 256;
constexpr uint32_t kSlotWords = 1u << 18;
constexpr size_t kBoxBytes = 8u << 20;
constexpr size_t kFlagsAt = (4u << 20) / 4;
constexpr size_t kScratchAt = (7u << 20) / 4;
constexpr size_t kBulkBytes = 1ull << 30;
constexpr uint32_t kWarmRounds = 20;
constexpr uint32_t kMaxPolls = 300000;
constexpr int kTallyAt = 8;

enum Order { kNoSwap, kInTurn, kBothAtOnce };
enum Wake { kNone, kTap, kSteady };
enum Load { kMemory, kSums, kIdle };

struct Plan {
  int work, lead, load, wake, worker_taps;
  int order, tagged, senders, vecs;
  uint32_t rounds;
  int spoil;
};

struct Ends {
  const vec4* bulk;
  uint32_t bulk_mask;
  word *in, *out, *in_flags, *out_flags, *scratch;
  uint32_t *meeting, *tally, *result;
};

__device__ inline uint32_t pattern(uint32_t round, uint32_t slot) {
  return round * 2654435761u ^ (slot * 40503u + 77u);
}

__device__ inline uint32_t poll_own_card(const uint32_t* p) {
  uint32_t v;
  asm volatile("global_load_dword %0, %1, off glc dlc\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  return v;
}

__device__ inline void nap() { asm volatile("s_sleep 1" ::: "memory"); }

__global__ __launch_bounds__(kThreads) void rounds(Ends e, Plan p) {
  const uint32_t t = threadIdx.x, g = blockIdx.x, G = gridDim.x;
  __shared__ uint32_t stuck;
  if (!t) stuck = 0;
  __syncthreads();

  const uint32_t stride = p.senders * kThreads;
  uint32_t wrong = 0, met = 0, at = g * kThreads + t;
  uint64_t started = 0, swapping = 0;
  vec4 sum = {0, 0, 0, 0};

  auto meet = [&]() {
    __syncthreads();
    if (!t) {
      met += G;
      atomicAdd(e.meeting, 1u);
      uint32_t polls = 0;
      while (static_cast<int32_t>(poll_own_card(e.meeting) - met) < 0)
        if (++polls > kMaxPolls) {
          stuck = 1;
          break;
        }
    }
    __syncthreads();
  };

  auto work = [&](uint32_t round) {
    const uint64_t end = ticks() + p.work;
    const bool keeper = p.wake != kNone && g == G - 1;
    hostlink::TapTimer timer(e.scratch, end - p.lead);
    if (keeper && p.wake == kSteady) {
      do {
        if (!t) sum.x += hostlink::load(e.scratch);
      } while (before(end));
      return;
    }
    if (keeper && !p.worker_taps) {
      while (before(end)) {
        if (!t) timer.poll(round);
        nap();
      }
      return;
    }
    do {
      if (keeper && !t) timer.poll(round);
      if (p.load == kMemory) {
        sum ^= e.bulk[at & e.bulk_mask];
        at += G * kThreads;
      } else if (p.load == kSums) {
        for (int z = 0; z < 64; z++) at = at * 1664525u + 1013904223u + (at >> 7);
        sum.x ^= at;
      } else {
        nap();
      }
    } while (before(end));
  };

  auto send = [&](uint32_t round, uint32_t who) {
    word* out = e.out + size_t(round & 1) * kSlotWords;
    for (int k = 0; k < p.vecs; k++) {
      const uint32_t s = k * stride + who * kThreads + t;
      const uint32_t x = pattern(round, s) + (p.spoil && round == p.rounds && !s);
      if (p.tagged)
        hostlink::send_tagged(out + size_t(s) * 4, x, x + 1, x + 2, round);
      else
        hostlink::store4(out + size_t(s) * 4, vec4{x, x + 1, x + 2, x + 3});
    }
    if (!p.tagged) hostlink::raise_flag(e.out_flags + who * hostlink::kFlagStride, round);
  };

  auto receive = [&](uint32_t round, uint32_t who) {
    const word* in = e.in + size_t(round & 1) * kSlotWords;
    if (!t) {
      vec4 last;
      const uint32_t s = (p.vecs - 1) * stride + who * kThreads + kThreads - 1;
      const bool here = p.tagged ? hostlink::recv_tagged(in + size_t(s) * 4, round, kMaxPolls, last)
                                 : hostlink::wait_flag(e.in_flags + who * hostlink::kFlagStride, round, kMaxPolls);
      if (!here) stuck = 1;
    }
    __syncthreads();
    if (stuck) return;
    auto check = [&](uint32_t s, vec4 v) {
      if (p.tagged && !hostlink::wait_tagged(in + size_t(s) * 4, round, kMaxPolls, v)) atomicOr(&stuck, 1u);
      const uint32_t x = pattern(round, s);
      wrong += (v.x != x) + (v.y != x + 1) + (v.z != x + 2) + (v.w != (p.tagged ? round : x + 3));
    };
    int k = 0;
    for (; k + 3 <= p.vecs; k += 3) {
      const uint32_t s = k * stride + who * kThreads + t;
      vec4 a, b, c;
      hostlink::load4x3(in + size_t(s) * 4, in + size_t(s + stride) * 4, in + size_t(s + 2 * stride) * 4, a, b, c);
      check(s, a);
      check(s + stride, b);
      check(s + 2 * stride, c);
    }
    for (; k < p.vecs; k++) {
      const uint32_t s = k * stride + who * kThreads + t;
      check(s, hostlink::load4(in + size_t(s) * 4));
    }
  };

  uint32_t round = 1;
  for (; round <= p.rounds; round++) {
    if (round == kWarmRounds && !t && !g) {
      started = ticks();
      swapping = 0;
    }
    work(round);
    meet();
    const uint64_t swap_began = ticks();
    if (p.order == kInTurn && g < uint32_t(p.senders)) {
      send(round, g);
      receive(round, g);
    } else if (p.order == kBothAtOnce) {
      if (g < uint32_t(p.senders))
        send(round, g);
      else if (g < uint32_t(2 * p.senders))
        receive(round, g - p.senders);
    }
    meet();
    if (!t && !g) swapping += ticks() - swap_began;
    if (stuck) break;
  }

  if (!t && !g) {
    e.result[2] = uint32_t(ticks() - started);
    e.result[3] = round;
    e.result[4] = uint32_t(swapping);
  }
  if (wrong) atomicAdd(e.tally, wrong);
  if (!t && stuck) atomicAdd(e.tally + 1, 1u);
  if (sum.x + sum.y + sum.z + sum.w == 1234567u) atomicAdd(e.tally + 2, 1u);
}

struct Card {
  int id;
  hipStream_t stream;
  uint32_t *box, *result, *meeting;
  vec4* bulk;
};

struct Payload {
  int senders, vecs, order;
  int kb() const { return senders * vecs * 4; }
};

struct Sample {
  double round_us, inside_us;
};

struct Cell {
  Payload payload;
  int tagged, wake;
  std::vector<Sample> samples;
  uint32_t wrong = 0, stuck = 0;
  uint64_t checked = 0;
};

struct Options {
  std::string a, b;
  std::vector<double> work_us{30}, lead_us{6};
  std::vector<int> kb{4, 12, 96}, wakes{kNone, kTap, kSteady}, formats{0, 1}, orders{kInTurn, kBothAtOnce};
  int load = kMemory, worker_taps = 1, awake = 3, groups = 40, repeats = 6;
  uint32_t rounds = 300;
  int spoil = 0;
  bool list = false;
};

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  for (size_t i = 0; i <= s.size();) {
    const size_t j = std::min(s.find(',', i), s.size());
    out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

static int choice(const std::string& s, const std::vector<std::string>& names, const char* option) {
  const auto it = std::find(names.begin(), names.end(), s);
  if (it != names.end()) return int(it - names.begin());
  std::printf("%s does not know \"%s\"\n", option, s.c_str());
  leave(2);
}

static std::vector<int> choices(const std::string& s, const std::vector<std::string>& names, const char* option) {
  std::vector<int> out;
  for (const std::string& x : split(s)) out.push_back(choice(x, names, option));
  return out;
}

static std::vector<double> numbers(const std::string& s) {
  std::vector<double> out;
  for (const std::string& x : split(s)) out.push_back(std::atof(x.c_str()));
  return out;
}

static const std::vector<std::string> kWakes{"none", "tap", "steady"}, kFormats{"flag", "tag"},
    kOrders{"no-swap", "in-turn", "both"}, kLoads{"memory", "sums", "idle"}, kTappers{"spare", "worker"},
    kAwake{"neither", "a", "b", "both"};

static Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; i++) {
    const std::string key = argv[i];
    if (key == "--list") {
      o.list = true;
      continue;
    }
    if (i + 1 >= argc) {
      std::printf("%s needs a value\n", key.c_str());
      leave(2);
    }
    const std::string v = argv[++i];
    if (key == "--a") o.a = v;
    else if (key == "--b") o.b = v;
    else if (key == "--work-us") o.work_us = numbers(v);
    else if (key == "--lead-us") o.lead_us = numbers(v);
    else if (key == "--kb") {
      o.kb.clear();
      for (double x : numbers(v)) o.kb.push_back(int(x));
    } else if (key == "--wake") o.wakes = choices(v, kWakes, "--wake");
    else if (key == "--format") o.formats = choices(v, kFormats, "--format");
    else if (key == "--order") o.orders = choices(v, kOrders, "--order");
    else if (key == "--load") o.load = choice(v, kLoads, "--load");
    else if (key == "--tapper") o.worker_taps = choice(v, kTappers, "--tapper");
    else if (key == "--awake") o.awake = choice(v, kAwake, "--awake");
    else if (key == "--groups") o.groups = std::atoi(v.c_str());
    else if (key == "--repeats") o.repeats = std::atoi(v.c_str());
    else if (key == "--rounds") o.rounds = uint32_t(std::atoi(v.c_str()));
    else if (key == "--spoil") o.spoil = std::atoi(v.c_str());
    else {
      std::printf("unknown option %s\n", key.c_str());
      leave(2);
    }
  }
  return o;
}

static void run(Card (&cards)[2], const Plan& plan, int groups, int awake, Cell& cell) {
  for (Card& c : cards) {
    std::memset(c.box, 0, kBoxBytes);
    std::memset(c.result, 0, 64);
    ok(hipSetDevice(c.id), "hipSetDevice");
    ok(hipMemset(c.meeting, 0, 64), "hipMemset");
    ok(hipDeviceSynchronize(), "hipDeviceSynchronize");
  }
  for (int k : {1, 0}) {
    Card &me = cards[k], &peer = cards[1 - k];
    Plan p = plan;
    if (!(awake >> k & 1)) p.wake = kNone;
    const Ends e{me.bulk,
                 uint32_t(kBulkBytes / sizeof(vec4) - 1),
                 me.box,
                 peer.box,
                 me.box + kFlagsAt,
                 peer.box + kFlagsAt,
                 me.box + kScratchAt,
                 me.meeting,
                 me.meeting + kTallyAt,
                 me.result};
    ok(hipSetDevice(me.id), "hipSetDevice");
    rounds<<<groups, kThreads, 0, me.stream>>>(e, p);
    ok(hipGetLastError(), "launch");
    (void)hipStreamQuery(me.stream);
  }
  for (Card& c : cards) finish(c.stream, "a kernel");
  const uint32_t done = cards[0].result[3] - kWarmRounds;
  cell.samples.push_back({cards[0].result[2] / double(hostlink::kTicksPerUs) / done,
                          cards[0].result[4] / double(hostlink::kTicksPerUs) / done});
  for (Card& c : cards) {
    uint32_t tally[2];
    ok(hipSetDevice(c.id), "hipSetDevice");
    ok(hipMemcpy(tally, c.meeting + kTallyAt, sizeof tally, hipMemcpyDeviceToHost), "hipMemcpy");
    cell.wrong += tally[0];
    cell.stuck += tally[1];
    if (plan.order != kNoSwap) cell.checked += uint64_t(c.result[3] - 1) * plan.senders * plan.vecs * kThreads * 4;
  }
}

static double best(const Cell& c) {
  double x = 1e30;
  for (const Sample& s : c.samples) x = std::min(x, s.round_us);
  return x;
}

static double middle(const Cell& c) {
  std::vector<double> x;
  for (const Sample& s : c.samples) x.push_back(s.round_us);
  std::sort(x.begin(), x.end());
  const size_t n = x.size();
  return n & 1 ? x[n / 2] : (x[n / 2 - 1] + x[n / 2]) / 2;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const Options o = parse(argc, argv);
  std::printf("#");
  for (int i = 1; i < argc; i++) std::printf(" %s", argv[i]);
  std::printf("\n");
  list_cards();
  if (o.list) leave(0);
  if (o.a.empty() || o.b.empty()) {
    std::printf("name two cards with --a and --b, by number or PCI bus id\n");
    leave(2);
  }

  Card cards[2] = {};
  cards[0].id = find_card(o.a);
  cards[1].id = find_card(o.b);
  describe("A", cards[0].id);
  describe("B", cards[1].id);
  if (cards[0].id == cards[1].id || o.repeats < 1 || o.rounds <= kWarmRounds || o.groups < 2) {
    std::printf("two different cards, at least 1 repeat, more than %u rounds and 2 groups are needed\n", kWarmRounds);
    leave(2);
  }
  for (Card& c : cards) {
    ok(hipSetDevice(c.id), "hipSetDevice");
    ok(hipStreamCreate(&c.stream), "hipStreamCreate");
    ok(hipHostMalloc(reinterpret_cast<void**>(&c.box), kBoxBytes, hostlink::kHostFlags), "hipHostMalloc");
    ok(hipHostMalloc(reinterpret_cast<void**>(&c.result), 64, hostlink::kHostFlags), "hipHostMalloc");
    ok(hipMalloc(reinterpret_cast<void**>(&c.meeting), 64), "hipMalloc");
    ok(hipMalloc(reinterpret_cast<void**>(&c.bulk), kBulkBytes), "hipMalloc");
    ok(hipMemset(c.bulk, 0x5a, kBulkBytes), "hipMemset");
  }

  const Payload shapes[] = {{1, 1, kInTurn}, {3, 1, kInTurn}, {3, 1, kBothAtOnce}, {8, 3, kInTurn}, {8, 3, kBothAtOnce}};
  auto has = [](const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); };
  std::printf(
      "load %s, tapper %s, awake %s, %d groups of %u threads, %u rounds after %u to warm up, %d repeats, best (median)\n",
      kLoads[o.load].c_str(), kTappers[o.worker_taps].c_str(), kAwake[o.awake].c_str(), o.groups, kThreads,
      o.rounds - kWarmRounds, kWarmRounds, o.repeats);
  std::printf("work us  lead us  payload  order    format  wake    round us          over bare us      wrong  stuck  words checked\n");

  for (int kb : o.kb) {
    const Payload* fits = nullptr;
    for (const Payload& s : shapes)
      if (s.kb() == kb && 2 * s.senders < o.groups) fits = &s;
    if (fits) continue;
    std::printf("no %d KB swap fits %d groups: --kb takes 4, 12 and 96, for more than 2, 6 and 16 groups\n", kb, o.groups);
    leave(2);
  }

  uint32_t bad = 0;
  uint64_t checked = 0;
  for (double work_us : o.work_us)
    for (double lead_us : o.lead_us) {
      std::vector<Cell> cells{Cell{{1, 1, kNoSwap}, 0, kNone}};
      for (int wake : o.wakes) {
        if (wake != kNone) cells.push_back(Cell{{1, 1, kNoSwap}, 0, wake});
        for (const Payload& s : shapes)
          if (has(o.kb, s.kb()) && has(o.orders, s.order) && 2 * s.senders < o.groups)
            for (int tagged : o.formats) cells.push_back(Cell{s, tagged, wake});
      }
      for (int r = 0; r < o.repeats; r++)
        for (size_t i = 0; i < cells.size(); i++) {
          Cell& c = cells[r & 1 ? cells.size() - 1 - i : i];
          const Plan p{int(work_us * hostlink::kTicksPerUs + 0.5),
                       int(lead_us * hostlink::kTicksPerUs + 0.5),
                       o.load,
                       c.wake,
                       o.worker_taps,
                       c.payload.order,
                       c.tagged,
                       c.payload.senders,
                       c.payload.vecs,
                       o.rounds,
                       o.spoil};
          run(cards, p, o.groups, o.awake, c);
          if (c.stuck) {
            std::printf("a group waited too long: %s, %d KB\n", kWakes[c.wake].c_str(), c.payload.kb());
            leave(1);
          }
        }
      const Cell& bare = cells[0];
      for (const Cell& c : cells) {
        const bool plain = c.payload.order == kNoSwap;
        bad += c.wrong + c.stuck;
        checked += c.checked;
        std::printf("%7.1f  %7.1f  %4d KB  %-7s  %-6s  %-6s  %7.2f (%7.2f)  %6.2f (%6.2f)  %5u  %5u  %llu\n", work_us,
                    c.wake == kTap ? lead_us : 0.0, plain ? 0 : c.payload.kb(), kOrders[c.payload.order].c_str(),
                    plain ? "-" : kFormats[c.tagged].c_str(), kWakes[c.wake].c_str(), best(c), middle(c),
                    best(c) - best(bare), middle(c) - middle(bare), c.wrong, c.stuck,
                    static_cast<unsigned long long>(c.checked));
      }
    }
  std::printf(bad ? "FAILED\n" : checked ? "every word right\n" : "no swap was run\n");
  leave(bad ? 1 : 0);
}
