# rdna2-win-tap

On Windows, two AMD RDNA 2 cards that work together through system RAM pay about 4 µs extra on every exchange, because a card's path to RAM dozes off after roughly 12 µs without use. One small write sent a few microseconds early wakes it. This repo holds a header-only fix for HIP kernels, the benchmark behind the numbers, and a check of whether two cards can reach each other's memory directly.

| 4 KB each way after 30 µs of work | round | cost of the swap |
|---|---|---|
| no tap | 38.48 µs | 7.27 µs |
| one tap per card, 6 µs early | 34.40 µs | **3.19 µs** |
| reading RAM the whole time | 34.53 µs | 3.32 µs |

Two RX 6700 XT, HIP runtime 7.17.26391, Windows 11; best of 6 runs of 280 rounds, medians within 0.2 µs of them. *Cost* is the round minus the same 30 µs round with no swap and no tap (31.21 µs).

A second session, after the error count moved into the cards' own memory, gave 38.53, 34.52 and 34.57 µs, and none of its 2.5 billion words arrived wrong. In the default run every 4 and 12 KB result repeated within 0.25 µs; at 96 KB they moved by up to 4 µs, so read those as rough. All tables here are from the first session.

## Use it

One work-group sends the tap while it goes on working. Copy `include/rdna2_hostlink.hpp` into your project:

```cpp
#include "rdna2_hostlink.hpp"

// scratch: any word in coherent host memory (hipHostMalloc with hostlink::kHostFlags) that nobody reads
// expected_end: when this card will be done, in hostlink::ticks(), 100 to the microsecond
hostlink::TapTimer timer(scratch, expected_end - 6 * hostlink::kTicksPerUs);

while (working) {
  // ... a slice of work, a microsecond or two ...
  if (threadIdx.x == 0) timer.poll(round);
}
```

Both cards have to do it. With only one awake the round took 38.38 or 37.75 µs instead of 34.40.

The header also has the two ways to hand data over that the benchmark compares: a flag after the data (`store4`, `raise_flag`, `wait_flag`), and the round number inside every 16 bytes (`send_tagged`, `recv_tagged`), which saves the wait between data and flag, about 0.3 µs at 4 KB and 0.9 µs at 12 KB, for a quarter of the payload.

## What we saw

**When the path dozes off** (4 KB, flag, no tap):

| work between swaps | 2 to 12 µs | 13 µs | 20 µs | 30 µs | 100 µs |
|---|---|---|---|---|---|
| cost of the swap | 3.1 to 3.3 µs | 9.03 µs | 7.30 µs | 7.29 µs | 7.36 µs |

**How early to tap** (30 µs of work, round time):

| lead | none | 1 µs | 2 µs | 3 µs | 4 µs | 6 to 15 µs | 20 µs | 25 µs |
|---|---|---|---|---|---|---|---|---|
| round | 38.5 | 37.75 | 36.74 | 35.75 | 34.74 | **34.40 to 34.45** | 38.59 | 38.61 |

Later than about 4 µs, the swap waits for the path to wake. Earlier than about 15 µs, it has dozed off again.

**Larger swaps** (in turn, flag, tap 6 µs early):

| each way | no tap | tap |
|---|---|---|
| 4 KB | 38.48 µs | 34.40 µs |
| 12 KB | 40.55 µs | 36.42 µs |
| 96 KB | 65.10 µs | 60.85 µs |

**When the card's own memory is quiet too, a tap is not enough.** With a kernel that only computes, or only waits, the path sleeps much deeper: a 4 KB round usually took 68 to 69 µs. A tap 15 µs early brought that to 49.6 µs, but the tap itself held the round up by 14 µs. Reading RAM the whole time (`--wake steady`) gave 35.4 µs. So use the tap while the kernel streams from VRAM, as a language model does, and steady reads when it does not.

We do not know the mechanism. It behaves like a power-saving state, but nothing here proves which one. We have measured one PC and RX 6700 XT cards only; other RDNA 2 cards, drivers and boards may differ, which is why the benchmark is here.

## Run it

Install the Windows HIP SDK with clang. In Command Prompt, clone the repository and build the two tools. The build uses `HIP_PATH` by default. If it is unset, set `HIP_SDK` to your SDK directory before running `build.bat`.

```bat
git clone https://github.com/Stickman803/rdna2-win-tap.git
cd rdna2-win-tap
build.bat
bin\hostlink_bench.exe --list
```

Replace the example PCI bus IDs below with two from the list.

```bat
bin\hostlink_bench.exe --a 0000:03:00.0 --b 0000:06:00.0
```

Name both cards, by PCI bus ID if you can: HIP's numbers can change after a restart. `--kb 4,12,96`, `--wake none,tap,steady`, `--lead-us`, `--work-us`, `--load memory,sums,idle` (one of them), `--awake neither|a|b|both`, `--format flag,tag` and `--order in-turn,both` choose what is measured.

Every word is checked on arrival, and errors are counted in the card's own memory: a card in a slot without PCIe atomics loses atomic adds to host memory without a word, so a count kept there can read zero when it is not. `--spoil 1` sends one wrong word on purpose, and the run must then end in `FAILED`.

`bin\peer_check.exe A B` asks HIP whether two cards can reach each other's memory, tests it if so, and times the way through RAM. On this PC HIP says no for every pair, so the direct route in it is untested.

Every wait in these kernels gives up after a set number of polls, so a lost message ends the run instead of hanging the card.

MIT licence.
