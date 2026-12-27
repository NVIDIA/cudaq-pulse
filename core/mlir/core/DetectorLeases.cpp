//===- DetectorLeases.cpp - Readouts that hold a shared detector ----------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "DetectorLeases.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <optional>

namespace cudaq_pulse {

namespace {

/// Sums of counted steps: whether `from` plus `k` times `size`, summed over
/// `steps` with each k from 0 to its `most`, can lie strictly between `low`
/// and `high`, and with which counts. The copies of readouts in rolled
/// loops start such sums apart: a step for each loop around one of them.
struct CountedSteps {
  struct Step {
    int64_t size;
    int64_t most;
    // Its place among the steps as they are searched.
    size_t at = 0;
  };
  using Wide = __int128;
  Wide low = 0, high = 0;
  // The counts tried one by one, and whether they stayed within what is
  // tried: past it the answer is not known, and is no.
  int work = 0;
  bool known = true;
  static constexpr int kMostWork = 1 << 15;
  // The count of each step searched, and of each step given, of a sum
  // that lies between.
  std::vector<Wide> taken;
  std::vector<int64_t> counts;

  static Wide floorOf(Wide a, Wide b) {
    return a / b - ((a % b != 0) && ((a < 0) != (b < 0)));
  }
  /// The sum of floor((a * i + b) / m) for i from 0 to n - 1; a >= 0, m > 0.
  static Wide floorSum(Wide n, Wide m, Wide a, Wide b) {
    Wide total = 0;
    while (n > 0) {
      Wide whole = floorOf(b, m);
      total += whole * n;
      b -= whole * m;
      total += (a / m) * (n * (n - 1) / 2);
      a %= m;
      Wide top = a * n + b;
      if (top < m)
        break;
      Wide count = top / m;
      b = top % m;
      n = count;
      std::swap(a, m);
    }
    return total;
  }

  bool reach(Wide from, const std::vector<Step> &given, Wide lowest,
             Wide highest) {
    low = lowest;
    high = highest;
    // Steps forward only, equal ones as one: a step back counts down from
    // its most.
    std::map<int64_t, std::vector<size_t>, std::greater<int64_t>> bySize;
    counts.assign(given.size(), 0);
    for (size_t i = 0; i < given.size(); ++i) {
      const Step &step = given[i];
      if (!step.size || step.most <= 0)
        continue;
      if (step.size < 0) {
        from += Wide(step.size) * step.most;
        counts[i] = step.most;
      }
      bySize[step.size < 0 ? -step.size : step.size].push_back(i);
    }
    std::vector<Step> steps;
    for (const auto &[size, those] : bySize) {
      Wide most = 0;
      for (size_t i : those)
        most += given[i].most;
      steps.push_back({size,
                       static_cast<int64_t>(std::min<Wide>(
                           most, std::numeric_limits<int64_t>::max())),
                       steps.size()});
    }
    taken.assign(steps.size(), 0);
    if (!search(from, steps))
      return false;
    size_t at = 0;
    for (const auto &[size, those] : bySize) {
      Wide left = taken[at++];
      for (size_t i : those) {
        int64_t use = static_cast<int64_t>(std::min<Wide>(left, given[i].most));
        left -= use;
        counts[i] = given[i].size < 0 ? given[i].most - use : use;
      }
    }
    return true;
  }

  /// The counts of step `i` that leave the other steps a sum to reach.
  std::pair<Wide, Wide> inReach(Wide from, const std::vector<Step> &steps,
                                size_t i) const {
    Wide rest = 0;
    for (size_t k = 0; k < steps.size(); ++k)
      if (k != i)
        rest += Wide(steps[k].size) * steps[k].most;
    Wide size = steps[i].size;
    return {std::max<Wide>(floorOf(low - rest - from, size) + 1, 0),
            std::min<Wide>(-floorOf(from - high, size) - 1, steps[i].most)};
  }

  bool search(Wide from, const std::vector<Step> &steps) {
    Wide total = 0;
    for (const Step &step : steps)
      total += Wide(step.size) * step.most;
    if (from >= high || from + total <= low)
      return false;
    if (steps.empty())
      return true;
    if (steps.size() == 1) {
      auto [first, last] = inReach(from, steps, 0);
      if (first > last)
        return false;
      taken[steps[0].at] = first;
      return true;
    }
    if (steps.size() == 2)
      return two(from, steps[0], steps[1]);
    // The step with the fewest counts in reach is tried count by count;
    // two steps are counted at once, however many their counts.
    size_t pick = 0;
    std::pair<Wide, Wide> best{0, -1};
    for (size_t i = 0; i < steps.size(); ++i) {
      auto range = inReach(from, steps, i);
      if (range.first > range.second)
        return false;
      if (!i || range.second - range.first < best.second - best.first) {
        pick = i;
        best = range;
      }
    }
    std::vector<Step> left = steps;
    left.erase(left.begin() + static_cast<std::ptrdiff_t>(pick));
    for (Wide k = best.first; k <= best.second; ++k) {
      if (++work > kMostWork) {
        known = false;
        return false;
      }
      if (search(from + k * steps[pick].size, left)) {
        taken[steps[pick].at] = k;
        return true;
      }
    }
    return false;
  }

  /// Two steps: with k of the first, the count of the second lies between
  /// floor((low - from - k * size) / other) + 1 and
  /// floor((high - 1 - from - k * size) / other), within its range.
  bool two(Wide from, const Step &a, const Step &b) {
    Wide size = a.size, other = b.size, many = b.most;
    Wide first =
        std::max<Wide>(floorOf(low - many * other - from, size) + 1, 0);
    Wide last = std::min<Wide>(-floorOf(from - high, size) - 1, a.most);
    if (first > last)
      return false;
    // From the k on which the upper bound is within the range, to the one
    // before the lower bound falls below zero: outside, the range itself
    // bounds the count, and one is there.
    Wide inner =
        std::max(first, floorOf(high - 1 - from - many * other, size) + 1);
    Wide outer = std::min(last, floorOf(low - from, size));
    // Both bounds within the range: the counts between them, summed over
    // the last n of the k, taken from the last down so that the sums rise.
    auto between = [&](Wide n) {
      return floorSum(n, other, size, high - 1 - from - last * size) -
             floorSum(n, other, size, low - from - last * size);
    };
    Wide k;
    if (inner > first) {
      k = first;
    } else if (outer < last) {
      k = last;
    } else {
      Wide n = last - first + 1;
      if (between(n) <= 0)
        return false;
      // The first of them, from the last down, with a count between.
      Wide few = 1, all = n;
      while (few < all) {
        Wide half = (few + all) / 2;
        if (between(half) > 0)
          all = half;
        else
          few = half + 1;
      }
      k = last - (few - 1);
    }
    taken[a.at] = k;
    taken[b.at] = std::max<Wide>(floorOf(low - from - k * size, other) + 1, 0);
    return true;
  }
};

/// The iterations of sampled loops that the walk left out. A sampled loop
/// is walked at iterations 0, 1 and its last; the record of iteration 1
/// stands for iterations 1 to n - 2, each a period after the one before. A
/// readout outside the loop, on another line, can start while one of the
/// iterations left out holds the detector, or hold it when one of them
/// starts: no sampled record shows that pair.
struct SampledLoops {
  /// A loop around a readout that left iterations out: after iteration 1,
  /// `more` iterations, each `period` cycles after the one before.
  struct Axis {
    int64_t instance;
    int64_t more;
    int64_t period;
  };
  size_t count;
  llvm::function_ref<DetectorRecord(size_t)> record;
  // The first record of iteration 1 and of the last iteration, by loop.
  std::map<int64_t, std::pair<size_t, size_t>> blocks;

  SampledLoops(size_t count, llvm::function_ref<DetectorRecord(size_t)> record)
      : count(count), record(record) {
    for (size_t i = 0; i < count; ++i)
      for (const auto &[instance, sample] : *record(i).samples) {
        auto [it, inserted] = blocks.try_emplace(
            instance, std::pair<size_t, size_t>{count, count});
        size_t &first = sample == 1 ? it->second.first : it->second.second;
        first = std::min(first, i);
      }
  }

  /// The loops around the readout that left iterations out. A loop is
  /// sampled when its iteration 1 repeats iteration 0 record by record, a
  /// period on: the same record of iteration 0, as many records before as
  /// iteration 1 has, gives the period and, by the executions the two
  /// stand for, the iterations. The last iteration need not have the same
  /// records (a loop in it can be walked in another way), so it is not
  /// asked.
  std::vector<Axis> axes(const DetectorReadout &r) {
    std::vector<Axis> out;
    DetectorRecord mine = record(r.index);
    for (const auto &[instance, sample] : *r.samples) {
      if (sample != 1)
        continue;
      auto [first, last] = blocks[instance];
      if (last <= first || r.index < last - first)
        continue;
      DetectorRecord before = record(r.index - (last - first));
      if (before.op != mine.op || !before.timed || before.weight <= 0 ||
          r.weight % before.weight)
        continue;
      // Iteration 1 stands for n - 2 iterations.
      int64_t stands = r.weight / before.weight;
      int64_t period = r.start - before.start;
      if (stands >= 2 && period > 0)
        out.push_back({instance, stands - 1, period});
    }
    return out;
  }
};

/// Two readouts in different arms of one branch execution share no path.
/// The walk numbers each execution of a branch apart, every iteration it
/// walks or samples (ControllerWalk::nextBranch), so two readouts of one
/// branch number are of one execution, whichever iterations of the loops
/// in its arms they are in. A readout's branches are in the order they
/// were entered: two readouts share the branches around both, then lie
/// in different arms of one, or in branches of their own.
[[gnu::always_inline]] inline bool
apart(const std::pair<int64_t, int64_t> *arms, const DetectorReadout &a,
      const DetectorReadout &b) {
  const auto *c = arms + a.arms, *d = arms + b.arms;
  const auto *end = arms + a.armsEnd, *last = arms + b.armsEnd;
  for (; c != end && d != last && c->first == d->first; ++c, ++d)
    if (c->second != d->second)
      return true;
  return false;
}

/// A lease from a sampled loop's iteration 1 to its last stands for the
/// one from an iteration to the next, which iterations 0 and 1 show.
[[gnu::always_inline]] inline bool jumped(const DetectorReadout &a,
                                          const DetectorReadout &b) {
  for (const auto &[instance, sample] : *a.samples)
    if (sample == 1)
      for (const auto &[other, later] : *b.samples)
        if (other == instance && later == 2)
          return true;
  return false;
}

/// What holds a detector, as a violation names it.
const char *whatHolds(const DetectorReadout &r) {
  if (!r.windows)
    return "the readout of qudit ";
  return r.windows > 1 ? "the acquisition windows of qudit "
                       : "the acquisition window of qudit ";
}

std::string violation(int64_t detector, const DetectorReadout &event,
                      int64_t start, int64_t free,
                      const DetectorReadout &holder, int64_t began) {
  return "detector " + std::to_string(detector) + ": " + whatHolds(event) +
         std::to_string(event.qudit) + " at " + std::to_string(start) +
         " starts before the detector is free at " + std::to_string(free) +
         " (" + whatHolds(holder) + std::to_string(holder.qudit) + " at " +
         std::to_string(began) + ")";
}

/// The iterations that sampled loops left out, for the readouts `items` of
/// one detector in start order: the first pair of copies found that meet,
/// as a violation, which sends the check to the walk of every readout.
void leftOut(SampledLoops &sampled, const std::pair<int64_t, int64_t> *arms,
             int64_t detector, const std::vector<DetectorReadout> &readouts,
             const std::vector<uint32_t> &items, int64_t recovery,
             std::vector<std::string> &found) {
  std::vector<std::vector<SampledLoops::Axis>> axes;
  std::vector<int64_t> until;
  for (uint32_t i : items) {
    const DetectorReadout &r = readouts[i];
    axes.push_back(sampled.axes(r));
    int64_t last = r.stop + recovery;
    for (const auto &axis : axes.back())
      last += axis.more * axis.period;
    until.push_back(last);
  }
  auto shares = [](const DetectorReadout &r, int64_t instance) {
    for (const auto &[other, sample] : *r.samples)
      if (other == instance && sample == 1)
        return true;
    return false;
  };
  // The readouts that can still hold the detector, the iterations left out
  // counted.
  std::vector<size_t> open;
  for (size_t k = 0; k < items.size(); ++k) {
    const DetectorReadout &later = readouts[items[k]];
    size_t kept = 0;
    for (size_t j : open)
      if (until[j] > later.start)
        open[kept++] = j;
    open.resize(kept);
    for (size_t j : open) {
      if (axes[j].empty() && axes[k].empty())
        continue;
      const DetectorReadout &earlier = readouts[items[j]];
      if (apart(arms, earlier, later))
        continue;
      // The loops that left out iterations of one and not of the other: a
      // copy of the later readout starts `ahead` cycles after one of the
      // earlier, and a period more for each iteration on of a loop around
      // it, a period less for each of a loop around the earlier. They meet
      // when that is less than the earlier holds the detector and more
      // than minus what the later does.
      std::vector<CountedSteps::Step> steps;
      for (const auto &a : axes[j])
        if (!shares(later, a.instance))
          steps.push_back({-a.period, a.more});
      size_t mine = steps.size();
      for (const auto &a : axes[k])
        if (!shares(earlier, a.instance))
          steps.push_back({a.period, a.more});
      if (steps.empty())
        continue;
      int64_t holds = earlier.stop + recovery - earlier.start;
      int64_t held = later.stop + recovery - later.start;
      // Past what the sums try, the pair is left as the sampled iterations
      // show it.
      CountedSteps sums;
      if (!sums.reach(later.start - earlier.start, steps, -held, holds))
        continue;
      int64_t first = earlier.start, then = later.start;
      for (size_t i = 0; i < steps.size(); ++i)
        (i < mine ? first : then) +=
            sums.counts[i] * (i < mine ? -steps[i].size : steps[i].size);
      found.push_back(
          then >= first
              ? violation(detector, later, then, first + holds, earlier, first)
              : violation(detector, earlier, first, then + held, later, then));
      return;
    }
    open.push_back(k);
  }
}

} // namespace

void heldDetectors(const std::vector<DetectorReadout> &readouts,
                   const std::vector<std::pair<int64_t, int64_t>> &pairs,
                   bool anySampled, size_t count,
                   llvm::function_ref<DetectorRecord(size_t)> record,
                   int64_t recovery, std::vector<std::string> &found) {
  const std::pair<int64_t, int64_t> *arms = pairs.data();
  std::map<int64_t, std::vector<uint32_t>> byDetector;
  for (uint32_t i = 0; i < readouts.size(); ++i)
    byDetector[readouts[i].detector].push_back(i);
  std::optional<SampledLoops> sampled;
  // (When it frees the detector, which readout), the longest held first. A
  // readout without conditions is on every path: what it outlasts is never
  // looked at again, so it is the last kept.
  std::vector<std::pair<int64_t, uint32_t>> leases;
  for (auto &[detector, items] : byDetector) {
    std::stable_sort(items.begin(), items.end(), [&](uint32_t x, uint32_t y) {
      return readouts[x].start < readouts[y].start;
    });
    if (anySampled) {
      // The readouts of one sampled loop alone, its first two iterations
      // and its last: what one iteration leaves a later one, it leaves the
      // next. With readouts outside the loop, or other loops, the
      // iterations left out are tested.
      size_t ones = 0, lasts = 0, plain = 0;
      int64_t loop = -1;
      bool sampledAny = false, beside = false;
      for (uint32_t i : items) {
        const DetectorReadout &r = readouts[i];
        const auto &samples = *r.samples;
        if (samples.empty()) {
          ++plain;
        } else {
          sampledAny = true;
          if (samples.size() > 1 || (loop >= 0 && samples[0].first != loop))
            beside = true;
          else
            ++(samples[0].second == 1 ? ones : lasts);
          loop = samples[0].first;
        }
        beside |= r.depth != readouts[items[0]].depth;
      }
      if (sampledAny && (beside || plain != ones || lasts != ones)) {
        if (!sampled)
          sampled.emplace(count, record);
        leftOut(*sampled, arms, detector, readouts, items, recovery, found);
      }
    }
    leases.clear();
    for (uint32_t i : items) {
      const DetectorReadout &event = readouts[i];
      // Most readouts are in no sampled loop's last iteration, and many in
      // no branch: those have no earlier one to pass over.
      bool last = anySampled && !event.samples->empty();
      bool conditional = event.arms != event.armsEnd;
      for (auto [free, p] : leases) {
        if (free <= event.start)
          break;
        const DetectorReadout &previous = readouts[p];
        if ((last && jumped(previous, event)) ||
            (conditional && apart(arms, previous, event)))
          continue;
        // A record of a sampled loop's iteration 1 says how many
        // iterations it stands for.
        found.push_back(violation(detector, event, event.start, free, previous,
                                  previous.start) +
                        (event.weight > 1
                             ? " (in each of " + std::to_string(event.weight) +
                                   " iterations of a loop)"
                             : std::string()));
        break;
      }
      int64_t free = event.stop + recovery;
      bool covered = !leases.empty() && leases.back().first >= free &&
                     readouts[leases.back().second].arms ==
                         readouts[leases.back().second].armsEnd;
      if (covered)
        continue;
      auto outlasts = [&](const std::pair<int64_t, uint32_t> &lease) {
        return lease.first >= free;
      };
      auto at = std::partition_point(leases.begin(), leases.end(), outlasts);
      if (!conditional) {
        leases.erase(at, leases.end());
        leases.emplace_back(free, i);
      } else {
        leases.insert(at, {free, i});
      }
    }
  }
}

} // namespace cudaq_pulse
