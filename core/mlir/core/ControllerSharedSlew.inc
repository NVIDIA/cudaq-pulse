// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct SharedSlewChoice {
  double total = 0.0;
  std::vector<const SlewStep *> steps;
};

bool exclusiveSharedSteps(const SlewStep &left, const SlewStep &right) {
  for (const SlewPlay *a : {left.play, left.previous})
    for (const SlewPlay *b : {right.play, right.previous})
      if (a && b && exclusiveSlewPlays(*a, *b))
        return true;
  return false;
}

void chooseSlewSteps(llvm::ArrayRef<llvm::ArrayRef<SlewStep>> lines,
                     SharedSlewChoice &current, SharedSlewChoice &best) {
  if (lines.empty()) {
    if (current.steps.size() > 1 &&
        (best.steps.empty() || current.total > best.total))
      best = current;
    return;
  }
  const auto later = lines.drop_front();
  chooseSlewSteps(later, current, best);
  const double total = current.total;
  for (const auto &step : lines.front()) {
    if (llvm::any_of(current.steps, [&](const SlewStep *other) {
          return exclusiveSharedSteps(step, *other);
        }))
      continue;
    current.steps.push_back(&step);
    current.total = total + step.change;
    chooseSlewSteps(later, current, best);
    current.steps.pop_back();
  }
  current.total = total;
}

SharedSlewChoice
mostSharedSlew(llvm::ArrayRef<llvm::ArrayRef<SlewStep>> lines) {
  // Match Python's upper bound on the branch-compatible combinations it
  // checks. Beyond that bound, use the sum of the largest steps as the limit.
  constexpr size_t maxChoices = 4096;
  size_t choices = 1;
  for (const auto &line : lines) {
    if (line.size() >= maxChoices || choices > maxChoices / (line.size() + 1)) {
      SharedSlewChoice conservative;
      for (const auto &group : lines) {
        auto step = std::max_element(
            group.begin(), group.end(),
            [](const auto &a, const auto &b) { return a.change < b.change; });
        conservative.total += step->change;
        conservative.steps.push_back(step);
      }
      return conservative;
    }
    choices *= line.size() + 1;
  }
  SharedSlewChoice current, best;
  chooseSlewSteps(lines, current, best);
  return best;
}

void checkSharedSlewInstant(
    std::vector<SlewStep> &steps,
    llvm::ArrayRef<std::optional<LimitedDriveLine>> lines, double rate,
    SlewDiagnostics &diagnostics) {
  if (steps.size() < 2 ||
      llvm::none_of(steps, [](const auto &step) { return step.change > 0.0; }))
    return;
  std::stable_sort(steps.begin(), steps.end(),
                   [](const auto &a, const auto &b) {
                     return std::pair(a.line, a.play->record) <
                            std::pair(b.line, b.play->record);
                   });
  std::vector<llvm::ArrayRef<SlewStep>> byLine;
  for (size_t first = 0; first < steps.size();) {
    size_t end = first + 1;
    while (end < steps.size() && steps[end].line == steps[first].line)
      ++end;
    byLine.emplace_back(steps.data() + first, end - first);
    first = end;
  }
  if (byLine.size() < 2)
    return;
  const auto chosen = mostSharedSlew(byLine);
  if (chosen.steps.empty())
    return;
  const auto &first = *chosen.steps.front();
  const auto &drive = *lines[first.line];
  if (!exceedsDriveBound(chosen.total * rate, drive.bound.maximum))
    return;
  double largestAlone = 0;
  for (const auto *step : chosen.steps)
    if (exceedsDriveBound(step->change * rate,
                          lines[step->line]->bound.maximum))
      largestAlone = std::max(largestAlone, step->change);
  if (!exceedsDriveBound(chosen.total, largestAlone))
    return;

  std::vector<int64_t> otherQudits;
  for (const auto *step : llvm::drop_begin(chosen.steps))
    otherQudits.push_back(lines[step->line]->qudit);
  llvm::sort(otherQudits);
  std::string otherNames;
  for (int64_t qudit : otherQudits) {
    if (!otherNames.empty())
      otherNames += ", ";
    otherNames += std::to_string(qudit);
  }
  auto where = [&]() -> std::string {
    switch (first.point) {
    case SlewPoint::Start:
      return "at its start";
    case SlewPoint::End:
      return "at its end";
    case SlewPoint::Sample:
      return "at its sample " + std::to_string(first.sample);
    }
    llvm_unreachable("unknown slew point");
  }();
  where += " together with the drives of qudit " + otherNames +
           " on its output, the sum of its tones";
  const auto at = limitedDriveName(first.line, drive) + ": the drive at " +
                  std::to_string(first.play->start);
  diagnostics[first.play->record].push_back(
      slewStepMessage(at, chosen.total * rate, where, slewBound(drive.bound)));
}

void checkSharedSlew(SharedSlewSteps &shared,
                     llvm::ArrayRef<std::optional<LimitedDriveLine>> lines,
                     const DriveSlewSpec &limits,
                     SlewDiagnostics &diagnostics) {
  // Merge the boundaries with each play's interior samples in time order.
  // Keep one cursor for each sampled play instead of storing a step per sample.
  auto later = [](const auto &left, const auto &right) {
    return left.tick > right.tick;
  };
  std::priority_queue<SlewStep, std::vector<SlewStep>, decltype(later)> samples(
      later);
  for (const auto &[line, play] : shared.interior)
    samples.push({static_cast<SlewTick>(play->start) * limits.samplesNum +
                      limits.samplesDen,
                  line, play, nullptr, play->envelope->changes.front(),
                  SlewPoint::Sample, 1});
  std::stable_sort(shared.edges.begin(), shared.edges.end(),
                   [&](const auto &a, const auto &b) { return later(b, a); });
  auto edge = shared.edges.begin();
  std::vector<SlewStep> at;
  while (edge != shared.edges.end() || !samples.empty()) {
    const auto tick = samples.empty() || (edge != shared.edges.end() &&
                                          edge->tick < samples.top().tick)
                          ? edge->tick
                          : samples.top().tick;
    at.clear();
    while (edge != shared.edges.end() && edge->tick == tick)
      at.push_back(*edge++);
    while (!samples.empty() && samples.top().tick == tick) {
      auto step = samples.top();
      samples.pop();
      at.push_back(step);
      const auto &changes = step.play->envelope->changes;
      if (step.sample < changes.size()) {
        step.tick += limits.samplesDen;
        step.change = changes[step.sample++];
        samples.push(step);
      }
    }
    checkSharedSlewInstant(at, lines, limits.sampleRateGHz, diagnostics);
  }
}
