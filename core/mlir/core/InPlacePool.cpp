// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A thread pool that runs each task as it is given (InPlacePool.h).

#include "InPlacePool.h"

#include "llvm/Support/ThreadPool.h"

namespace cudaq_pulse {
namespace {

class InPlace final : public llvm::ThreadPoolInterface {
public:
  void wait() override {}
  void wait(llvm::ThreadPoolTaskGroup &) override {}
  unsigned getMaxConcurrency() const override { return 1; }

private:
  void asyncEnqueue(llvm::unique_function<void()> task,
                    llvm::ThreadPoolTaskGroup *) override {
    task();
  }
};

} // namespace

llvm::ThreadPoolInterface &inPlacePool() {
  static auto *pool = new InPlace();
  return *pool;
}

} // namespace cudaq_pulse
