// SPDX-License-Identifier: Apache-2.0
// LocalTune modification (2026-12-30): adapted for LocalTune; retained implementation.
#include "logger.h"

namespace ops {

// Static member definition
std::unique_ptr<Logger> LogManager::instance_ = nullptr;

} // namespace ops
