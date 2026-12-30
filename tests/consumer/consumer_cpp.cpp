// SPDX-License-Identifier: Apache-2.0
// Out-of-tree C++17 RAII consumer check against installed LocalTune prefix.
#include <localtune/localtune.hpp>

#include <iostream>
#include <stdexcept>
#include <type_traits>

static_assert(!std::is_copy_constructible_v<localtune::Session>);
static_assert(!std::is_copy_assignable_v<localtune::Session>);
static_assert(std::is_move_constructible_v<localtune::Session>);
static_assert(std::is_move_assignable_v<localtune::Session>);

int main() try {
    if (localtune::abi_version() != LOCALTUNE_ABI_VERSION) {
        throw std::runtime_error("ABI mismatch");
    }
    auto caps = localtune::capabilities();
    if (!caps.has_inspect) {
        throw std::runtime_error("inspect capability missing");
    }

    // Move ownership and double-close safety.
    localtune::Session s1;
    localtune::Session s2(std::move(s1));
    if (s1.valid() || !s2.valid()) {
        throw std::runtime_error("move ownership broken");
    }
    if (s2.state() != LT_STATE_NEW) {
        throw std::runtime_error("unexpected initial state");
    }
    s2.cancel();
    if (!s2.is_cancelled() || s2.state() != LT_STATE_CANCELLED) {
        throw std::runtime_error("cancel transition failed");
    }
    s2.close();
    s2.close();  // must be safe no-op

    // Error recovery with typed status.
    bool caught = false;
    try {
        localtune::Session s3;
        (void)s3.inspect_model("nonexistent_model_dir_xyz");
    } catch (const localtune::Error& e) {
        caught = (e.status() == LT_STATUS_INVALID_ARGUMENT && e.exit_code() == 2);
    }
    if (!caught) {
        throw std::runtime_error("expected LT_STATUS_INVALID_ARGUMENT (exit 2) for missing model dir");
    }

    std::cout << "PASS: ConsumerCXX17\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ConsumerCXX17 FAIL: " << e.what() << '\n';
    return 1;
}
