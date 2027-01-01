// Copyright (c) 2027 Tenindra Abeywickrama
// SPDX-License-Identifier: MIT

// Verifies that runtime assertions are active in the stats build preset.

#include <cassert>
#include <csignal>
#include <cstdio>
#include <cstdlib>

#ifdef NDEBUG
#error "NDEBUG must not be defined in the stats build"
#endif

namespace {

void handle_abort(int) {
    std::_Exit(42);
}

}  // namespace

int main() {
    std::signal(SIGABRT, handle_abort);
    assert(false && "stats preset enables assertions");
    std::fprintf(stderr, "error: assertion did not fire\n");
    return 1;
}
