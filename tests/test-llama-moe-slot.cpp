// Unit tests for the pure-logic guards used by src/llama-moe-slot.cpp.
//
// readv_span / read_expert_directv are private implementation details and are
// not exported. The helpers below mirror the exact production predicates; each
// one points at the source lines it mirrors so reviewers can diff them by hand.
// Do not expose internals from src/ just to make this test link.

#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// mirror of src/llama-moe-slot.cpp:67-78
template <typename Offset>
bool offset_fits(size_t value) {
    static_assert(std::numeric_limits<Offset>::is_integer,
                  "file offset type must be an integer");
    constexpr int offset_digits = std::numeric_limits<Offset>::digits;
    constexpr int size_digits   = std::numeric_limits<size_t>::digits;
    if constexpr (offset_digits >= size_digits) {
        return true;
    }
    return value <= static_cast<size_t>(std::numeric_limits<Offset>::max());
}

// mirror of src/llama-moe-slot.cpp:1514-1527
// total == 0 reads nothing, so no offset check is performed. Otherwise the
// last byte (offset + total - 1) must fit the OS offset type.
bool last_byte_fits(size_t offset, size_t total, size_t os_max) {
    if (total == 0) {
        return true;
    }
    if (offset > os_max) {
        return false;
    }
    if (total > std::numeric_limits<size_t>::max() - offset) {
        return false;
    }
    const size_t end = offset + total;
    return end - 1 <= os_max;
}

// mirror of src/llama-moe-slot.cpp:1599-1600
bool needs_chunk(size_t total, size_t max_chunk) {
    return total > max_chunk;
}

// mirror of src/llama-moe-slot.cpp:53-65
struct dummy_scratch_guard {
    bool & in_flight;
    bool active = false;

    explicit dummy_scratch_guard(bool & flag) : in_flight(flag) {}
    dummy_scratch_guard(const dummy_scratch_guard &) = delete;
    dummy_scratch_guard & operator=(const dummy_scratch_guard &) = delete;

    void acquire() {
        if (in_flight) {
            throw std::runtime_error("MoE dummy scratch reentrancy detected");
        }
        in_flight = true;
        active = true;
    }

    ~dummy_scratch_guard() {
        if (active) {
            in_flight = false;
        }
    }
};

// mirror of src/llama-moe-slot.cpp:1714-1719
size_t checked_dummy_size(size_t n, size_t max_exp) {
    if (max_exp != 0 &&
        n > std::numeric_limits<size_t>::max() / max_exp) {
        throw std::runtime_error("MoE dummy scratch size overflow");
    }
    return n * max_exp;
}

// mirror of src/llama-moe-slot.cpp:1517-1523
size_t checked_add_offset(size_t offset, size_t total) {
    if (total > std::numeric_limits<size_t>::max() - offset) {
        throw std::runtime_error("MoE file range overflow");
    }
    return offset + total;
}

// mirror of src/llama-moe-slot.cpp:1690-1694
size_t checked_expert_offset(size_t base, size_t expert, size_t stride) {
    if (stride != 0 &&
        expert > (std::numeric_limits<size_t>::max() - base) / stride) {
        throw std::runtime_error("MoE expert offset overflow");
    }
    return base + expert * stride;
}

// mirror of src/llama-moe-slot.cpp:1747-1750
size_t checked_slot_offset(size_t slot, size_t len) {
    if (len != 0 &&
        slot > std::numeric_limits<size_t>::max() / len) {
        throw std::runtime_error("MoE slot offset overflow");
    }
    return slot * len;
}

template <typename F>
bool throws_runtime_error(F && fn) {
    try {
        fn();
    } catch (const std::runtime_error &) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

} // namespace

int main() {
    testing t;

    t.test("offset_fits<off_t>", [](testing & t) {
        const size_t off_max = static_cast<size_t>(std::numeric_limits<off_t>::max());

        t.assert_true("0 fits", offset_fits<off_t>(0));
        t.assert_true("off_t max fits", offset_fits<off_t>(off_max));

        if (off_max < std::numeric_limits<size_t>::max()) {
            t.assert_true("off_t max + 1 rejected",
                          !offset_fits<off_t>(off_max + 1));
            t.assert_true("size_t max rejected when wider than off_t",
                          !offset_fits<off_t>(std::numeric_limits<size_t>::max()));
        }
    });

    t.test("end-exclusive offset", [](testing & t) {
        if (sizeof(size_t) < sizeof(std::int64_t)) {
            t.assert_true("64-bit offset cases require 64-bit size_t", true);
            return;
        }

        const size_t os_max = static_cast<size_t>(std::numeric_limits<std::int64_t>::max());

        // Case 1: offset=0, total=off_t_max -> last byte = off_t_max - 1.
        t.assert_true("case 1", last_byte_fits(0, os_max, os_max));

        // Case 2: offset=1, total=off_t_max -> last byte = off_t_max.
        t.assert_true("case 2", last_byte_fits(1, os_max, os_max));

        // Case 3: total=0 -> no offset check, regardless of offset.
        t.assert_true("case 3",
                      last_byte_fits(std::numeric_limits<size_t>::max(), 0, os_max));

        // Case 4: offset=0, total=off_t_max + 1 -> last byte = off_t_max,
        // valid but requires chunking because total == SSIZE_MAX + 1.
        t.assert_true("case 4 last byte",
                      last_byte_fits(0, os_max + 1, os_max));
        t.assert_true("case 4 requires chunking",
                      needs_chunk(os_max + 1, os_max));
        t.assert_true("case 4 no chunk at SSIZE_MAX",
                      !needs_chunk(os_max, os_max));

        // Negative controls.
        t.assert_true("offset 1 + off_t_max + 1 exceeds",
                      !last_byte_fits(1, os_max + 1, os_max));
        t.assert_true("offset off_t_max + 2 exceeds",
                      !last_byte_fits(os_max, 2, os_max));
    });

    t.test("dummy_scratch_guard", [](testing & t) {
        bool flag = false;

        {
            dummy_scratch_guard g(flag);
            g.acquire();
            t.assert_true("acquired flag set", flag);

            bool thrown = false;
            std::string message;
            try {
                dummy_scratch_guard g2(flag);
                g2.acquire();
            } catch (const std::runtime_error & e) {
                thrown = true;
                message = e.what();
            }

            t.assert_true("nested acquire throws", thrown);
            t.assert_true("message mentions reentrancy",
                          message.find("reentrancy") != std::string::npos);
            t.assert_true("outer flag still set", flag);
        }

        t.assert_true("destructor released flag", !flag);

        bool unwind_flag = false;
        try {
            dummy_scratch_guard g(unwind_flag);
            g.acquire();
            throw std::runtime_error("simulated unwind");
        } catch (const std::runtime_error &) {
        }
        t.assert_true("destructor released flag during unwind", !unwind_flag);
    });

    t.test("overflow guards", [](testing & t) {
        const size_t max = std::numeric_limits<size_t>::max();

        t.assert_true("n * max_exp overflow throws",
                      throws_runtime_error([&] { checked_dummy_size(2, max / 2 + 1); }));
        t.assert_true("n * max_exp normal",
                      checked_dummy_size(4, 8) == 32);

        t.assert_true("offset + total overflow throws",
                      throws_runtime_error([&] { checked_add_offset(max, 1); }));
        t.assert_true("offset + total normal",
                      checked_add_offset(max - 1, 1) == max);

        t.assert_true("base + expert * stride overflow throws",
                      throws_runtime_error([&] {
                          checked_expert_offset(1, (max - 1) / 2 + 1, 2);
                      }));
        t.assert_true("base + expert * stride normal",
                      checked_expert_offset(10, 3, 7) == 31);

        t.assert_true("slot * len overflow throws",
                      throws_runtime_error([&] { checked_slot_offset(2, max / 2 + 1); }));
        t.assert_true("slot * len normal",
                      checked_slot_offset(4, 5) == 20);
    });

    return t.summary();
}
