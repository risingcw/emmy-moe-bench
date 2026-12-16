#include "pager.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef USE_CUDA
std::vector<uint64_t> gpu_coverage(const std::vector<uint16_t>& positions, unsigned n);
#endif

// Input is one layer in checkpoint coordinates, followed by a physical order.
// Compute all budgets on the same stream. The Python driver combines layers.
int main() try {
    unsigned n, k;
    size_t steps;
    if (!(std::cin >> n >> k >> steps) || !n || n > MAX_EXPERTS || !k ||
        k > n || !steps || steps > 16'777'216 / k)
        throw std::runtime_error("invalid shape (max 256 experts and 2^24 picks)");

    std::vector<uint16_t> position(n, static_cast<uint16_t>(n));
    for (unsigned rank = 0; rank < n; ++rank) {
        unsigned id;
        if (!(std::cin >> id) || id >= n || position[id] != n)
            throw std::runtime_error("order must be a permutation");
        position[id] = static_cast<uint16_t>(rank);
    }
    std::vector<uint16_t> trace(steps * k);
    for (auto& physical : trace) {
        unsigned id;
        if (!(std::cin >> id) || id >= n)
            throw std::runtime_error("truncated trace or out-of-range pick");
        physical = position[id];
    }
    std::cin >> std::ws;
    if (!std::cin.eof())
        throw std::runtime_error("trailing input");
#ifdef USE_CUDA
    const auto prefix = gpu_coverage(trace, n);
#endif
    for (unsigned b = 1; b <= n; ++b) {
        counts row{};
        if (replay_pages(trace.data(), steps, n, k, b, &row) != 0)
            throw std::runtime_error("invalid trace, check for duplicate picks");
        if (row.resident + row.slot_hits + row.copies + row.direct != trace.size())
            throw std::runtime_error("missing picks");
#ifdef USE_CUDA
        const auto fixed = b == n ? n : (b > k ? b - k : 0);
        if (prefix.at(fixed) != row.resident)
            throw std::runtime_error("CUDA coverage disagrees with C replay");
#endif
        std::cout << b << ' ' << row.resident << ' ' << row.slot_hits << ' '
                  << row.copies << ' ' << row.direct << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
}
