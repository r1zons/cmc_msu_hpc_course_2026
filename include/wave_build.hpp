#ifndef WAVE_BUILD_HPP
#define WAVE_BUILD_HPP

#include <ostream>

#ifndef WAVE_BUILD_FLAGS
#define WAVE_BUILD_FLAGS "unavailable"
#endif

namespace wave {

inline void write_build_info(std::ostream& out) {
    out << "build_compiler=" << __VERSION__ << '\n'
        << "build_flags=" << WAVE_BUILD_FLAGS << '\n';
}

}  // namespace wave

#endif
