#pragma once
// Console encoding for the Windows front ends.
//
// A zh-CN console defaults to code page 936 (GBK). The engine prints UTF-8, so the middle dot
// in "InferVK 0.4.6 "Etna" · banked · F1 · ash 684532c" arrives as the two bytes C2 B7 and the
// console renders them as one GBK character: 路. Nothing is wrong with the bytes (a redirect to
// a file shows the correct text); the console is reading them with the wrong table.
//
// Switch the console to UTF-8 for the lifetime of the process and put the previous code page
// back on exit, so the user's shell is not left in 65001. Only done when stdout really is a
// console: with a pipe or a file the bytes are already correct and the console belongs to
// whoever is reading it.
#include <cstdio>

#ifdef _WIN32
#include <cstdlib>
#include <io.h>
#include <windows.h>

namespace ofc {

namespace detail {
inline UINT g_prevConsoleCP = 0;  // read by the atexit hook: atexit takes a plain function pointer
}

inline void enableUtf8Console() {
    static bool done = false;
    if (done) return;
    done = true;
    if (_isatty(_fileno(stdout)) == 0) return;
    const UINT prev = GetConsoleOutputCP();
    if (prev == CP_UTF8 || prev == 0) return;
    if (SetConsoleOutputCP(CP_UTF8)) {
        detail::g_prevConsoleCP = prev;
        std::atexit([] { SetConsoleOutputCP(detail::g_prevConsoleCP); });
    }
}
}  // namespace ofc

#else

namespace ofc {
inline void enableUtf8Console() {}
}  // namespace ofc

#endif
