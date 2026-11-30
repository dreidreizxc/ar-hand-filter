"""Run all AR Hand Filter tests.

    python tests/run_tests.py

Exit code 0 = everything passed. Also writes visual artefacts to
tests/output/ (filter contact sheet, synthetic pipeline frames).
"""

from __future__ import annotations

import pathlib
import sys
import time

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests import (  # noqa: E402
    test_filters,
    test_frame_geometry,
    test_gestures,
    test_hud,
    test_portal,
)


def main() -> int:
    total = 0
    started = time.perf_counter()

    for module in (test_filters, test_frame_geometry, test_gestures, test_portal, test_hud):
        print(f"\n=== {module.__name__} ===")
        try:
            total += module.run()
        except Exception as exc:  # a crash in a module counts as failures
            import traceback

            traceback.print_exc()
            total += 1

    print(f"\n{'=' * 46}")
    if total == 0:
        print(f"ALL TESTS PASSED  ({time.perf_counter() - started:.1f}s)")
        return 0
    print(f"{total} TEST(S) FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
