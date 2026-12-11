"""Run the unittest suite and write a JUnit XML report (reports/junit_unittest.xml).

unittest has no built-in XML report (pytest has --junitxml), so this small runner
records each test's status and duration and writes them in the same JUnit format,
which lets the dashboard read both frameworks the same way.

Usage:
    python run_unittest.py
Exit code is 0 if every test passes, 1 otherwise (so CI fails on a failing test).
"""

import sys
import time
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

START_DIR = "tests_unittest"
REPORT = Path("reports/junit_unittest.xml")


class JUnitResult(unittest.TextTestResult):
    """TextTestResult that also keeps one record per test for the XML report."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self._current = None

    def startTest(self, test):
        super().startTest(test)
        self._current = test
        self._t0 = time.perf_counter()
        self._status, self._message = "passed", ""

    def stopTest(self, test):
        super().stopTest(test)
        self._append(test, self._status, self._message, time.perf_counter() - self._t0)
        self._current = None

    def _set(self, test, status, message):
        if test is self._current:
            if self._status in ("passed", "skipped"):   # keep the first failure
                self._status, self._message = status, message
        else:                                            # e.g. an error in setUpModule
            self._append(test, status, message, 0.0)

    def _append(self, test, status, message, duration):
        classname, _, name = test.id().rpartition(".")
        self.records.append({"classname": classname, "name": name, "status": status,
                             "message": message, "time": duration})

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._set(test, "failure", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self._set(test, "error", self._exc_info_to_string(err, test))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:                              # a failing subTest fails its parent test
            kind = "failure" if issubclass(err[0], test.failureException) else "error"
            self._set(test, kind, f"{subtest}\n{self._exc_info_to_string(err, test)}")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._set(test, "skipped", reason)


def write_junit(records, total_time, path):
    count = lambda s: sum(r["status"] == s for r in records)  # noqa: E731
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", {
        "name": "unittest", "tests": str(len(records)),
        "failures": str(count("failure")), "errors": str(count("error")),
        "skipped": str(count("skipped")), "time": f"{total_time:.3f}",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    for r in records:
        case = ET.SubElement(suite, "testcase", {
            "classname": r["classname"], "name": r["name"], "time": f"{r['time']:.3f}"})
        if r["status"] != "passed":
            child = ET.SubElement(case, r["status"], {"message": r["message"].splitlines()[-1][:200]
                                                      if r["message"] else ""})
            child.text = r["message"]
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suites).write(path, encoding="utf-8", xml_declaration=True)


def main() -> int:
    suite = unittest.defaultTestLoader.discover(START_DIR, top_level_dir=".")
    t0 = time.perf_counter()        # like unittest's own "Ran N tests in X s": excludes discovery/imports
    runner = unittest.TextTestRunner(verbosity=2, resultclass=JUnitResult)
    result = runner.run(suite)
    total = time.perf_counter() - t0

    write_junit(result.records, total, REPORT)
    print(f"JUnit report written to {REPORT}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
