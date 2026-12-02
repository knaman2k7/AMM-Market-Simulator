"""Independent input fixtures and the checkpoint terminal report."""

from collections import defaultdict
from pathlib import Path
from reprlib import Repr

import pytest

from amm_sim.models import CumulativeTotals, PoolState


representation = Repr()
representation.maxother = 240
representation.maxstring = 120
short_repr = representation.repr


@pytest.fixture
def initial_pool() -> PoolState:
    return PoolState(10.0, 20_000.0)


@pytest.fixture
def zero_totals() -> CumulativeTotals:
    return CumulativeTotals(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def pytest_assertrepr_compare(op, left, right):
    if op in {"==", "!=", "<", "<=", ">", ">="}:
        expected = short_repr(right) if op == "==" else f"value {op} {short_repr(right)}"
        return [f"Expected = {expected}", f"got = {short_repr(left)}"]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    across = item.get_closest_marker("across_functions")
    function = item.get_closest_marker("function")
    if across is None and function is None:
        return report

    if report.when != "call" and not report.failed:
        return report

    report.checkpoint_group = None if across else function.args[0]
    if not report.failed:
        return report

    error = call.excinfo.value
    traceback = list(call.excinfo.traceback)
    origin = traceback[-1]
    if (
        isinstance(error, NotImplementedError)
        and str(error).startswith("Implement this function as part of Checkpoint ")
        and Path(origin.path).parent.name == "amm_sim"
    ):
        report.checkpoint_stub = origin.name
        return report

    test_frame = next((entry for entry in reversed(traceback) if entry.path == item.path), None)
    if test_frame is not None:
        report.checkpoint_check = str(test_frame.statement).strip()
        arguments = {
            name: short_repr(value) for name, value in test_frame.locals.items()
            if name.isidentifier()
        }
    else:
        arguments = {name: short_repr(value) for name, value in item.funcargs.items()}
    report.checkpoint_input = ", ".join(f"{name}={value}" for name, value in arguments.items())
    message = str(error)
    expected, separator, actual = message.partition("\n  got = ")
    if expected.startswith("assert Expected = ") and separator:
        report.checkpoint_expected = expected.removeprefix("assert Expected = ")
        report.checkpoint_actual = actual
    else:
        check = getattr(report, "checkpoint_check", "")
        report.checkpoint_expected = (
            check if check.startswith(("assert ", "with pytest.raises("))
            else "Successful test execution"
        )
        report.checkpoint_actual = f"{type(error).__name__}: {message}"
    return report


@pytest.hookimpl(tryfirst=True)
def pytest_report_teststatus(report, config):
    if (
        hasattr(report, "checkpoint_group")
        and report.when == "call"
        and config.getoption("verbose") <= 0
    ):
        stub = getattr(report, "checkpoint_stub", None)
        if stub and config.getoption("tbstyle") == "no":
            category = "not completed" if stub == report.checkpoint_group else "blocked"
            return category, "", ""
        return report.outcome, "", ""


def pytest_terminal_summary(terminalreporter):
    order = {item.nodeid: index for index, item in enumerate(terminalreporter._session.items)}
    cases = sorted(
        (report for reports in terminalreporter.stats.values() for report in reports
         if hasattr(report, "checkpoint_group")),
        key=lambda report: order.get(report.nodeid, len(order)),
    )
    groups = defaultdict(list)
    for report in cases:
        groups[report.checkpoint_group].append(report)

    for function, reports in groups.items():
        if function is None:
            continue
        terminalreporter.write_line(f"\nFunction: {function}")
        if all(getattr(report, "checkpoint_stub", None) == function for report in reports):
            terminalreporter.write_line("Not Completed Yet")
        else:
            _write_cases(terminalreporter, reports)

    if None in groups:
        terminalreporter.write_line("\nAcross function tests:")
        _write_cases(terminalreporter, groups[None])

    if terminalreporter.config.getoption("tbstyle") == "no":
        for outcome in ("failed", "error"):
            for report in terminalreporter.stats.get(outcome, []):
                if not hasattr(report, "checkpoint_group"):
                    terminalreporter.write_line(f"{report.nodeid}: {report.longrepr}")


def _write_cases(terminal, reports):
    for index, report in enumerate(reports, 1):
        name = report.nodeid.rsplit("::", 1)[-1].removeprefix("test_")
        stub = getattr(report, "checkpoint_stub", None)
        if stub:
            status = (
                "Not Completed Yet" if stub == report.checkpoint_group
                else f"BLOCKED ({stub} is not completed)"
            )
        else:
            status = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}.get(
                report.outcome, report.outcome.upper(),
            )
        terminal.write_line(f"Test {index}: {status} ({name})")
        if report.failed and not stub:
            terminal.write_line(f"Input = {{{report.checkpoint_input}}}")
            if getattr(report, "checkpoint_check", None) not in (None, report.checkpoint_expected):
                terminal.write_line(f"Check = {report.checkpoint_check}")
            terminal.write_line(f"Expected = {report.checkpoint_expected}")
            terminal.write_line(f"got = {report.checkpoint_actual}")
            terminal.write_line("")
