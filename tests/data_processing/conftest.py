"""Test configuration for the data-processing component.

In Fred's repository the tests import `wmdata` from the repository root and tests/conftest.py registers the
`needs_local_data` marker. In the common tree the package sits in src/data_processing/, so this file puts that folder
on sys.path and registers the marker. It changes no test.
"""
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "components", "data_processing")
if os.path.abspath(SRC) not in sys.path:
    sys.path.insert(0, os.path.abspath(SRC))


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_local_data: reads git-ignored local data; skips with a reason when it is absent")
