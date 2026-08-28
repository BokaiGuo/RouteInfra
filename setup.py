# SPDX-License-Identifier: Apache-2.0
"""Compatibility shim for build frontends that still invoke setup.py."""
from setuptools import setup
setup(pyproject=True)
