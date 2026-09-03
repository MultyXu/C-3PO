#!/usr/bin/env python3

import setuptools
import runpy

runpy.run_module(
    "c3po.train",
    run_name="__main__",
)
