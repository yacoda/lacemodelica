#!/usr/bin/env python3
"""A parameter that a bound of a range subscript or a size of fill() reads is a structural parameter, and a constant of the graph.

Usage: test_structural_parameters.py <lacemodelica_exe> <test file>
"""

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx


def main():
    exe, test_file = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([exe, test_file, "--output-dir", folder], check=True)
        root = ET.parse(Path(folder) / "modelDescription.xml").getroot()
        graph = onnx.load(str(Path(folder) / "extra/org.lacemodelica.ls-onnx-serialization/model.onnx")).graph

    variables = {v.get("name"): v for v in root.find("ModelVariables")}
    inputs = [i.name for i in graph.input]
    constants = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}

    # n is a bound of ranges
    assert variables["n"].get("causality") == "structuralParameter"
    assert variables["n"].get("variability") == "fixed"
    assert variables["n"].get("start") == "3"
    assert "n" not in inputs
    assert constants["n"] == 3

    # m is a size of fill()
    assert variables["m"].get("causality") == "structuralParameter"
    assert "m" not in inputs
    assert constants["m"] == 3

    # gain is not
    assert variables["gain"].get("causality") == "parameter"
    assert variables["gain"].get("variability") == "tunable"
    assert "gain" in inputs

    print("OK")


if __name__ == "__main__":
    main()
