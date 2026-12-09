#!/usr/bin/env python3
"""The manifest of com.yacoda.fmi-ls-onnx names each input and output of the graph once, with the
value reference of its variable; a parameter that depends on other parameters is a
calculatedParameter with a <Value>.

Usage: test_manifest.py <lacemodelica_exe> <ModelDescriptionAttributes.bmo> <ParameterBindings.bmo>
       <DelayCall.bmo> <Assert.bmo>
"""

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import onnx

LAYER = "extra/com.yacoda.fmi-ls-onnx"


def translate(exe, test_file):
    """Model variables by name, the manifest and the graph of a test file."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([exe, test_file, "--output-dir", folder], check=True, capture_output=True)
        root = ET.parse(Path(folder) / "modelDescription.xml").getroot()
        manifest = ET.parse(Path(folder) / LAYER / "fmi-ls-manifest.xml").getroot()
        graph = onnx.load(str(Path(folder) / LAYER / "model.onnx")).graph
    return {v.get("name"): v for v in root.find("ModelVariables")}, manifest, graph


def check_complete(manifest, graph):
    """Every input and output of the graph is named exactly once."""
    inputs = [e.get("tensor") for e in manifest.find("Inputs")]
    named = [e.get("tensor") for e in manifest.find("Outputs")]
    for delay in manifest.findall("Inputs/Delay"):
        named += [delay.get("expression"), delay.get("delayTime")]
    assert sorted(inputs) == sorted(i.name for i in graph.input), inputs
    assert sorted(named) == sorted(o.name for o in graph.output), named


def main():
    exe, attributes, bindings, delay, assertion = sys.argv[1:6]
    ns = "{http://fmi-standard.org/fmi-ls-manifest}"

    variables, manifest, graph = translate(exe, attributes)
    assert manifest.get(ns + "fmi-ls-name") == "com.yacoda.fmi-ls-onnx"
    assert manifest.get(ns + "fmi-ls-version") == "0.2.0"
    check_complete(manifest, graph)
    vr = {name: v.get("valueReference") for name, v in variables.items()}
    bound = {e.get("tensor"): e.get("valueReference") for e in manifest.findall("Inputs/Variable")}
    # an input is its variable; time is no variable
    assert bound["x"] == vr["x"] and bound["der(x)"] == vr["der(x)"]
    assert [e.get("tensor") for e in manifest.findall("Inputs/Time")] == ["time"]
    assert "time" not in bound
    # an attribute given by an expression names its variable, not the position of an input
    outputs = {(e.tag, e.get("valueReference")) for e in manifest.find("Outputs")}
    assert ("Nominal", vr["y"]) in outputs
    assert ("Min", vr["x"]) in outputs
    assert ("Start", vr["e"]) in outputs
    assert manifest.findall("Outputs/Residual") and manifest.findall("Outputs/InitialResidual")

    # a parameter bound to an expression of parameters
    variables, manifest, graph = translate(exe, bindings)
    check_complete(manifest, graph)
    calculated = [n for n, v in variables.items() if v.get("causality") == "calculatedParameter"]
    assert calculated, "ParameterBindings has parameters that depend on parameters"
    values = {e.get("valueReference") for e in manifest.findall("Outputs/Value")}
    assert values == {variables[n].get("valueReference") for n in calculated}
    for name, v in variables.items():
        assert not (v.get("causality") == "parameter" and v.get("initial") == "calculated"), name

    # a delay input names its two outputs
    variables, manifest, graph = translate(exe, delay)
    check_complete(manifest, graph)
    delays = manifest.findall("Inputs/Delay")
    assert len(delays) == 1
    assert delays[0].get("expression") == "delay_expr[0]"
    assert delays[0].get("delayTime") == "delay_time[0]"

    # an assertion output
    variables, manifest, graph = translate(exe, assertion)
    check_complete(manifest, graph)
    assert manifest.findall("Outputs/Assertion")

    print("PASS")


if __name__ == "__main__":
    main()
