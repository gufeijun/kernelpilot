"""Build and cache CPython extensions for fixed dispatch rules."""

import hashlib
import importlib.util
import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from kpilot.dispatch.rule import ExactRule, RangeRule
from kpilot.env import KPILOT_CXX, KPILOT_HOME
from kpilot.logging import logger

_SOURCE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <array>

static constexpr Py_ssize_t dimensions = __DIMENSIONS__;
static constexpr int no_match = -1;
static constexpr int selection_error = -2;

static int select_rule(const long long* values) {
__RULES__
    return no_match;
}

static bool all_integers(PyObject* const* objects) {
    for (Py_ssize_t i = 0; i < dimensions; ++i) {
        if (!PyLong_CheckExact(objects[i])) return false;
    }
    return true;
}

static int select_objects(PyObject* const* objects) {
    std::array<long long, dimensions> values{};
    for (Py_ssize_t i = 0; i < dimensions; ++i) {
        values[i] = PyLong_AsLongLong(objects[i]);
        if (PyErr_Occurred()) return selection_error;
    }
    return select_rule(values.data());
}

static PyObject* select_values(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != dimensions) {
        PyErr_SetString(PyExc_ValueError, "invalid number of dispatch values");
        return nullptr;
    }
    if (!all_integers(args)) {
        PyErr_SetString(PyExc_TypeError, "dispatch values must be integers");
        return nullptr;
    }
    int index = select_objects(args);
    return index == selection_error ? nullptr : PyLong_FromLong(index);
}

static PyObject* dispatch(PyObject* state, PyObject* const* args,
                          Py_ssize_t nargs, PyObject* kwnames) {
    PyObject* key_fn = PyTuple_GET_ITEM(state, 0);
    PyObject* launchers = PyTuple_GET_ITEM(state, 1);
    PyObject* bind_args = PyTuple_GET_ITEM(state, 2);
    PyObject* fallback = PyTuple_GET_ITEM(state, 3);
    PyObject* values = PyObject_Vectorcall(key_fn, args, nargs, kwnames);
    if (!values) return nullptr;
    Py_ssize_t count = PyObject_Length(values);
    if (count < 0) {
        Py_DECREF(values);
        return nullptr;
    }
    PyObject* sequence = nullptr;
    bool valid = count == dimensions;
    if (valid) {
        sequence = PySequence_Fast(values, "dispatch values must be a sequence");
        if (!sequence) {
            Py_DECREF(values);
            return nullptr;
        }
        valid = PySequence_Fast_GET_SIZE(sequence) == dimensions &&
                all_integers(PySequence_Fast_ITEMS(sequence));
    }
    if (!valid) {
        PyObject* bound = PyObject_CallOneArg(bind_args, values);
        Py_XDECREF(bound);
        Py_XDECREF(sequence);
        Py_DECREF(values);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "invalid dispatch values");
        return nullptr;
    }
    int index = select_objects(PySequence_Fast_ITEMS(sequence));
    Py_DECREF(sequence);
    if (index == selection_error) {
        Py_DECREF(values);
        return nullptr;
    }

    PyObject* launcher;
    if (index == no_match) {
        PyObject* bound = PyObject_CallOneArg(bind_args, values);
        launcher = bound ? PyObject_CallOneArg(fallback, bound) : nullptr;
        Py_XDECREF(bound);
    } else {
        launcher = PyTuple_GET_ITEM(launchers, index);
        Py_INCREF(launcher);
    }
    Py_DECREF(values);
    if (!launcher) return nullptr;
    PyObject* result = PyObject_Vectorcall(launcher, args, nargs, kwnames);
    Py_DECREF(launcher);
    return result;
}

static PyMethodDef dispatch_method = {
    "dispatch", reinterpret_cast<PyCFunction>(dispatch), METH_FASTCALL | METH_KEYWORDS, nullptr
};

static PyObject* bind(PyObject*, PyObject* args) {
    PyObject *key_fn, *launchers, *bind_args, *fallback;
    if (!PyArg_ParseTuple(args, "OOOO", &key_fn, &launchers, &bind_args, &fallback))
        return nullptr;
    if (!PyTuple_Check(launchers) || PyTuple_GET_SIZE(launchers) != __CASE_COUNT__ ||
        !PyCallable_Check(key_fn) || !PyCallable_Check(bind_args) ||
        !PyCallable_Check(fallback)) {
        PyErr_SetString(PyExc_TypeError, "invalid compiled dispatch binding");
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(launchers); ++i) {
        if (!PyCallable_Check(PyTuple_GET_ITEM(launchers, i))) {
            PyErr_SetString(PyExc_TypeError, "launchers must be callable");
            return nullptr;
        }
    }
    return PyCFunction_NewEx(&dispatch_method, args, nullptr);
}

static PyMethodDef methods[] = {
    {"select", reinterpret_cast<PyCFunction>(select_values), METH_FASTCALL, nullptr},
    {"bind", bind, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "__MODULE__", nullptr, -1, methods};
PyMODINIT_FUNC PyInit___MODULE__() { return PyModule_Create(&module); }
"""


def find_compiler():
    if KPILOT_CXX:
        executable = shutil.which(KPILOT_CXX)
        return [str(Path(executable).absolute())] if executable else None
    candidates = [sysconfig.get_config_var("CXX"), "c++", "g++", "clang++", "cl"]
    for candidate in candidates:
        if not candidate:
            continue
        command = shlex.split(candidate, posix=os.name != "nt")
        executable = shutil.which(command[0]) if command else None
        if executable:
            command[0] = str(Path(executable).absolute())
            return command
    return None


def _build_extension(command, source, target):
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        directory = Path(directory)
        cpp = directory / "dispatch.cpp"
        binary = directory / target.name
        cpp.write_text(source, encoding="utf-8")
        include = sysconfig.get_path("include")
        if Path(command[0]).stem.lower() in ("cl", "clang-cl"):
            flags = [
                "/nologo",
                "/LD",
                "/O2",
                "/EHsc",
                "/std:c++17",
                f"/I{include}",
                str(cpp),
                f"/Fe:{binary}",
                "/link",
                f"/LIBPATH:{Path(sys.base_prefix) / 'libs'}",
            ]
        else:
            flags = [
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                f"-I{include}",
                str(cpp),
                "-o",
                str(binary),
            ]
            if sys.platform == "darwin":
                flags.extend(("-undefined", "dynamic_lookup"))
        subprocess.run(
            command + flags, cwd=directory, check=True, capture_output=True, text=True, timeout=60
        )
        cpp.replace(target.with_suffix(".cpp"))
        binary.replace(target)


def _rule_source(names, ordered):
    lines = []
    for index, rules in ordered:
        conditions = []
        for axis, name in enumerate(names):
            rule = rules[name]
            value = f"values[{axis}]"
            if isinstance(rule, ExactRule):
                conditions.append(f"{value} == {rule.value}LL")
            elif isinstance(rule, RangeRule):
                lower = rule.lower + rule.lower_exclusive
                upper = rule.upper - rule.upper_exclusive
                conditions.append(f"({lower}LL <= {value} && {value} <= {upper}LL)")
        if not conditions:
            lines.append(f"    return {index};")
            break
        lines.append(f"    if ({' && '.join(conditions)}) return {index};")
    return "\n".join(lines)


def _load_extension(name, target):
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def load_native_dispatch(names, ordered):
    command = find_compiler()
    if command is None:
        return None
    source = _SOURCE.replace("__DIMENSIONS__", str(len(names)))
    source = source.replace("__CASE_COUNT__", str(len(ordered)))
    source = source.replace("__RULES__", _rule_source(names, ordered))
    identity = (
        source,
        command,
        sys.version,
        sysconfig.get_config_var("EXT_SUFFIX"),
        platform.machine(),
    )
    digest = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
    name = f"_kpilot_dispatch_{digest}"
    if name in sys.modules:
        return sys.modules[name]
    try:
        directory = Path(KPILOT_HOME).expanduser().resolve() / "codegen"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (name + sysconfig.get_config_var("EXT_SUFFIX"))
        if not target.exists():
            _build_extension(command, source.replace("__MODULE__", name), target)
        return _load_extension(name, target)
    except (OSError, ImportError, subprocess.SubprocessError) as error:
        details = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
        logger.warning("[kpilot] native dispatch unavailable; using Python: %s", details)
        return None
