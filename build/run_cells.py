"""Runs the code cells of one chapter and returns what they print.

Reads a JSON list of {"kind": "py" | "sql" | "trace", "code": ...} from standard
input and writes a JSON list of results. The build script calls this file."""
import contextlib
import io
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "site", "py"))
import support


def show(v):
    if type(v).__module__ == "__main__" and hasattr(v, "__dict__") and type(v).__repr__ is object.__repr__:
        return f"{type(v).__name__}({', '.join(f'{k}={show(x)}' for k, x in vars(v).items())})"
    try:
        s = repr(v)
    except Exception:
        s = f"a new {type(v).__name__}"
    return s if len(s) <= 80 else s[:77] + "..."


def trace(code, first=1, limit=400):
    steps, out = [], io.StringIO()
    started = first == 1
    skip = (types.ModuleType, types.FunctionType, type, types.BuiltinFunctionType)

    def snap(frame, line, back=None):
        frames = []
        while frame:
            if frame.f_code.co_filename == "<trace>" and frame.f_code.co_name != "<genexpr>":
                seen = [[k, show(v)] for k, v in list(frame.f_locals.items()) if not k.startswith("_") and not isinstance(v, skip)]
                name = frame.f_code.co_name
                frames.append(["" if name == "<module>" else name, seen])
            frame = frame.f_back
        steps.append([line, frames[::-1], len(out.getvalue())] + ([back] if back is not None else []))

    def watch(frame, event, arg):
        nonlocal started
        if event == "line" and frame.f_code.co_name == "<module>" and frame.f_lineno >= first:
            started = True
        if not started:
            return watch
        if frame.f_code.co_filename != "<trace>" or frame.f_code.co_name == "<genexpr>" or len(steps) > limit:
            return None
        if event == "line":
            snap(frame, frame.f_lineno)
        elif event == "return" and frame.f_code.co_name != "<module>":
            snap(frame, frame.f_lineno, show(arg))
        return watch

    space = {"__name__": "__main__"}
    program = compile(code, "<trace>", "exec")
    with contextlib.redirect_stdout(out):
        sys.settrace(watch)
        try:
            exec(program, space)
        finally:
            sys.settrace(None)
    assert len(steps) <= limit, "this trace is too long"
    last = [[k, show(v)] for k, v in space.items() if not k.startswith("_") and not isinstance(v, skip)]
    steps.append([0, [["", last]], len(out.getvalue())])
    return {"steps": steps, "out": out.getvalue()}


results = []
for cell in json.load(sys.stdin):
    if cell["kind"] == "trace":
        results.append(trace(cell["code"], cell.get("first", 1)))
        continue
    screen = io.StringIO()
    with contextlib.redirect_stdout(screen):
        ok = support.run(cell["kind"], cell["code"])
    results.append({"ok": ok, "out": screen.getvalue().rstrip("\n")})
json.dump(results, sys.stdout)
