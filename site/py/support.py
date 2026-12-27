"""Runs one cell of code. The build script and the browser both use this file,
so the output printed in the book is the output a reader gets."""
import ast
import linecache
import re
import sqlite3
import traceback

names = {"__name__": "__main__"}
count = 0
database = None


def run(kind, code, tests=""):
    global count
    count += 1
    file = f"<cell {count}>"
    linecache.cache[file] = (len(code), None, [l + "\n" for l in code.split("\n")], file)
    try:
        if kind == "sql":
            run_sql(code)
        elif kind == "task":
            return run_task(compile(code, file, "exec"), tests)
        else:
            exec(compile(code, file, "exec"), names)
        return True
    except BaseException as error:
        print(tidy(error), flush=True)
        return False


class Failed(Exception):
    pass


def run_task(program, tests):
    """Run a reader's answer to a task, and then the tests of this task."""
    space = {"__name__": "__main__"}
    exec(program, space)
    total, number = len(re.findall(r"^(?:test|check)\(", tests, re.M)), 0
    helpers = {f.name: ast.get_source_segment(tests, f) for f in ast.parse(tests).body if isinstance(f, ast.FunctionDef) and f.end_lineno - f.lineno < 11}
    assert total, "This task has no tests."

    def given(call):
        """The call, and above it the values and the small functions that the test puts into it."""
        lines = []
        for n in dict.fromkeys(re.findall(r"[A-Za-z_]\w*", call)):
            if n in helpers:
                lines.append(helpers[n] + "\n")
            elif n in room and n not in space:
                v, text = room[n], show(room[n])
                if getattr(v, "size", 0) > 24:
                    lines.append(f"{n} has the shape {v.shape}")
                elif isinstance(plain(v), (list, tuple)) and len(text) > 200:
                    lines.append(f"{n} is a list with {len(v)} item{'s' * (len(v) != 1)}")
                elif isinstance(plain(v), (int, float, str, list, tuple, dict)) and "<" not in text:
                    lines.append(f"{n} = {text}")
        return "\n".join(lines + [call])

    def value(call):
        nonlocal number
        number += 1
        try:
            return eval(compile(call, "<test>", "eval"), room)
        except Exception as error:
            raise Failed(f"{given(call)}\nstopped with an error.\n{tidy(error)}")

    def test(call, want, near=1e-3):
        got = value(call)
        if not same(got, want, near):
            raise Failed(f"{given(call)}\nshould give  {show(want)}\nbut it gave  {show(got)}")

    def check(call, why):
        if not value(call):
            raise Failed(why)

    room = {**space, "test": test, "check": check}
    try:
        exec(compile(tests, "<test>", "exec"), room)
    except Failed as failed:
        print(f"Test {number} of {total} failed.\n{failed}", flush=True)
        return False
    print("The test has passed." if total == 1 else f"All {total} tests have passed.", flush=True)
    return True


def plain(v):
    return v.tolist() if hasattr(v, "tolist") else v


def same(a, b, near):
    a, b = plain(a), plain(b)
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(same(a[k], b[k], near) for k in b)
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(same(x, y, near) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and float in (type(a), type(b)):
        return a == b or abs(a - b) <= near * max(1, abs(b))
    return a == b and (a is None) == (b is None)


def show(v, top=True):
    v = plain(v)
    if isinstance(v, bool) or v is None or isinstance(v, str):
        text = repr(v)
    elif isinstance(v, float):
        text = f"{v:.4g}"
    elif isinstance(v, (list, tuple)):
        text = "[" + ", ".join(show(x, False) for x in v) + "]"
    elif isinstance(v, dict):
        text = "{" + ", ".join(f"{k!r}: {show(x, False)}" for k, x in v.items()) + "}"
    else:
        text = str(v)
    return text[:297] + "..." if top and len(text) > 300 else text


def tidy(error):
    tb = error.__traceback__
    while tb and not tb.tb_frame.f_code.co_filename.startswith("<cell"):
        tb = tb.tb_next
    text = "".join(traceback.format_exception(type(error), error, tb)).strip()
    return re.sub(r'File "<cell \d+>"', 'File "example.py"', text)


def run_sql(code):
    global database
    if database is None:
        database = sqlite3.connect(":memory:")
    part = ""
    for line in code.split("\n"):
        part += line + "\n"
        if sqlite3.complete_statement(part):
            result = database.execute(part)
            if result.description:
                head, rows = [c[0] for c in result.description], result.fetchall()
                if head[2:] == ["notused", "detail"]:  # EXPLAIN QUERY PLAN, where only the last column tells a reader something
                    head, rows = head[3:], [r[3:] for r in rows]
                print(table(head, rows))
            part = ""
    database.commit()


def table(head, rows):
    cells = [list(map(str, head))] + [["NULL" if v is None else str(v) for v in r] for r in rows]
    wide = [max(len(r[i]) for r in cells) for i in range(len(head))]
    number = [all(isinstance(r[i], (int, float)) or r[i] is None for r in rows) and rows for i in range(len(head))]
    line = lambda r: "  ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(r, wide, number)).rstrip()
    return "\n".join([line(cells[0]), "  ".join("-" * w for w in wide)] + [line(r) for r in cells[1:]]
                     + ([] if rows else ["(no rows)"]))
