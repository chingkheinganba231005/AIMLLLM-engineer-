"""Runs one cell of code. The build script and the browser both use this file,
so the output printed in the book is the output a reader gets."""
import linecache
import re
import sqlite3
import traceback

names = {"__name__": "__main__"}
count = 0
database = None


def run(kind, code):
    global count
    count += 1
    file = f"<cell {count}>"
    linecache.cache[file] = (len(code), None, [l + "\n" for l in code.split("\n")], file)
    try:
        if kind == "sql":
            run_sql(code)
        else:
            exec(compile(code, file, "exec"), names)
        return True
    except BaseException as error:
        print(tidy(error), flush=True)
        return False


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
