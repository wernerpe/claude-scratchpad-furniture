"""Tiny undefined-global checker (no pyflakes on this box): `.venv/bin/python lint.py file.py ...`.
Lists names that functions/module code load as globals but the module never defines, imports or gets from builtins."""
import ast, builtins, sys


def undefined(path):
    tree = ast.parse(open(path).read(), path)
    defined = set(dir(builtins)) | {"__file__", "__name__"}
    for nd in ast.walk(tree):
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): defined.add(nd.name)
        elif isinstance(nd, (ast.Import, ast.ImportFrom)):
            defined |= {(a.asname or a.name).split(".")[0] for a in nd.names}
        elif isinstance(nd, ast.Name) and isinstance(nd.ctx, (ast.Store, ast.Del)): defined.add(nd.id)
        elif isinstance(nd, ast.arg): defined.add(nd.arg)
        elif isinstance(nd, ast.ExceptHandler) and nd.name: defined.add(nd.name)
    return sorted({(nd.id, nd.lineno) for nd in ast.walk(tree)
                   if isinstance(nd, ast.Name) and isinstance(nd.ctx, ast.Load) and nd.id not in defined})


if __name__ == "__main__":
    for p in sys.argv[1:]:
        for name, line in undefined(p): print(f"{p}:{line}: undefined name {name!r}")
