"""Check an unpacked wheel using python -S tests/verify_wheel.py <install-root>."""

import ast
from importlib import metadata
from pathlib import Path
import sys

import pricer


def verify(root: Path) -> None:
    package = root / "pricer"
    assert Path(pricer.__file__).resolve().parent == package
    assert Path(pricer._native.__file__).resolve().parent == package
    distribution = metadata.distribution("pricer")
    assert Path(distribution.locate_file("")).resolve() == root
    assert distribution.version == "0.2.0"
    assert (package / "py.typed").is_file()

    stub = ast.parse((package / "_native.pyi").read_text(encoding="utf-8"))
    definitions = {
        node.name for node in stub.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    definitions.update(
        node.target.id for node in stub.body if isinstance(node, ast.AnnAssign)
    )
    missing = set(pricer.__all__) - definitions
    assert not missing, missing

    for node in stub.body:
        if not isinstance(node, ast.ClassDef):
            continue

        exposed = vars(getattr(pricer, node.name))
        public = {key for key in exposed if not key.startswith("_")}
        members = {
            item.name for item in node.body if isinstance(item, ast.FunctionDef)
        }
        members.update(
            item.targets[0].id for item in node.body if isinstance(item, ast.Assign)
        )
        assert public <= members, (node.name, public - members)

    print(f"Verified pricer {distribution.version} and {len(definitions)} stub exports")


if __name__ == "__main__":
    verify(root=Path(sys.argv[1]).resolve())
