"""Validate the CAD-GNN environment. Usage: python scripts/check_environment.py"""

from __future__ import annotations

import sys

from rich.console import Console
from rich.table import Table

from cad_gnn.utils.environment import package_versions, run_all_checks


def main() -> int:
    console = Console()
    results = run_all_checks()

    table = Table(title="CAD-GNN environment validation")
    table.add_column("#", justify="right")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    for i, r in enumerate(results, 1):
        status = "[green]PASS[/]" if r.passed else "[red]FAIL[/]"
        table.add_row(str(i), r.name, status, r.detail)
    console.print(table)

    versions = Table(title="Package versions")
    versions.add_column("Distribution")
    versions.add_column("Version")
    for dist, ver in package_versions().items():
        versions.add_row(dist, ver)
    console.print(versions)

    failed = [r for r in results if not r.passed and r.critical]
    if failed:
        console.print(f"[red]{len(failed)} critical check(s) failed.[/]")
        return 1
    console.print(f"[green]All {len(results)} checks passed.[/]")
    return 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
