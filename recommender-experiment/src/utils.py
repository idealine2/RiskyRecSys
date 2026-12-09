from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent # file → src → project root

def res_path(relative_path: str | Path) -> Path:
    return (PROJECT_ROOT / relative_path).resolve()