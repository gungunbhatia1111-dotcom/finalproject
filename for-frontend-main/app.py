from pathlib import Path
import runpy
import sys


PROJECT_APP = (
    Path(__file__).resolve().parent
    / "for-frontend-main"
    / "college project"
    / "student_recog-main"
    / "app.py"
)


if not PROJECT_APP.exists():
    raise FileNotFoundError(f"Could not find project app at: {PROJECT_APP}")


sys.path.insert(0, str(PROJECT_APP.parent))
runpy.run_path(str(PROJECT_APP), run_name="__main__")
