import json
import io
import sys
import contextlib
import numpy as np

def run_notebook(nb_path):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    global_scope = {}
    
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()
            
            try:
                with contextlib.redirect_stdout(stdout_capture), contextlib.redirect_stderr(stderr_capture):
                    exec(code, global_scope)
                out_str = stdout_capture.getvalue()
                err_str = stderr_capture.getvalue()
                
                cell["outputs"] = []
                if out_str:
                    cell["outputs"].append({
                        "output_type": "stream",
                        "name": "stdout",
                        "text": out_str.splitlines(keepends=True)
                    })
                if err_str:
                    cell["outputs"].append({
                        "output_type": "stream",
                        "name": "stderr",
                        "text": err_str.splitlines(keepends=True)
                    })
                cell["execution_count"] = idx + 1
                print(f"Cell {idx+1} executed successfully:\n{out_str.strip()}")
            except Exception as e:
                print(f"Error in Cell {idx+1}: {e}")
                raise e

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"\n[SUCCESS] Executed and updated {nb_path} with live outputs!")

if __name__ == "__main__":
    run_notebook("course_materials/stage_08_deep_representations_transformers/notebooks/lab_08_deep_representations_transformers.ipynb")
