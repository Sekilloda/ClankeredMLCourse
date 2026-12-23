# Lessons

Rebuilt course, following [GOALS.md](../GOALS.md). So far: a NumPy warm-up, lesson 1 and lesson 2.

```bash
pip install numpy matplotlib scikit-learn jupyterlab
jupyter lab lessons/01_fit_predict_check/lesson.ipynb
```

Work in `lesson.ipynb`. `lesson_solved.ipynb` has the tasks filled in and all outputs shown.

To change a lesson, edit `lesson.src`, not the notebooks, then rebuild. **Rebuilding overwrites `lesson.ipynb`, including your answers**, so work in a copy if you plan to do both. The rebuild also needs `nbclient` and `ipykernel`.

```bash
python tools/build_lesson.py lessons/01_fit_predict_check
```

The rebuild runs the lesson from a clean start, plants mistakes in the solutions to confirm the checks catch them, and tests the text's claims for ten random seeds.
