# Data, bundled so the course works offline

- **magic_telescope.csv.gz**: MAGIC Gamma Telescope, R. Bock (2004), UCI Machine Learning Repository, https://doi.org/10.24432/C52C8B, licensed CC BY 4.0. 19,020 simulated events, 10 features and a class (`gamma` or `hadron`). Unchanged apart from column names and file format. Taken from the copy in the R package `evtree`.
- **tinyshakespeare.txt**: about 1.1 MB of Shakespeare's plays (public domain), as compiled by Andrej Karpathy in https://github.com/karpathy/char-rnn.

The digit images come with scikit-learn. All other data is simulated in the notebooks.

- `tinygpt.py`, `tinygpt.pt`: a character-level transformer (1.3 million parameters) trained on `tinyshakespeare.txt` for this course. Running `python tinygpt.py` trains it again. Used in Lessons 16 and 17.
