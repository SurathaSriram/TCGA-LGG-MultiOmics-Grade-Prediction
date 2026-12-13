from pathlib import Path

SPLIT_REL = Path("data/splits/tcga_lgg_data_splits.csv")
PREPROCESSED_REL = Path("data/preprocessed")
MOGONET_RESULTS_REL = Path("results/mogonet")


def find_project_root(override=None):
    if override is not None:
        candidates = [Path(override).expanduser().resolve()]
    else:
        here = Path.cwd().resolve()
        candidates = [here, *here.parents]
    for candidate in candidates:
        if ((candidate / SPLIT_REL).is_file()
                and (candidate / PREPROCESSED_REL).is_dir()):
            return candidate
    raise FileNotFoundError("Open an active notebook from inside Project or set MOGONET_PROJECT_DIR.")
