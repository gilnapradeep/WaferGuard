
import pickle
import pandas as pd

from src.config import DATASET_PATH


class WaferGuardUnpickler(pickle.Unpickler):
    """
    Handles legacy Pandas module paths
    found in older WM-811K pickle files.
    """

    def find_class(self, module, name):

        # Map old Pandas indexes module to its
        # modern module location.
        if module.startswith("pandas.indexes"):
            module = module.replace(
                "pandas.indexes",
                "pandas.core.indexes",
                1
            )

        return super().find_class(module, name)


def load_dataset(path=DATASET_PATH):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place LSWMD.pkl inside data/raw/"
        )

    print("Loading WM-811K dataset...")
    print("Checking legacy Pandas compatibility...")

    try:
        with open(path, "rb") as file:
            df = WaferGuardUnpickler(
                file,
                encoding="latin1"
            ).load()

    except Exception as error:
        raise RuntimeError(
            f"Unable to load WM-811K dataset: {error}"
        ) from error

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame, "
            f"but received {type(df)}"
        )

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nDataset columns:")
    print(df.columns.tolist())

    return df


if __name__ == "__main__":

    df = load_dataset()

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset information:")
    df.info()
