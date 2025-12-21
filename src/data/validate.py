from typing import List
import pandas as pd

from utils.config import load_yaml
from utils.logger import setup_logger

logger = setup_logger(__name__)


class DataValidator:
    def __init__(
        self,
        expected_columns: List[str],
        target_column: str,
        min_rows: int,
        max_missing_ratio: float,
    ):
        self.expected_columns = expected_columns
        self.target_column = target_column
        self.min_rows = min_rows
        self.max_missing_ratio = max_missing_ratio

    def validate(self, df: pd.DataFrame) -> None:
        """
        Validate dataset schema and quality.
        Raises ValueError if validation fails.
        """
        errors = []

        # Row count
        if len(df) < self.min_rows:
            errors.append(f"Dataset too small: {len(df)} rows")

        # Columns
        missing = set(self.expected_columns) - set(df.columns)
        if missing:
            errors.append(f"Missing columns: {missing}")

        # Target
        if self.target_column not in df.columns:
            errors.append(f"Target column '{self.target_column}' not found")

        # Missing values
        missing_ratio = df.isnull().mean()
        bad_cols = missing_ratio[missing_ratio > self.max_missing_ratio]
        if not bad_cols.empty:
            errors.append(
                f"Columns exceed missing ratio: {bad_cols.to_dict()}"
            )

        # Fail if any error
        if errors:
            for err in errors:
                logger.error(err)
            raise ValueError("Data validation failed")

        logger.info("Data validation passed")


def run_validation() -> None:
    config = load_yaml("configs/data.yaml")

    raw_path = config["paths"]["raw"]
    sep = config["dataset"]["separator"]

    df = pd.read_csv(raw_path, sep=sep)

    validator = DataValidator(
        expected_columns=config["validation"]["expected_columns"],
        target_column=config["validation"]["target_column"],
        min_rows=config["validation"]["min_rows"],
        max_missing_ratio=config["validation"]["max_missing_ratio"],
    )

    validator.validate(df)


if __name__ == "__main__":
    run_validation()

