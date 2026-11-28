"""Reading the raw csv."""
import logging
import pandas as pd
from . import config

log = logging.getLogger(__name__)

EXPECTED_COLS = 21


def load_raw():
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(f"Put kc_house_data.csv in {config.DATA_PATH.parent}")
    # zipcode and id are labels, so read them as such (zipcode as string -> one-hot later)
    df = pd.read_csv(config.DATA_PATH, dtype={"zipcode": str, "id": str})
    # the date looks like '20141013T000000'
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL].str[:8], format="%Y%m%d")
    log.info("loaded %d rows x %d cols", *df.shape)
    if df.shape[1] != EXPECTED_COLS:
        log.warning("expected %d columns, got %d", EXPECTED_COLS, df.shape[1])
    return df
