# Data

- `qaplib/`: run `python data/fetch_qaplib.py` to download the eight QAPLIB instances
  (nug12, chr12a, had12, rou12, scr12, tai12a, els19, nug20).
- `DataCoSupplyChainDataset.csv`: the public DataCo Smart Supply Chain dataset (download it
  from its public source and place the CSV here). Only the columns `Order Id` and
  `Category Name` are used, to build the order-by-category co-occurrence matrix of the
  20 most frequent categories. Needed only for the `dataco` instance family.

Set the environment variable `QAPQW_DATA` to use another folder.
