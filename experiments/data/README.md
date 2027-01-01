# Benchmark Datasets

Raw third-party benchmark datasets are not redistributed in this repository. The unit tests and theorem checks run without downloading external data. The MIT license at the repository root applies to the release code and documentation, not to third-party datasets or source vocabularies.

## Built-In Synthetic Benchmarks

`Syn-Equity`, `3-Hop`, `SF-1M` and the isolated-rule generators are constructed deterministically inside `experiments/datasets.py`.

## External Knowledge Graphs

For full graph reruns, obtain the standard benchmark splits from the sources below and place them under `experiments/data/`. Please follow the source license or access terms. The release does not bundle the raw third-party data.

- **UMLS**. Standard KGE benchmark split. Version is the historical benchmark snapshot with no separate semantic release number. Source snapshot [KGDatasets](https://github.com/ZhenfengLei/KGDatasets/tree/3f8c12defd62c94cc512a693228906b019ff73b9), with current UMLS access and licensing through the [NLM UMLS page](https://www.nlm.nih.gov/databases/umls.html). UMLS use requires a UTS account and the UMLS Metathesaurus License. Source vocabularies may add restrictions.
- **Kinship**. Standard Alyawarra/Kinships benchmark split. Version is the standard benchmark snapshot with no separate semantic release number. Source [PyKEEN Kinships documentation](https://pykeen.readthedocs.io/en/stable/_modules/pykeen/datasets/kinships.html) and [KGDatasets](https://github.com/ZhenfengLei/KGDatasets/tree/3f8c12defd62c94cc512a693228906b019ff73b9). The benchmark source does not state an independent dataset license. Check the underlying provenance and ethics terms before use.
- **FB15k-237**. Source [Microsoft Download Center](https://www.microsoft.com/en-us/download/details.aspx?id=52312), package version **1.0**, `FB15K-237.2.zip`. Follow the Microsoft Research Data License Agreement included in the package and the applicable Freebase and ClueWeb/FACC1 terms. The complete package should not be described as a single CC-BY-4.0 dataset.
- **PrimeKG**. Version is the archived Dataverse record pinned by DOI and file ID 6180620. Source [PrimeKG](https://github.com/mims-harvard/PrimeKG) and the [Harvard Dataverse record](https://doi.org/10.7910/DVN/IXA7BM), including `kg.csv`. Pin the Dataverse record when reproducing the paper. The PrimeKG MIT license covers the software, while dataset and upstream-source terms remain separate.

Expected files are listed below.

- `umls/`: `train.txt`, `valid.txt`, `test.txt`, `entity2id.txt`, `relation2id.txt`
- `kinship/`: `train.txt`, `valid.txt`, `test.txt`, `entity2id.txt`, `relation2id.txt`
- `fb15k237/`: `train.txt`, `valid.txt`, `test.txt`, `entity2text.txt`
- `primekg/`: `raw_kg.csv`

The public artifact checks and figure scripts do not download these files. Full graph reruns require the applicable credentials, acknowledgements and license compliance.
