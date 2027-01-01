# CloPrice: Reproducibility Code Release

Core implementation and selected recorded results for:

> **Same Knowledge, Same Price: Bounded-Arbitrage Pricing over Deductive Closures**

This release contains the implementation, theorem summaries, selected experiment drivers and recorded result files. It excludes manuscript sources, internal reports, dated validation archives, raw third-party datasets, server configuration and optional diagnostic holdouts.

## Artifact version

- Release tag: `v1.0.0`
- Release date (UTC): `2027-01-01`
- The tag identifies the frozen release commit. The source commit used to prepare this package is recorded in `release.json`.

## Quick path

Run these commands from the repository root in the reference environment, using Python 3.11.8.

```bash
python3 -m pip install -r requirements.txt

# Fast synthetic result check
python3 experiments/exp13_check.py

# Core implementation checks
PYTHONHASHSEED=0 python3 code/test_suite.py

# Full theorem and consistency checks
python3 theory/verify_all_theorems.py
```

The first command that reads recorded results is `experiments/exp13_check.py`. The full theorem verifier is a separate, longer check. The artifact map below identifies the drivers for each study section.

## Recreate figures

The release includes the three plotting scripts. They read the recorded JSON results and write figures to `figures/` when the manuscript directory is absent.

```bash
python3 experiments/plot_fig1_framework.py
python3 experiments/plot_figures.py
python3 experiments/plot_cert_ecdf.py
```

These commands recreate Fig. 1, Fig. 2--4 and supplementary Fig. S1. Generated images are local outputs and are not part of the release tree.

## Core method

To run **CloPrice (ME+OC)**, pass `mode="cloprice_qcsp"` to [`learn_prism`](code/prism_solver.py). Omitting `mode` selects **Legacy**.

| Paper label | `learn_prism` mode | Pricing model |
|---|---|---|
| Legacy | `prism_full` | Linear base with capped conjunctions |
| SBMS-Pos | `sbms_posiform` | Submodular base with capped groups and an additive conjunction premium |
| SBMS-ME without OrderCut | `sbms_me_no_oc` | Submodular base with a monotone-envelope premium |
| CloPrice (ME+OC) | `cloprice_qcsp` or `sbms_me` | SBMS-ME with OrderCut index refinement |

## Included material

- `supplementary.pdf` contains the proofs and the extended tables cited by the study.
- `code/` contains the Horn closure engine, proof-cut index, calibration and exact settlement implementation.
- `theory/` contains the theorem guide, finite consistency checks and the workload-bound helper. Start with [`theory/README.md`](theory/README.md).
- `experiments/` contains only the drivers and recorded results linked to the study's main questions.
- `experiments/data/README.md` documents the external graph inputs without redistributing them.

## Result inventory

[`experiments/results/manifest.json`](experiments/results/manifest.json) lists every recorded JSON result, its byte size, SHA-256 hash, study mapping and supporting-validation role. This release omits host-specific hardware and cgroup metadata from four result records. Numerical workload measurements remain in the records, and the unredacted local originals remain outside this candidate.

## Environment and full checks

The reference environment is Linux with Python 3.11.8 and GCC 11.4. Python 3.10+ and the packages in [`requirements.txt`](requirements.txt) are recommended.
The synthetic result check and the full verifier are listed in the quick path above. They do not download graph data. Full graph reruns require the public UMLS, Kinship, FB15k-237 and PrimeKG inputs described in `experiments/data/README.md`.

## Artifact map

| Study content | Drivers | Recorded results |
|---|---|---|
| §7.2, materialization drift and split savings | `exp1_security_redteam.py`, `exp5_split_truth.py`, `exp8_t2_extensions.py` | `exp1_security_redteam.json`, `exp5_split_truth.json`, `exp8_t2_extensions.json` |
| §7.3, expressiveness and OrderCut | `exp10_qcsp_bridge_audit.py`, `exp5_matched_controls.py` | `exp10_qcsp_bridge_audit.json`, `exp5_matched_controls.json` |
| §7.4, certified shortfalls and settlement | `exp5_deployment.py`, `exp5_rational.py`, `exp5_settlement.py` | `exp5_deployment.json`, `exp5_rational.json`, `exp5_settlement.json` |
| §7.5, scaling, updates and system performance | `exp3_kinfinity_scaling.py`, `exp4_systems_and_updates.py`, `exp9_e2e_latency_audit.py`, `exp11_systems_1m_c99.py` | matching files in `experiments/results/` |
| Supplementary composite-workload audit | `exp13_composite_workload.py`, `exp13_check.py` | `exp13_formal12.json`, `exp13_clipped3_exact.json` |

## License

Released under the [MIT License](LICENSE).

This license covers the release-authored code and documentation. It does not grant rights to the external datasets or source vocabularies described in [`experiments/data/README.md`](experiments/data/README.md). Obtain those inputs from their cited sources and follow their terms.

## Citation

```bibtex
@misc{wang2027cloprice,
  title  = {Same Knowledge, Same Price: Bounded-Arbitrage Pricing over Deductive Closures},
  author = {Wang, Huiju and Zhu, Jianmin and Huang, Qingxin and Lin, Mengting and Wang, Zihan and Yue, Xiao},
  note   = {Artifact release}
}
```
