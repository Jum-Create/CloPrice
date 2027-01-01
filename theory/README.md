# Theory guide

This directory contains the executable consistency checks that accompany the CloPrice paper. The formal definitions, theorem statements and complete proofs are provided in the paper and [`supplementary.pdf`](../supplementary.pdf). This guide is the entry point for the code-side checks.

## Start here

- [`verify_all_theorems.py`](verify_all_theorems.py) runs the finite constructions and consistency checks described in the reference.
- [`theorem_verification_report.json`](theorem_verification_report.json) is the recorded verification report shipped with this release.
- [`workload_bound.py`](workload_bound.py) contains the workload-bound helper used by the theory and experiment code.

## Verification command

Run this command from the repository root in the reference Python 3.11.8 environment.

```bash
python3 theory/verify_all_theorems.py
```

The verifier exercises exact rational constructions together with numerical optimization checks for the finite examples listed in its module documentation. It supports the paper's proof obligations with executable checks. It does not replace the general proofs or establish claims outside the stated assumptions.

## Reading map

The supplementary material provides the formal theory and proof map. This directory keeps only the code-side navigation, verifier entry point, recorded report and workload-bound helper.

## Scope and limits

The checks are finite examples and consistency tests. Their output should be read together with the theorem assumptions and the proof text in the supplementary material. Passing a checker does not by itself certify a new parameter range, a new dataset, or a deployment environment.
