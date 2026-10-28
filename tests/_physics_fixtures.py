"""Synthetic compatibility metadata; never a physical/model trial result."""
from openocto.physics_fingerprint import make_physics_fingerprint


def fingerprint_fixture(scenario_id="lab002", revision="lab002-v0.2", scoring_version="lab002-stability-v1"):
    return make_physics_fingerprint({
        "scenario": {"id": scenario_id, "revision": revision, "scoring_version": scoring_version},
        "world": {"fixture": "nonphysical recorded-contract fixture"},
        "controller": {"fixture": "no controller executed"},
        "scorer": {"fixture": "synthetic record only"},
        "implementation": {"fixture": "not runtime implementation evidence"},
        "runtime": {"fixture": "no model API or simulator called"},
    })


def fingerprint_fields(fingerprint):
    return {"physics_fingerprint": fingerprint, "physics_configuration_unchanged": True,
            "physics_fingerprint_final_sha256": fingerprint["sha256"]}
