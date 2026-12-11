"""Canonical runner entry point for the identical training-frozen write attestation."""
from pathlib import Path
import hashlib


def install(config, models, output_dir):
    import attested_write

    if config["arm"]!="write_attested" or models:
        raise ValueError("This method uses only the frozen original detector, segmenter and verifier")
    code=Path(attested_write.__file__).resolve()
    if code!=Path(__file__).with_name("attested_write.py").resolve():
        raise ValueError("The adapter did not import the frozen training implementation")
    if hashlib.sha256(code.read_bytes()).hexdigest()!=config["controller_sha256"]:
        raise ValueError("Controller differs from the method used for the training arms")
    attested_write.install(Path(output_dir), True)
