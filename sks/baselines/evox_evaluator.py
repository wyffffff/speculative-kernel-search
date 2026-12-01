"""SkyDiscover evaluator entry point; may be loaded in a separate process."""
import os
from pathlib import Path
from sks.session import Session


def evaluate(program_path):
    session = Session(os.environ["EVOLUTION_JOB"])
    value = session.measure(session.cfg["tasks"][0], Path(program_path).read_text())
    return {"combined_score": value["score"], "correct": int(value["correct"])}
