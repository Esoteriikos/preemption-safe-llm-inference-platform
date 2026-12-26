"""presafe: batch LLM inference that survives GPU preemption.

A job is a JSONL file of requests. Workers lease requests from a SQLite
queue, run a backend, and commit each result with the state change in one
transaction, so a worker killed at any moment loses at most its in-flight
batch and never records a result twice.
"""

__version__ = "0.1.0"
