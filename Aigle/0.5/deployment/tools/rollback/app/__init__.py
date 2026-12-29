"""rollback — v0.5 -> v0.4 reverse data conversion (VIE01-369).

The inverse of the data-migration tool: it converts v0.5 stores back to v0.4-compatible
format so a failed v0.5 cutover can fall back to v0.4. Self-contained (does not import from
data-migration). See README.md for the per-store scope and the hard constraints (the v0.5
backup is never touched).
"""
