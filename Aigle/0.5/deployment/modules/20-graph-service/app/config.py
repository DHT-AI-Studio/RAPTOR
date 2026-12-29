import os

LLM_MAX_ENTITIES = 20
LLM_MAX_RELATIONS = 30

# Hybrid entity-to-moment matching: rapidfuzz score threshold (0–100)
ENTITY_MATCH_THRESHOLD = 75


def neo4j_password() -> str:
    """NEO4J_PASSWORD, required (BF05-15): no shared fallback, so a missing value is never
    replaced by a well-known password. Raises RuntimeError when it is unset.

    What that means in practice: docker compose already refuses to start the container
    without NEO4J_PASSWORD (`${NEO4J_PASSWORD:?...}`). If the process is started some other
    way, main.py's lifespan catches the error and the service runs with Neo4j disconnected
    (/health reports it), and each ingest job fails with this message."""
    password = os.getenv("NEO4J_PASSWORD", "")
    if not password:
        raise RuntimeError("NEO4J_PASSWORD is required (set it in the root .env)")
    return password
