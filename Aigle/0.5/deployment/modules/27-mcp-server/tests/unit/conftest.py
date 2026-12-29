import os
import sys

# Ensure the module root (deployment/modules/27-mcp-server) is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "common"))  # raptor_tracing
