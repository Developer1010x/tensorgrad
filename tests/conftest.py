import sys
from pathlib import Path

# Make the shared `ops` table importable from the test modules.
sys.path.insert(0, str(Path(__file__).parent))
