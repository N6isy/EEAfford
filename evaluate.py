"""Convenience entry point to the unchanged submitted EECF implementation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'implementation'))
from training.phase1_four_prototypes.evaluate_calibrated import main
if __name__ == '__main__':
    raise SystemExit(main())
