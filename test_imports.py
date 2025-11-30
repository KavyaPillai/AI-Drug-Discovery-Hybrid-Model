import sys

print("Testing imports one by one...\n")

# Test 1: warnings
try:
    import warnings
    print("✓ warnings")
except Exception as e:
    print(f"✗ warnings: {e}")
    sys.exit(1)

# Test 2: torch
try:
    import torch
    print(f"✓ torch {torch.__version__}")
except Exception as e:
    print(f"✗ torch FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: torch_geometric
try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GATConv
    print("✓ torch_geometric")
except Exception as e:
    print(f"✗ torch_geometric FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: rdkit
try:
    from rdkit import Chem
    print("✓ rdkit")
except Exception as e:
    print(f"✗ rdkit FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: flask
try:
    from flask import Flask
    print("✓ flask")
except Exception as e:
    print(f"✗ flask FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✅ All imports successful!")