import sys
import traceback

print("=" * 60)
print("DETAILED DIAGNOSTICS")
print("=" * 60)

# Step 1: Check imports
print("\n1. Testing imports...")
try:
    import warnings
    warnings.filterwarnings('ignore')
    print("✓ warnings")
    
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    
    from torch_geometric.data import Data
    from torch_geometric.nn import GATConv, global_mean_pool
    print("✓ PyTorch Geometric")
    
    from rdkit import Chem
    print("✓ RDKit")
    
    from flask import Flask
    print("✓ Flask")
    
except Exception as e:
    print(f"✗ Import failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 2: Check model file
print("\n2. Checking model file...")
import os
if os.path.exists('deployment_model_complete.pth'):
    size_mb = os.path.getsize('deployment_model_complete.pth') / (1024 * 1024)
    print(f"✓ Model file found ({size_mb:.1f} MB)")
else:
    print("✗ Model file NOT FOUND")
    sys.exit(1)

# Step 3: Try loading model
print("\n3. Attempting to load model...")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = torch.load('deployment_model_complete.pth', map_location=device, weights_only=False)
    print(f"✓ Model loaded!")
    print(f"Model type: {type(model)}")
    print(f"Model class: {model.__class__.__name__}")
    
    # Try to put model in eval mode
    model.eval()
    print("✓ Model set to eval mode")
    
except Exception as e:
    print(f"✗ Model loading FAILED:")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {e}")
    print("\nFull traceback:")
    traceback.print_exc()
    print("\n" + "=" * 60)
    print("DIAGNOSIS:")
    print("The model file is corrupted or incompatible with your PyTorch version.")
    print("You may need to re-download it from Colab or retrain the model.")
    print("=" * 60)
    sys.exit(1)

# Step 4: If we got here, everything is OK
print("\n" + "=" * 60)
print("✅ ALL CHECKS PASSED!")
print("=" * 60)
print("\nYour system is ready. The model can be loaded.")
print("Now let's start the actual server...\n")

# Import the actual app
try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    
    app = Flask(__name__)
    CORS(app)
    
    @app.route('/test')
    def test():
        return jsonify({'status': 'Server is working!', 'model_loaded': True})
    
    print("=" * 60)
    print("SERVER STARTING")
    print("=" * 60)
    print("Open http://localhost:5000/test to verify")
    print("Press Ctrl+C to stop")
    print("=" * 60 + "\n")
    
    app.run(debug=False, host='127.0.0.1', port=5000, use_reloader=False)
    
except KeyboardInterrupt:
    print("\n\nServer stopped by user")
except Exception as e:
    print(f"\n✗ Server failed to start:")
    traceback.print_exc()