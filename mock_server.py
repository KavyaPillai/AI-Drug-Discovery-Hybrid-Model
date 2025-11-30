from flask import Flask, request, jsonify
from flask_cors import CORS
from rdkit import Chem
from rdkit.Chem import Descriptors
import random

app = Flask(__name__)
CORS(app)

print("="*60)
print("MOCK SERVER (for testing without real model)")
print("="*60)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        smiles = data.get('smiles')
        protein_sequence = data.get('protein_sequence')
        
        if not smiles or not protein_sequence:
            return jsonify({'error': 'Missing input'}), 400
        
        # Validate SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return jsonify({'error': 'Invalid SMILES'}), 400
        
        # Mock prediction (random for now)
        dti_prob = random.uniform(0.3, 0.9)
        
        result = {
            'success': True,
            'prediction': {
                'binding_probability': round(dti_prob, 4),
                'binding_prediction': 'Binds' if dti_prob > 0.5 else 'Does not bind',
                'confidence': round(abs(dti_prob - 0.5) * 2, 4),
                'dpi_score': round(dti_prob * 100, 2)
            },
            'admet': {
                'absorption': round(random.uniform(-1, 1), 4),
                'distribution': round(random.uniform(-1, 1), 4),
                'metabolism': round(random.uniform(-1, 1), 4),
                'excretion': round(random.uniform(-1, 1), 4),
                'toxicity': round(random.uniform(-1, 1), 4)
            },
            'toxicity': {
                'risk_score': round(random.uniform(0, 1), 4),
                'risk_level': random.choice(['Low', 'Medium', 'High'])
            },
            'drug_properties': {
                'molecular_weight': Descriptors.MolWt(mol),
                'logP': Descriptors.MolLogP(mol),
                'h_bond_donors': Descriptors.NumHDonors(mol),
                'h_bond_acceptors': Descriptors.NumHAcceptors(mol)
            },
            'molecule_image': None
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_info', methods=['GET'])
def model_info():
    return jsonify({'success': True, 'model_info': {'status': 'Mock model for testing'}})

@app.route('/api/validate_smiles', methods=['POST'])
def validate_smiles():
    try:
        data = request.json
        smiles = data.get('smiles')
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return jsonify({'valid': False, 'error': 'Invalid SMILES'})
        return jsonify({'valid': True})
    except Exception as e:
        return jsonify({'valid': False, 'error': str(e)})

if __name__ == '__main__':
    print("Server starting on http://localhost:5000")
    print("This is a MOCK server - predictions are random!")
    print("="*60 + "\n")
    app.run(host='127.0.0.1', port=5000, debug=False)