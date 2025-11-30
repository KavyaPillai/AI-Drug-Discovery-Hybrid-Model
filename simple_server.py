import warnings
warnings.filterwarnings('ignore')

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
import json
import io
import base64

print("Initializing server...")

app = Flask(__name__)
CORS(app)

device = torch.device('cpu')  # Force CPU to avoid CUDA issues

# Model classes (same as before)
class DrugGNNEncoder(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=128, out_channels=256, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=4, concat=True))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * 4, hidden_channels, heads=4, concat=True))
        self.convs.append(GATConv(hidden_channels * 4, out_channels, heads=4, concat=False))
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(hidden_channels * 4) for _ in range(num_layers - 1)])
        self.batch_norms.append(nn.BatchNorm1d(out_channels))
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x, edge_index, batch):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        return global_mean_pool(x, batch), x

class ProteinTransformerEncoder(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=256, num_heads=8, num_layers=4, max_seq_len=512):
        super().__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, 256)
    
    def forward(self, x):
        x = self.embedding(x)
        x = x + self.pos_encoding[:, :x.size(1), :]
        x = self.transformer(x)
        protein_embedding = x.mean(dim=1)
        protein_embedding = self.output_proj(protein_embedding)
        return protein_embedding, x

class ContrastiveLearningModule(nn.Module):
    def __init__(self, embedding_dim=256, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temperature))
    
    def forward(self, drug_embeddings, protein_embeddings):
        drug_embeddings = F.normalize(drug_embeddings, dim=-1)
        protein_embeddings = F.normalize(protein_embeddings, dim=-1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * drug_embeddings @ protein_embeddings.t()
        return logits

class CrossAttentionModule(nn.Module):
    def __init__(self, dim=256, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * 4, dim))
    
    def forward(self, drug_features, protein_features):
        if drug_features.dim() == 2:
            drug_features = drug_features.unsqueeze(1)
        if protein_features.dim() == 2:
            protein_features = protein_features.unsqueeze(1)
        attn_output, attn_weights = self.cross_attn(drug_features, protein_features, protein_features)
        drug_features = self.norm1(drug_features + attn_output)
        drug_features = self.norm2(drug_features + self.ffn(drug_features))
        return drug_features, attn_weights

class MultiTaskHead(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.dti_head = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.admet_head = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 5))
        self.toxicity_head = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
    
    def forward(self, x):
        return self.dti_head(x), self.admet_head(x), self.toxicity_head(x)

class HybridDrugProteinModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.drug_encoder = DrugGNNEncoder()
        self.protein_encoder = ProteinTransformerEncoder()
        self.contrastive_module = ContrastiveLearningModule()
        self.cross_attention = CrossAttentionModule()
        self.fusion = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.2))
        self.multi_task_head = MultiTaskHead(input_dim=512)
    
    def forward(self, drug_graph, protein_seq, batch_idx=None):
        drug_emb, drug_nodes = self.drug_encoder(drug_graph.x, drug_graph.edge_index, drug_graph.batch if batch_idx is None else batch_idx)
        protein_emb, protein_seq_emb = self.protein_encoder(protein_seq)
        contrastive_logits = self.contrastive_module(drug_emb, protein_emb)
        attended_drug, attn_weights = self.cross_attention(drug_emb, protein_emb)
        attended_drug = attended_drug.squeeze(1)
        combined = torch.cat([drug_emb, protein_emb], dim=-1)
        fused = self.fusion(combined)
        dti_score, admet_scores, toxicity_score = self.multi_task_head(fused)
        return {'dti_score': dti_score, 'admet_scores': admet_scores, 'toxicity_score': toxicity_score, 'contrastive_logits': contrastive_logits, 'attention_weights': attn_weights, 'drug_embedding': drug_emb, 'protein_embedding': protein_emb}

print("Loading model...")
model = torch.load('deployment_model_complete.pth', map_location=device, weights_only=False)
model.eval()
print("Model loaded!")

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    atom_features = [[atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(), int(atom.GetHybridization()), int(atom.GetIsAromatic()), atom.GetTotalNumHs()] for atom in mol.GetAtoms()]
    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index.extend([[i, j], [j, i]])
        bond_type = bond.GetBondTypeAsDouble()
        edge_attr.extend([[bond_type], [bond_type]])
    x = torch.tensor(atom_features, dtype=torch.float)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous() if edge_index else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float) if edge_attr else torch.zeros((0, 1), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def protein_to_sequence_embedding(sequence):
    sequence = sequence[:1000]
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    aa_to_idx = {aa: idx for idx, aa in enumerate(amino_acids)}
    encoded = [[0] * 20 for _ in range(512)]
    for i, aa in enumerate(sequence[:512]):
        if aa in aa_to_idx:
            encoded[i][aa_to_idx[aa]] = 1
    return torch.tensor(encoded, dtype=torch.float)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        smiles, protein_sequence = data.get('smiles'), data.get('protein_sequence')
        
        if not smiles or not protein_sequence:
            return jsonify({'error': 'Missing input'}), 400
        
        drug_graph = smiles_to_graph(smiles)
        if drug_graph is None:
            return jsonify({'error': 'Invalid SMILES'}), 400
        
        protein_emb = protein_to_sequence_embedding(protein_sequence)
        drug_graph = drug_graph.to(device)
        protein_emb = protein_emb.unsqueeze(0).to(device)
        batch = torch.zeros(drug_graph.x.size(0), dtype=torch.long, device=device)
        
        with torch.no_grad():
            outputs = model(drug_graph, protein_emb, batch)
            dti_prob = torch.sigmoid(outputs['dti_score']).item()
        
        return jsonify({
            'success': True,
            'prediction': {
                'binding_probability': round(dti_prob, 4),
                'binding_prediction': 'Binds' if dti_prob > 0.5 else 'Does not bind',
                'dpi_score': round(dti_prob * 100, 2)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("SERVER RUNNING ON http://localhost:5000")
    print("="*60 + "\n")
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)