import requests
import json

print("Testing Drug Discovery API...")
print("-" * 50)

# Example data (Ibuprofen + sample protein)
test_data = {
    "smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "protein_sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
}

try:
    print("\nSending prediction request...")
    response = requests.post(
        "http://localhost:5000/api/predict",
        json=test_data,
        timeout=30
    )
    
    if response.status_code == 200:
        result = response.json()
        print("\n✓ API Test Successful!")
        print("-" * 50)
        print(f"Binding Prediction: {result['prediction']['binding_prediction']}")
        print(f"DPI Score: {result['prediction']['dpi_score']}")
        print(f"Confidence: {result['prediction']['confidence']:.2%}")
        print(f"Toxicity Risk: {result['toxicity']['risk_level']}")
        print("-" * 50)
        print("\n🎉 Your Drug Discovery System is working!")
    else:
        print(f"\n✗ API returned status code: {response.status_code}")
        print(response.text)

except requests.exceptions.ConnectionError:
    print("\n✗ Could not connect to API server.")
    print("Make sure the server is running: python app.py")
except Exception as e:
    print(f"\n✗ Error: {e}")