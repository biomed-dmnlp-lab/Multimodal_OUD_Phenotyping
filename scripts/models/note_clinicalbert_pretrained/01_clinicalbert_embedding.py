# ============================================================================
# Clinical Notes Feature Engineering with ClinicalBERT
# Generate embeddings for clinical notes with 512-token chunks
# ============================================================================

# %% Import libraries
import argparse
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# %% Parse CLI args
_parser = argparse.ArgumentParser(description="ClinicalBERT chunk embedding")
_parser.add_argument("--notes-filename", type=str, default="notes_cleaned.csv",
                     help="File under data/processed/clean/ to read")
_parser.add_argument("--output-suffix", type=str, default="",
                     help="Suffix appended to clinicalbert_pretrained output dir name")
_args = _parser.parse_args()

# %% Set paths
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent.parent  # scripts/models/note_clinicalbert_pretrained -> project root
data_clean_path = project_root / 'data' / 'processed' / 'clean' / _args.notes_filename
output_path = project_root / 'data' / 'processed' / 'feature' / 'note_embedding' / f'clinicalbert_pretrained{_args.output_suffix}' / 'chunk'

# Create output folder if not exists
output_path.mkdir(parents=True, exist_ok=True)

print(f"Input path: {data_clean_path}")
print(f"Output path: {output_path}")

# %% Load ClinicalBERT model from local path
model_path = project_root / 'models' / 'ClinicalBERT'
print(f"\nLoading ClinicalBERT model from: {model_path}")

tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
model = AutoModel.from_pretrained(str(model_path), local_files_only=True)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
model.eval()

print(f"Model loaded successfully on {device}")

# %% Load cleaned notes
print("\nLoading cleaned notes...")
df_notes = pd.read_csv(str(data_clean_path))
print(f"Loaded {len(df_notes)} notes")
print(f"Columns: {df_notes.columns.tolist()}")

# %% Define chunking function
def chunk_text(text, tokenizer, max_length=512, overlap=50):
    """
    Split text into chunks of max_length tokens with overlap
    
    Args:
        text: Input text string
        tokenizer: HuggingFace tokenizer
        max_length: Maximum tokens per chunk (default 512)
        overlap: Number of overlapping tokens between chunks (default 50)
    
    Returns:
        List of text chunks
    """
    # Tokenize the entire text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    # Calculate stride (step size)
    stride = max_length - overlap
    
    # Split into chunks
    chunks = []
    for i in range(0, len(tokens), stride):
        chunk_tokens = tokens[i:i + max_length]
        # Decode back to text
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        
        # Stop if we've covered all tokens
        if i + max_length >= len(tokens):
            break
    
    return chunks

# %% Define embedding function
def get_embedding(text, model, tokenizer, device, max_length=512):
    """
    Get ClinicalBERT embedding for a text chunk
    
    Args:
        text: Input text string
        model: ClinicalBERT model
        tokenizer: HuggingFace tokenizer
        device: torch device
        max_length: Maximum sequence length
    
    Returns:
        numpy array of embedding (768-dimensional)
    """
    # Tokenize
    inputs = tokenizer(
        text,
        return_tensors='pt',
        max_length=max_length,
        truncation=True,
        padding='max_length'
    )
    
    # DistilBERT-based ClinicalBERT does not accept token_type_ids
    inputs.pop("token_type_ids", None)

    # Move to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Get embeddings (no gradient computation needed)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Use [CLS] token embedding as sentence representation
    # outputs.last_hidden_state shape: (batch_size, sequence_length, hidden_size)
    cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    
    return cls_embedding.flatten()

# %% Process notes and generate embeddings
print("\nProcessing notes and generating embeddings...")

# Lists to store results
all_chunk_data = []

# Process each note
for idx, row in tqdm(df_notes.iterrows(), total=len(df_notes), desc="Processing notes"):
    patid = row['PATID']
    patenccsnid = row['PATENCCSNID']
    note_enc_date = row['NOTE_ENC_DATE']
    note_type = row['NOTE_TYPE2']
    note_text = row['NOTE_FULL_TEXT_CLEAN']
    
    # Skip if text is missing
    if pd.isna(note_text) or len(str(note_text).strip()) == 0:
        continue
    
    # Chunk the text
    chunks = chunk_text(str(note_text), tokenizer, max_length=512, overlap=50)
    
    # Process each chunk
    for chunk_idx, text_chunk in enumerate(chunks):
        # Get embedding
        try:
            embedding = get_embedding(text_chunk, model, tokenizer, device)
            
            # Create chunk record
            chunk_record = {
                'PATID': patid,
                'PATENCCSNID': patenccsnid,
                'NOTE_ENC_DATE': note_enc_date,
                'NOTE_TYPE2': note_type,
                'chunk_index': chunk_idx,
                'chunk_text': text_chunk,
                'chunk_features': embedding.tolist()  # Convert to list for storage
            }
            
            all_chunk_data.append(chunk_record)
            
        except Exception as e:
            print(f"\nError processing note {idx}, chunk {chunk_idx}: {str(e)}")
            continue

print(f"\nGenerated embeddings for {len(all_chunk_data)} chunks")

# %% Create DataFrame and save
print("\nCreating DataFrame...")
df_chunks = pd.DataFrame(all_chunk_data)

# Display info
print(f"\nChunk DataFrame shape: {df_chunks.shape}")
print(f"Columns: {df_chunks.columns.tolist()}")
print(f"\nFirst few rows:")
print(df_chunks[['PATID', 'PATENCCSNID', 'NOTE_TYPE2', 'chunk_index']].head())

# %% Save to parquet
output_file = output_path / 'clinical_notes_chunk_embeddings.parquet'
df_chunks.to_parquet(str(output_file), index=False, engine='pyarrow')

print(f"\nEmbeddings saved to: {output_file}")
print(f"Total chunks: {len(df_chunks)}")

# %% Generate summary statistics
print("\n=== Summary Statistics ===")
print(f"Total notes processed: {df_notes['PATID'].nunique()}")
print(f"Total chunks generated: {len(df_chunks)}")
print(f"Average chunks per note: {len(df_chunks) / len(df_notes):.2f}")
print(f"\nChunks by note type:")
print(df_chunks.groupby('NOTE_TYPE2')['chunk_index'].count())
print(f"\nEmbedding dimension: {len(df_chunks.iloc[0]['chunk_features'])}")

# %% Optional: Save metadata separately (without embeddings for easy inspection)
print("\nSaving metadata...")
df_metadata = df_chunks[['PATID', 'PATENCCSNID', 'NOTE_ENC_DATE', 'NOTE_TYPE2', 'chunk_index']].copy()
metadata_file = output_path / 'clinical_notes_chunk_metadata.parquet'
df_metadata.to_parquet(str(metadata_file), index=False, engine='pyarrow')
print(f"Metadata saved to: {metadata_file}")

print("\n=== Processing complete! ===")
