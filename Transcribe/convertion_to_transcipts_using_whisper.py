import os
import whisper
import pandas as pd

# --- Configuration ---
# This path should now be correct
BASE_PROJECT_DIR = r"C:\ML_HACKATHON"

DATA_DIRS = [
    os.path.join(BASE_PROJECT_DIR, "DEMENTIA DS"),
    os.path.join(BASE_PROJECT_DIR, "NO DEMENTIA DS")
]
OUTPUT_CSV = "transcripts_with_labels.csv"
MODEL_SIZE = "base"

# --- Script ---
print("Loading Whisper model...")
model = whisper.load_model(MODEL_SIZE)
print(f"Model '{MODEL_SIZE}' loaded successfully.")

transcription_data = []

# Loop through each main data directory
for data_dir in DATA_DIRS:
    label = os.path.basename(data_dir)
    if not os.path.isdir(data_dir):
        print(f"Warning: Directory not found, skipping: {data_dir}")
        continue
    
    print(f"\n--- Processing directory: {label} ---")
    
    # os.walk will go through all subfolders automatically
    for root, dirs, files in os.walk(data_dir):
        for filename in files:
            if filename.endswith(('.wav', '.mp3', '.m4a')):
                file_path = os.path.join(root, filename)
                print(f"  -> Transcribing: {file_path}")
                
                try:
                    # Perform the transcription
                    result = model.transcribe(file_path)
                    transcript = result['text']
                    
                    # Store the result with its label
                    transcription_data.append({
                        "filepath": file_path,
                        "transcript": transcript,
                        "label": label 
                    })
                except Exception as e:
                    print(f"     -> Failed to process {filename}. Error: {e}")

# Create a pandas DataFrame and save to CSV
if transcription_data:
    df = pd.DataFrame(transcription_data)
    df.to_csv(os.path.join(BASE_PROJECT_DIR, OUTPUT_CSV), index=False)
    print(f"\n✅ Transcription complete! Results saved to {os.path.join(BASE_PROJECT_DIR, OUTPUT_CSV)}")
else:
    print("\n❌ No audio files were found or transcribed.")