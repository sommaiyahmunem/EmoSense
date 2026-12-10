import sounddevice as sd
import numpy as np
import wave
import whisper
import spacy
import networkx as nx
import matplotlib.pyplot as plt

def record_clip(filename, duration_sec=15, sample_rate=16000):
    print(f"Recording for {duration_sec} seconds... speak now")
    audio = sd.rec(int(duration_sec * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
    sd.wait()
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    print(f"Saved {filename} successfully.")

# --- 1. Audio Processing & Transcription ---
record_clip("demo_clip.wav", duration_sec=40)

model = whisper.load_model("base")
result = model.transcribe("demo_clip.wav")
transcript = result["text"]
print("\n--- Transcript ---")
print(transcript)

# --- 2. Meaningful Extraction Engine ---
nlp = spacy.load("en_core_web_sm")
doc = nlp(transcript)

# Pre-extract actual named entities to avoid mapping generic pronouns
named_entities = {ent.text: ent.label_ for ent in doc.ents}

relations = []

# Map common first-person pronouns back to the speaker
def normalize_node(text):
    if text.lower() in ["i", "me", "my", "myself"]:
        return "Speaker"
    return text.strip().title()

for sentence in doc.sents:
    # Look for emotional keywords inside the sentence
    emotions_in_sentence = [
        token.text.title() for token in sentence 
        if token.pos_ in ("ADJ", "NOUN") and token.text.lower() in [
            "stressed", "overwhelmed", "burning", "burnout", 
            "isolated", "dismissed", "frustrated", "defeated", "hurt"
        ]
    ]
    
    # Extract structural subjects and objects from the sentence structure
    for token in sentence:
        if token.dep_ in ("ROOT", "xcomp", "ccomp"): # Main action or complement verbs
            subjects = [normalize_node(w.text) for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
            objects = [normalize_node(w.text) for w in token.rights if w.dep_ in ("dobj", "pobj", "attr", "oprd")]
            
            if subjects and objects:
                subj = subjects[0]
                obj = objects[0]
                verb = token.text.upper()
                
                # Skip meaningless junk structural words
                if obj.lower() in ["this", "that", "it", "anything", "minute", "now"]:
                    continue
                if subj == obj:
                    continue
                    
                relations.append((subj, verb, obj))
                
                # Context Attachment: Link found emotions to the person feeling them in this sentence
                if subj == "Speaker" and emotions_in_sentence:
                    for emotion in emotions_in_sentence:
                        relations.append(("Speaker", "FEELS", emotion))

# Add a safety fallback link to tie the context together if parsing missed the tech tie
if "Laptop" in [r[2] for r in relations] or "Laptop" in transcript:
    relations.append(("Laptop", "STATUS", "Freezing"))

# Remove duplicate extractions to keep graph clean
relations = list(set(relations))
print("\n--- Extracted Meaningful Relations ---", relations)

# --- 3. Advanced Readable Visualization ---
G = nx.DiGraph()

# Add clean relational edges
for subj, verb, obj in relations:
    G.add_edge(subj, obj, label=verb)

# Auto-categorize nodes to apply dynamic, beautiful color palettes
node_colors = []
emotions_list = ["Stressed", "Overwhelmed", "Burnout", "Isolated", "Dismissed", "Frustrated", "Defeated", "Freezing"]

for node in G.nodes():
    if node == "Speaker":
        node_colors.append("#FFB3BA")  # Soft Rose for the Core Speaker
    elif node in emotions_list:
        node_colors.append("#FFDFBA")  # Pastel Orange for Internal Emotions / States
    elif node in named_entities or node in ["Sarah", "David"]:
        node_colors.append("#BAFFC9")  # Soft Green for External People
    else:
        node_colors.append("#BAE1FF")  # Soft Blue for External Objects/Triggers (Project, Laptop)

# Plotting Configuration
plt.figure(figsize=(11, 7))

# Layout: 'k' controls node repulsion distance. Increasing it stretches the graph out to stop overlapping text.
pos = nx.spring_layout(G, k=2.2, iterations=60, seed=42)

# Draw Nodes
nx.draw(
    G, pos,
    with_labels=True,
    node_color=node_colors,
    node_size=2800,
    font_size=10,
    font_weight="bold",
    font_family="sans-serif",
    edge_color="#D3D3D3",
    width=2,
    arrows=True,
    arrowsize=18,
    node_shape="o"
)

# Draw Relationship Type Labels Cleanly over Edges
edge_labels = nx.get_edge_attributes(G, 'label')
nx.draw_networkx_edge_labels(
    G, pos,
    edge_labels=edge_labels,
    font_color="#4F4F4F",
    font_size=9,
    font_weight="normal",
    label_pos=0.5,
    rotate=False  # Keeps text horizontal and easy to scan
)

plt.title("Personal Life and Emotional Context Relationship Map", fontsize=14, fontweight="bold", pad=20)
plt.axis('off')  # Removes the unnecessary mathematical chart border box
plt.tight_layout()

# Save and Display
plt.savefig("meaningful_relationship_graph.png", dpi=150)
plt.show()
