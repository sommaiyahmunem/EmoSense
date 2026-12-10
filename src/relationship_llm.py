"""
EmotionSense — Post-Session Analysis
=====================================
Usage:
  python relationship_llm.py <session_folder>
  python relationship_llm.py session_20260809_143022

If no folder is given it will ask you to type one.
Launched automatically by decision_engine.py at session end.
"""

import json
import sys
import os
import time
import wave
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
from groq import Groq
import whisper
from dotenv import load_dotenv
import serial

load_dotenv()

# ============================================================
# DEVICE (OLED + LED) — same port/baud as decision_engine.py
# ============================================================
DEVICE_PORT = "COM3"
DEVICE_BAUD = 921600
DEVICE_MSG_MAXLEN = 200  # must match CUSTOM_MSG_MAXLEN in wiring.ino

def send_message_to_device(text):
    if not text:
        return
    payload = text.strip()[:DEVICE_MSG_MAXLEN].encode("utf-8")
    try:
        # open without toggling DTR so the ESP32 doesn't reset
        ser = serial.Serial()
        ser.port     = DEVICE_PORT
        ser.baudrate = DEVICE_BAUD
        ser.timeout  = 2
        ser.dtr      = False   # prevents ESP32 reset on connect
        ser.rts      = False
        ser.open()
        time.sleep(0.3)        # short settle, no 2s reset wait needed
        ser.write(b'M')
        ser.write(bytes([len(payload) & 0xFF, (len(payload) >> 8) & 0xFF]))
        ser.write(payload)
        time.sleep(0.2)
        ser.close()
        print(f"\nSent insight to device display ({len(payload)} bytes).")
    except Exception as e:
        print(f"\n[Could not send insight to device: {e}]")
        print("(Is the ESP32 connected and DEVICE_PORT correct?)")

# ============================================================
# SESSION FOLDER
# ============================================================
if len(sys.argv) > 1:
    session_dir = sys.argv[1]
else:
    session_dir = input(
        "Enter session folder name (e.g. session_20260809_143022): "
    ).strip()

if not os.path.exists(session_dir):
    print(f"ERROR: Session folder not found: {session_dir}")
    sys.exit(1)

AUDIO_FILE    = os.path.join(session_dir, "audio.wav")
PHYSIO_FILE   = os.path.join(session_dir, "physio_log.csv")
DECISION_FILE = os.path.join(session_dir, "decision_log.csv")
CLIP_SEC      = 15

print(f"\nEmotionSense — Post-Session Analysis")
print(f"======================================")
print(f"Session: {session_dir}\n")

# ============================================================
# LOAD SESSION DATA
# ============================================================
physio_df   = pd.read_csv(PHYSIO_FILE)
decision_df = pd.read_csv(DECISION_FILE, on_bad_lines='skip')

print(f"Physio readings : {len(physio_df)}")
print(f"Decisions made  : {len(decision_df)}")
if not decision_df.empty:
    print(f"\nDecision breakdown:")
    print(decision_df["decision"].value_counts().to_string())

# ============================================================
# SPLIT AUDIO INTO CLIPS
# ============================================================
def split_wav(filename, clip_sec=15):
    clips = []
    with wave.open(filename, "rb") as wf:
        sr           = wf.getframerate()
        total_frames = wf.getnframes()
        clip_frames  = sr * clip_sec
        n_clips      = total_frames // clip_frames
        for i in range(n_clips):
            wf.setpos(i * clip_frames)
            raw = wf.readframes(clip_frames)
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            clips.append((i * clip_sec, arr, sr))
    print(f"\nSplit audio into {len(clips)} clips of {clip_sec}s each")
    return clips

# ============================================================
# GET REAL CONTEXT FROM DECISION LOG
# Now reads blended_stress instead of stress_score,
# since decision_engine.py now logs both acoustic + semantic
# ============================================================
def get_real_context(clip_index):
    if decision_df.empty:
        return "neutral", 0.4, "No intervention needed"
    idx = min(clip_index, len(decision_df) - 1)
    row = decision_df.iloc[idx]

    # prefer blended_stress if available (new decision_engine format)
    # fall back to stress_score for older session files
    if "blended_stress" in decision_df.columns and row.get("blended_stress", "") != "":
        stress = float(row["blended_stress"])
    elif "stress_score" in decision_df.columns:
        stress = float(row.get("stress_score", 0.4))
    else:
        stress = 0.4

    # prefer acoustic_stress for emotion context since that's what Wav2Vec2 produced
    wav2vec_emotion = str(row.get("top_speech", "neutral"))

    # also grab the live transcript if decision_engine saved it
    live_transcript = str(row.get("transcript", "")) if "transcript" in decision_df.columns else ""

    return wav2vec_emotion, stress, str(row.get("decision", "No intervention needed")), live_transcript

# ============================================================
# TRANSCRIPTION (local Whisper base)
# ============================================================
print("\nLoading Whisper base (post-session, higher accuracy)...")
whisper_model = whisper.load_model("base")

def transcribe_clip(audio_arr):
    result = whisper_model.transcribe(audio_arr, fp16=False, language="en")
    return result["text"].strip()

# ============================================================
# LLM RELATION EXTRACTION
# Now asks the LLM for its own semantic emotion + stress score,
# which becomes the primary signal for graph annotation
# (fixes the "calm voice, stressful topic" disagreement issue)
# ============================================================
client = Groq()

# Bare pronouns/function words the LLM sometimes mis-extracts as "entities"
# once they're pulled out of their sentence. Anything landing in this set
# (after lowercasing/stripping) is dropped before it ever reaches the graph.
ENTITY_STOPWORDS = {
    "i", "me", "my", "mine", "we", "us", "our", "ours",
    "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
    "it", "its", "they", "them", "their", "theirs",
    "this", "that", "these", "those", "here", "there",
    "and", "or", "but", "so", "the", "a", "an", "of", "to", "in", "on",
    "yeah", "okay", "ok", "um", "uh", "like", "just", "well", "really",
}

def is_valid_entity(text):
    node = text.lower().strip()
    if not node or node in ENTITY_STOPWORDS:
        return False
    # a lone single-letter/short token is essentially never a real entity
    if len(node) <= 2:
        return False
    return True

def extract_relations_llm(transcript, wav2vec_emotion, blended_stress,
                           live_transcript="", prior_context=""):
    if not transcript or len(transcript.strip()) < 10:
        return None

    # combine whisper's post-session transcript with the live transcript
    # that decision_engine already captured, if available
    combined = transcript
    if live_transcript and live_transcript.strip() and live_transcript != transcript:
        combined = f"{transcript} {live_transcript}".strip()

    context_block = ""
    if prior_context:
        context_block = f"""
Context — what was said in the PREVIOUS clip (for resolving pronouns like
"we"/"it"/"that" — do NOT extract entities from this, it's background only):
"{prior_context}"
"""

    prompt = f"""
You are analyzing a spoken transcript from a personal stress-monitoring session.
The user may be a student, professional, parent, or anyone going through their day.
{context_block}
Transcript: "{combined}"

Note: An acoustic speech model detected emotion="{wav2vec_emotion}" and 
blended stress={blended_stress:.2f} (already combines acoustic + semantic signals).
Your analysis should ALSO consider the SEMANTIC CONTENT of the transcript
to provide a complete picture.

Extract entities and relationships. Return ONLY valid JSON, no other text:
{{
  "entities": [
    {{"text": "entity name", "type": "PERSON/TOPIC/TASK/PLACE/DATE/EMOTION/OTHER"}}
  ],
  "relations": [
    {{"subject": "entity1", "relation": "relationship", "object": "entity2"}}
  ],
  "theme": "2-4 word summary of this clip",
  "stress_relevant": true or false,
  "semantic_emotion": "angry/fear/sad/neutral/happy/calm/disgust",
  "semantic_stress_score": 0.0,
  "quote": "the single most stress-relevant short verbatim snippet (<=15 words) from the transcript, or empty string if none"
}}

IMPORTANT — entity rules:
- NEVER extract pronouns (we, us, they, it, this, that, I, you, etc.) as entities.
- NEVER extract filler words (um, yeah, okay, like, well) as entities.
- Only extract concrete, nameable things: real topics, tasks, people, places, dates.
- If you resolve a pronoun to what it refers to (e.g. "we" -> "the deadline"),
  extract the resolved concrete noun instead, not the pronoun.

For semantic_stress_score: 0.0=completely calm content, 1.0=highly stressful content.
Base this on what is being SAID, not how it sounds.
"""
    try:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="openai/gpt-oss-20b",
            response_format={"type": "json_object"},
        )
        parsed = json.loads(response.choices[0].message.content)
        # local safety net in case the model ignores the entity rules above
        parsed["entities"] = [e for e in parsed.get("entities", [])
                               if is_valid_entity(e.get("text", ""))]
        return parsed
    except Exception as e:
        print(f"  LLM error: {e}")
        return None

# ============================================================
# GRAPH CONSTRUCTION
# Uses LLM's semantic_stress_score as primary graph annotation
# since it understands content meaning, not just voice tone
# ============================================================
G               = nx.DiGraph()
entity_stress   = defaultdict(list)
entity_emotions = defaultdict(list)
entity_quotes   = defaultdict(list)

def update_graph(extracted, wav2vec_emotion, blended_stress):
    if not extracted:
        return

    # use LLM's semantic assessment as primary stress signal for the graph
    # fall back to blended_stress if LLM didn't provide one
    semantic_stress  = float(extracted.get("semantic_stress_score", blended_stress))
    semantic_emotion = extracted.get("semantic_emotion", wav2vec_emotion)
    quote            = extracted.get("quote", "").strip()

    # final graph stress = average of blended (acoustic+semantic live) and LLM semantic
    # this gives the most complete picture from all three signals
    final_stress = round((blended_stress + semantic_stress) / 2, 3)

    for ent in extracted.get("entities", []):
        node = ent["text"].lower().strip()
        if not is_valid_entity(node):
            continue
        if node not in G:
            G.add_node(node, type=ent["type"], mention_count=0)
        G.nodes[node]["mention_count"] = G.nodes[node].get("mention_count", 0) + 1
        entity_stress[node].append(final_stress)
        entity_emotions[node].append(semantic_emotion)
        if quote:
            entity_quotes[node].append(quote)
        G.nodes[node]["avg_stress"] = float(np.mean(entity_stress[node]))

    for rel in extracted.get("relations", []):
        subj     = rel.get("subject", "").lower().strip()
        obj      = rel.get("object",  "").lower().strip()
        relation = rel.get("relation", "related")
        if not subj or not obj:
            continue
        for n in [subj, obj]:
            if n not in G:
                G.add_node(n, type="OTHER", mention_count=1)
                entity_stress[n].append(final_stress)
                G.nodes[n]["avg_stress"] = final_stress
        if G.has_edge(subj, obj):
            G[subj][obj]["weight"] += 1
            G[subj][obj]["labels"].append(relation)
        else:
            G.add_edge(subj, obj, weight=1, labels=[relation],
                       stress_at_mention=final_stress)

# ============================================================
# VISUALIZATION
# ============================================================
def visualize_graph():
    if len(G.nodes) == 0:
        print("No entities extracted — graph is empty.")
        return

    plt.figure(figsize=(14, 9))
    pos = nx.spring_layout(G, k=2.5, seed=42)

    node_colors = [G.nodes[n].get("avg_stress", 0.4)              for n in G.nodes]
    node_sizes  = [300 + G.nodes[n].get("mention_count", 1) * 300 for n in G.nodes]

    nodes = nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=node_sizes,
        cmap=plt.cm.RdYlGn_r,
        vmin=0, vmax=1,
        alpha=0.9,
    )
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold")
    nx.draw_networkx_edges(G, pos, arrows=True, alpha=0.4,
                            edge_color="gray", arrowsize=15)

    edge_labels = {}
    for u, v, d in G.edges(data=True):
        lbls = d.get("labels", [])
        edge_labels[(u, v)] = lbls[0] if lbls else "related"
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=7, alpha=0.8)

    plt.colorbar(nodes,
                 label="Avg stress when mentioned  "
                       "(red = high stress, green = calm)")
    plt.title(
        f"EmotionSense — Session Relationship Graph\n"
        f"{len(G.nodes)} entities · {len(G.edges)} relationships",
        fontsize=12,
    )
    plt.axis("off")
    plt.tight_layout()

    out_path = os.path.join(session_dir, "relationship_graph.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\nGraph saved to {out_path}")

# ============================================================
# PERSONALIZED SUMMARY + LLM INSIGHT
# ============================================================
def generate_summary(all_themes):
    if not G.nodes:
        print("No graph data to summarize.")
        return

    # Require at least 2 mentions to be eligible as a headline stress/calm
    # topic — a single noisy clip (e.g. one mis-scored entity) shouldn't be
    # able to outrank things that came up repeatedly across the session.
    MIN_MENTIONS_FOR_HEADLINE = 2

    stress_ranked = sorted(
        [(n, float(np.mean(entity_stress[n])), G.nodes[n].get("mention_count", 1))
         for n in G.nodes if entity_stress[n]],
        key=lambda x: x[1], reverse=True,
    )
    calm_ranked = sorted(
        [(n, float(np.mean(entity_stress[n])), G.nodes[n].get("mention_count", 1))
         for n in G.nodes if entity_stress[n]],
        key=lambda x: x[1],
    )

    top_stress_all = [(n, s) for n, s, c in stress_ranked if s > 0.55]
    top_calm_all   = [(n, s) for n, s, c in calm_ranked   if s < 0.45]

    # Prefer topics that were actually mentioned more than once; only fall
    # back to single-mention topics if nothing repeated qualifies, so the
    # summary never goes empty.
    top_stress_repeated = [(n, s) for n, s, c in stress_ranked
                            if s > 0.55 and c >= MIN_MENTIONS_FOR_HEADLINE]
    top_calm_repeated   = [(n, s) for n, s, c in calm_ranked
                            if s < 0.45 and c >= MIN_MENTIONS_FOR_HEADLINE]

    top_stress = (top_stress_repeated or top_stress_all)[:5]
    top_calm   = (top_calm_repeated or top_calm_all)[:3]

    n_total         = len(decision_df)
    n_interventions = len(decision_df[
        decision_df["decision"] != "No intervention needed"]) if n_total else 0
    n_breathing     = len(decision_df[
        decision_df["decision"].str.contains("breathing", na=False)]) if n_total else 0
    n_grounding     = len(decision_df[
        decision_df["decision"].str.contains("grounding", na=False)]) if n_total else 0

    print("\n" + "="*60)
    print("SESSION SUMMARY — EmotionSense Ambient Stress Companion")
    print("="*60)
    print(f"Decisions made    : {n_total}")
    print(f"Interventions     : {n_interventions}")
    print(f"  Breathing       : {n_breathing}")
    print(f"  Grounding       : {n_grounding}")

    if top_stress:
        print("\nTopics most associated with STRESS:")
        for topic, score in top_stress:
            count = G.nodes[topic].get("mention_count", 1)
            print(f"  '{topic}': avg stress {score:.2f}, mentioned {count}x")

    if top_calm:
        print("\nTopics associated with CALM states:")
        for topic, score in top_calm:
            count = G.nodes[topic].get("mention_count", 1)
            print(f"  '{topic}': avg stress {score:.2f}, mentioned {count}x")

    # ---- generate insight for ALL sessions, not just high-stress ----
    # determine session character for prompt framing
    if top_stress:
        top_topic  = top_stress[0][0]
        top_score  = top_stress[0][1]
        top_count  = G.nodes[top_topic].get("mention_count", 1)
        top_quotes = entity_quotes.get(top_topic, [])[:3]
        quotes_block = (
            "\n".join(f'  - "{q}"' for q in top_quotes)
            if top_quotes else "  (no direct quotes captured)"
        )
        session_character = "stressed"
        focal_topic_block = f"""
- Most stressful topic: '{top_topic}' (avg stress score: {top_score:.2f}/1.0, mentioned {top_count}x)
- What was actually said when this came up:
{quotes_block}
- Other stress topics: {[t for t, s in top_stress[1:3]]}"""
    elif top_calm:
        top_topic = top_calm[0][0]
        top_score = top_calm[0][1]
        top_count = G.nodes[top_topic].get("mention_count", 1)
        top_quotes = entity_quotes.get(top_topic, [])[:3]
        quotes_block = (
            "\n".join(f'  - "{q}"' for q in top_quotes)
            if top_quotes else "  (no direct quotes captured)"
        )
        session_character = "calm"
        focal_topic_block = f"""
- Most prominent calm topic: '{top_topic}' (avg stress score: {top_score:.2f}/1.0, mentioned {top_count}x)
- What was actually said:
{quotes_block}"""
    else:
        # truly neutral session — just use the most-mentioned topic
        if G.nodes:
            top_topic = max(G.nodes, key=lambda n: G.nodes[n].get("mention_count", 0))
            top_count = G.nodes[top_topic].get("mention_count", 1)
        else:
            top_topic = "your session"
            top_count = 0
        session_character = "neutral"
        focal_topic_block = f"""
- Most discussed topic: '{top_topic}' (mentioned {top_count}x)"""

    print(f"\nGenerating personalized insight (session character: {session_character})...")

    insight_prompt = f"""
You are a compassionate personal wellbeing coach reviewing someone's stress monitoring session.
This could be anyone — a student, a working professional, a parent, anyone.

Session character: {session_character}
{focal_topic_block}
- Calm topics: {[t for t, s in top_calm] if top_calm else "none detected"}
- Interventions triggered: {n_interventions}
  (breathing: {n_breathing}, grounding: {n_grounding})
- Session themes: {all_themes[:6]}

Write ONE warm sentence for this person, referencing
the specific topic above if relevant. Make it personal, 
It should look like it was written by someone actually listening to the conversation.
This will be shown on a small wearable
screen, so it must be brief and readable — no multi-sentence advice,
just a few genuine, specific line or advice.
"""
    try:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": insight_prompt}],
            model="openai/gpt-oss-20b",
        )
        insight = response.choices[0].message.content.strip()

        print(f"\n{'='*60}")
        print("Personalized Insight:")
        print(insight)
        print("="*60)

        send_message_to_device(insight)

        insight_path = os.path.join(session_dir, "session_insight.txt")
        with open(insight_path, "w") as f:
            f.write(f"Session: {session_dir}\n\n")
            if top_stress:
                f.write("STRESS TOPICS:\n")
                for t, s in top_stress:
                    f.write(f"  {t}: {s:.2f}\n")
            if top_calm:
                f.write("\nCALM TOPICS:\n")
                for t, s in top_calm:
                    f.write(f"  {t}: {s:.2f}\n")
            f.write(f"\nPERSONALIZED INSIGHT:\n{insight}\n")
        print(f"\nInsight saved to {insight_path}")

    except Exception as e:
        print(f"Could not generate personalized insight: {e}")

    print("\nAnalysis complete.")

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    clips      = split_wav(AUDIO_FILE, clip_sec=CLIP_SEC)
    all_themes = []

    for i, (start_sec, audio_arr, sr) in enumerate(clips):
        print(f"\nClip {i+1}/{len(clips)}  (t={start_sec}s)")

        # post-session transcription (Whisper base — more accurate than live tiny)
        transcript = transcribe_clip(audio_arr)
        short = transcript[:70] + ("..." if len(transcript) > 70 else "")
        print(f"  Transcript : '{short}'")

        # get real context from decision log
        wav2vec_emotion, blended_stress, decision, live_transcript = get_real_context(i)
        print(f"  Context    : emotion={wav2vec_emotion}  "
              f"blended_stress={blended_stress:.2f}  "
              f"decision={decision[:35]}")

        # LLM extraction — now passes blended_stress and live_transcript
        extracted = extract_relations_llm(
            transcript, wav2vec_emotion, blended_stress, live_transcript
        )
        if extracted:
            semantic_emotion = extracted.get("semantic_emotion", wav2vec_emotion)
            semantic_stress  = extracted.get("semantic_stress_score", blended_stress)
            theme = extracted.get("theme", "")
            if theme:
                all_themes.append(theme)

            # flag disagreements — useful for your report
            if semantic_emotion != wav2vec_emotion:
                print(f"  [Disagreement: Wav2Vec2={wav2vec_emotion}, "
                      f"LLM={semantic_emotion} — graph uses LLM semantic]")

            print(f"  Theme      : {theme}")
            print(f"  LLM seman  : emotion={semantic_emotion}  "
                  f"stress={semantic_stress:.2f}")
            ents = [e["text"] for e in extracted.get("entities", [])]
            rels = [(r["subject"], r["relation"], r["object"])
                    for r in extracted.get("relations", [])]
            print(f"  Entities   : {ents}")
            print(f"  Relations  : {rels}")

            update_graph(extracted, wav2vec_emotion, blended_stress)

    visualize_graph()
    generate_summary(all_themes)