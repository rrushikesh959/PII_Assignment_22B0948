# src/generate_data.py
import json
import random
import re
from faker import Faker
from tqdm import tqdm

fake = Faker('en_IN')  # Use Indian locale for names/cities like in your data

def load_data(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def simple_tokenize(text):
    # Basic tokenization to help with replacement boundaries
    return text.split()

def generate_synthetic(templates, num_samples=2000):
    new_data = []
    
    # Labels we want to swap
    LABEL_GENERATORS = {
        "PERSON_NAME": lambda: fake.name().lower(),
        "CITY": lambda: fake.city().lower(),
        "LOCATION": lambda: fake.street_name().lower() + " " + random.choice(["road", "colony", "nagar", "market"]),
        "EMAIL": lambda: f"{fake.first_name().lower()} dot {fake.last_name().lower()} at {fake.free_email_domain()}".replace(".", " dot "),
        "PHONE": lambda: "".join([str(random.randint(0, 9)) for _ in range(10)]), # Generate simple digits
        "CREDIT_CARD": lambda: " ".join([str(random.randint(0, 9)) for _ in range(16)]),
        "DATE": lambda: fake.date(pattern="%d-%m-%Y"),
    }

    for i in tqdm(range(num_samples), desc="Generating Data"):
        # Pick a random template
        template = random.choice(templates)
        original_text = template['text']
        original_entities = template['entities']
        
        # Sort entities reverse by start to replace without messing up indices
        sorted_entities = sorted(original_entities, key=lambda x: x['start'], reverse=True)
        
        new_text = original_text
        new_entities = []
        
        # We reconstruct the text entity by entity
        valid_sample = True
        
        # Map original spans to new values
        replacements = []
        
        for ent in sorted_entities:
            label = ent['label']
            if label in LABEL_GENERATORS:
                new_val = LABEL_GENERATORS[label]()
                
                # Add noise specifically for STT simulation
                if label == "PHONE" or label == "CREDIT_CARD":
                    # sometimes spelled out? (Keeping it simple digit for now as per training data dominance)
                    pass
                if label == "EMAIL":
                    # Add "dot" and "at" noise
                    new_val = new_val.replace("@", " at ").replace(".", " dot ")
                
                start = ent['start']
                end = ent['end']
                replacements.append((start, end, new_val, label))
            else:
                # Keep original if we don't have a generator
                replacements.append((ent['start'], ent['end'], original_text[ent['start']:ent['end']], label))

        # Rebuild string
        # Since we iterated reversed, we can slice comfortably
        # But to calculate new offsets, we need to go Forward
        replacements.reverse() # Now Start -> End order
        
        built_text = ""
        current_idx = 0
        final_entities = []
        
        cursor = 0
        for start, end, new_val, label in replacements:
            # Text before entity
            pre_text = original_text[cursor:start]
            built_text += pre_text
            
            # Entity start index in new string
            new_start = len(built_text)
            built_text += new_val
            new_end = len(built_text)
            
            final_entities.append({
                "start": new_start,
                "end": new_end,
                "label": label
            })
            
            cursor = end
            
        built_text += original_text[cursor:]
        
        new_data.append({
            "id": f"syn_{i}",
            "text": built_text,
            "entities": final_entities
        })
        
    return new_data

if __name__ == "__main__":
    print("Loading train.jsonl...")
    train_data = load_data("data/train.jsonl")
    
    print("Generating synthetic data...")
    synthetic_data = generate_synthetic(train_data, num_samples=1500)
    
    # Combine
    final_data = train_data + synthetic_data
    random.shuffle(final_data)
    
    output_path = "data/train_augmented.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for item in final_data:
            f.write(json.dumps(item) + "\n")
            
    print(f"Created {len(final_data)} training examples at {output_path}")