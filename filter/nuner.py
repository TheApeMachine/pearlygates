from gliner import GLiNER


def merge_entities(entities, source_text: str):
    if not entities:
        return []
    merged = []
    current = entities[0]
    for next_entity in entities[1:]:
        if next_entity['label'] == current['label'] and (next_entity['start'] == current['end'] + 1 or next_entity['start'] == current['end']):
            current['text'] = source_text[current['start'] : next_entity['end']].strip()
            current['end'] = next_entity['end']
        else:
            merged.append(current)
            current = next_entity
    # Append the last entity
    merged.append(current)
    return merged


model = GLiNER.from_pretrained("numind/NuNER_Zero")

# NuZero requires labels to be lower-cased!
labels = ["action", "state", "object", "element"]
labels = [l.lower() for l in labels]

text = [
    "broken glass shattered cracked or broken drinking glass intact glass living person dead person hot temperature or fire cold or freezing conditions glass object dropped or falling person injury bleeding or hurt panic screaming or terrified reaction cleaning up glass shards or sweeping broken glass"
]

for t in text:
    entities = model.predict_entities(t, labels, threshold=0.3)
    entities = merge_entities(entities, t)

    for entity in entities:
        print(entity["text"], "=>", entity["label"])

# NuZero requires labels to be lower-cased!
labels = ["fact", "rule", "cause", "effect"]
labels = [l.lower() for l in labels]

text = [
    "broken glass shattered cracked or broken drinking glass intact glass living person dead person hot temperature or fire cold or freezing conditions glass object dropped or falling person injury bleeding or hurt panic screaming or terrified reaction cleaning up glass shards or sweeping broken glass"
]

for t in text:
    entities = model.predict_entities(t, labels, threshold=0.3)
    entities = merge_entities(entities, t)

    for entity in entities:
        print(entity["text"], "=>", entity["label"])
