from mission_analysis.craters import load_craters


craters = load_craters("data/pred_data_firstest.csv")

print(f"Detected craters: {len(craters)}")

for i, crater in enumerate(craters[:5]):
    print(f"Crater {i + 1}: {crater}")