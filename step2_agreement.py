import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

# 1. Load the labeled dataset
df = pd.read_csv("labeled_200.csv")

# 2. Prepare data for Fleiss Kappa calculation
# Mapping text labels to numerical values (0: negative, 1: neutral, 2: positive)
mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
label_cols = ['label_1', 'label_2', 'label_3']

# Convert the label columns to numbers in a temporary DataFrame
temp_df = df[label_cols].stack().map(mapping).unstack()

# Transform the data into a (subjects, categories) matrix required by the library
# It counts how many raters chose each category for every row
data_matrix, _ = aggregate_raters(temp_df.values)

# Calculate Fleiss Kappa score
# Using 'randolph' variation is often more robust for sentiment tasks
kappa_score = fleiss_kappa(data_matrix, method='randolph')
print(f"✅ Fleiss Kappa Score: {kappa_score:.4f}")

# 3. Determine the Ground Truth using Majority Voting
# This picks the label that appeared at least twice among the 3 prompts
def get_majority(row):
    labels = [row['label_1'], row['label_2'], row['label_3']]
    return max(set(labels), key=labels.count)

df['ground_truth'] = df.apply(get_majority, axis=1)

# 4. Save the final dataset with the Ground Truth column
df.to_csv("final_ground_truth.csv", index=False)
print("✅ Done! Saved to final_ground_truth.csv")