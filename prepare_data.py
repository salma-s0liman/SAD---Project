import pandas as pd

# Load the dataset
df = pd.read_csv('All_Steam_reviews.csv')

# Sample 200 records randomly
df_sample = df.sample(200, random_state=42)

# Save the sampled data to a new file
df_sample.to_csv('Sample_200.csv', index=False)
