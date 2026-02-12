import pandas as pd
import os


input_file = 'cat_22_part_1.csv'
chunk_size = 10000
output_dir = 'chunks'

os.makedirs(output_dir, exist_ok=True)


for i, chunk in enumerate(pd.read_csv(input_file, chunksize=chunk_size)):
    output_path = os.path.join(output_dir, f'chunk_{i+1}.csv')
   
    chunk.to_csv(output_path, index=False, header=True)
    print(f"Saved: {output_path}")
