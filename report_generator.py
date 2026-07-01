# report_generator.py

import pandas as pd

def generate_report(csv_path, output_path_md):
    df = pd.read_csv(csv_path)
    with open(output_path_md, 'w') as f:
        f.write('# Experiment Report\n\n')
        f.write('## Model Comparison\n\n')
        f.write(df.to_markdown(index=False))
        f.write('\n\n')
        for model in df['Model'].unique():
            model_data = df[df['Model'] == model]
            f.write(f'### {model}\n')
            f.write(model_data.to_markdown(index=False))
            f.write('\n\n')
    print(f"✅ Report generated at {output_path_md}")
