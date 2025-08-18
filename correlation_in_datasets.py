import textwrap

import pandas as pd
import seaborn as sns
from pathlib import Path

from matplotlib import pyplot as plt

path = Path("/home/jbrugger/PycharmProjects/Science-gym/results/07_Aug_25/drop_friction/SAC/pysr/classic/seed_1/2025_Aug_07_11_42/successful_states.csv")
#
path = Path("/home/jbrugger/PycharmProjects/Science-gym/results/07_Aug_25/drop_friction/SAC/pysr/sparse/seed_1/2025_Aug_07_12_01/successful_states.csv")
path_pdf = Path(str(path).replace('successful_states.csv', 'successful_states_corr.pdf'))
path_jpg = Path(str(path).replace('successful_states.csv', 'successful_states_corr.jpg'))
dataset = pd.read_csv(path)
correlation = dataset.corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(correlation, alpha=1, fmt=".2e", cmap='Oranges',
            cbar=False, annot=True)
fig.suptitle(textwrap.fill(' '.join(path.parts[5:]), 80))
fig.tight_layout()
fig.savefig(path_pdf)
fig.savefig(path_jpg)
print(f"Correlation matrix saved @ {path_pdf}")
fig.show()